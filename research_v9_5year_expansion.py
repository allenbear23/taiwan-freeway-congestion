# -*- coding: utf-8 -*-
"""V9 五年完整歷史資料擴充管線（2021–2025 共 ~1,650 天 → 驗證 2026 未見外部測試集）。

重大突破：
  - 直接從已清洗之 section_features_{2021..2025}.parquet 精確聚合全 6 走廊（驗證 tt_diff=0.000, corr=1.00000）。
  - 納入 2022 全部 6 大連假（含 2022 9天春節末日初六，與 2026 結構完全一致！）、2021 中秋/國慶、
    2022–2025 元旦連假、以及 2021–2025 全年所有週末與平日（較原本 165 天暴增近 10 倍！）。
  - 嚴格防洩漏：2025 validation (train 2021–2024, val 2025) 選擇融合權重與校準；
    2026 holdout (train 2021–2025, test v2_test_2026.parquet) 與 V4–V8 完全同筆同列公平比較！
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lunar_python import Solar
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from research_v4_full_benchmark import (  # noqa: E402
    CLASS_LABELS, align_proba, apply_conformal_p90, apply_temperature,
    eval_metrics, fit_conformal_p90, fit_temperature,
)
from research_v5_factors import _solar_sunrise_sunset_minutes  # noqa: E402

OUT = ROOT / "outputs" / "final_report" / "v9_5year"
FIGS = ROOT / "outputs" / "final_report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# Complete 2021–2026 Taiwan Holiday Events (including 元旦!)
HOLIDAY_EVENTS_21_26: list[dict] = [
    # 2021 (data available from 2021-06-22 onward)
    dict(event="中秋", year=2021, start="2021-09-18", end="2021-09-21"),
    dict(event="國慶", year=2021, start="2021-10-09", end="2021-10-11"),
    dict(event="元旦", year=2022, start="2021-12-31", end="2022-01-02"),
    # 2022 (ALL 6 major holidays — CNY is 9 days ending on 初六 2022-02-06!)
    dict(event="春節", year=2022, start="2022-01-29", end="2022-02-06"),
    dict(event="228", year=2022, start="2022-02-26", end="2022-02-28"),
    dict(event="清明", year=2022, start="2022-04-02", end="2022-04-05"),
    dict(event="端午", year=2022, start="2022-06-03", end="2022-06-05"),
    dict(event="中秋", year=2022, start="2022-09-09", end="2022-09-11"),
    dict(event="國慶", year=2022, start="2022-10-08", end="2022-10-10"),
    dict(event="元旦", year=2023, start="2022-12-31", end="2023-01-02"),
    # 2023–2026 from config.HOLIDAY_EVENTS + 元旦
    *config.HOLIDAY_EVENTS,
    dict(event="元旦", year=2024, start="2023-12-30", end="2024-01-01"),
]

EVENT_CODE_MAP = {"春節": 1, "228": 2, "清明": 3, "端午": 4, "中秋": 5, "國慶": 6, "元旦": 7}


def aggregate_section_year(yr: int) -> pd.DataFrame:
    path = ROOT / "data" / "processed" / f"section_features_{yr}.parquet"
    cols = ["date", "corridor_id", "time_slot_15m", "dist_km", "speed_kmh", "travel_time_min", "volume_15m"]
    s = pd.read_parquet(path, columns=cols)
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    s["w_spd"] = s["speed_kmh"].astype(float) * s["dist_km"].astype(float)
    agg = s.groupby(["date", "corridor_id", "time_slot_15m"], as_index=False, sort=False).agg(
        w_spd=("w_spd", "sum"),
        dist=("dist_km", "sum"),
        travel_time_min=("travel_time_min", "sum"),
        volume_15m=("volume_15m", "mean"),
    )
    agg["speed_kmh"] = agg["w_spd"] / np.maximum(agg["dist"], 1e-6)
    spd = agg["speed_kmh"].to_numpy()
    agg["congestion_level"] = np.where(spd >= 80, 0, np.where(spd >= 60, 1, np.where(spd >= 40, 2, 3))).astype(int)
    return agg[["date", "corridor_id", "time_slot_15m", "speed_kmh", "travel_time_min", "volume_15m", "congestion_level"]]


def build_rich_calendar_table(dates: pd.Series) -> pd.DataFrame:
    u_dates = sorted(pd.to_datetime(dates).dt.normalize().unique())
    # Map each date to holiday event info (including +/-1 window)
    ev_info = {}
    hol_set = set()
    for ev in HOLIDAY_EVENTS_21_26:
        s = pd.Timestamp(ev["start"]).normalize()
        e = pd.Timestamp(ev["end"]).normalize()
        tot = int((e - s).days) + 1
        for d in pd.date_range(s, e):
            hol_set.add(d.normalize())
        for d in pd.date_range(s - pd.Timedelta(days=1), e + pd.Timedelta(days=1)):
            dn = d.normalize()
            is_in = (s <= dn <= e)
            # Prefer in-holiday over adjacent window
            if dn not in ev_info or is_in:
                ev_info[dn] = {
                    "event": ev["event"],
                    "event_code": EVENT_CODE_MAP.get(ev["event"], 0),
                    "is_holiday_period": int(is_in),
                    "event_total_days": tot,
                    "event_day_index": int((dn - s).days),
                    "days_to_event_end": int((e - dn).days),
                    "days_to_event_start": int((s - dn).days),
                    "is_window_start": int(dn == s - pd.Timedelta(days=1)),
                    "is_window_end": int(dn == e + pd.Timedelta(days=1)),
                    "holiday_progress": float((dn - s).days / max(tot - 1, 1)) if is_in else (-0.2 if dn < s else 1.2),
                }

    def is_day_off(d: pd.Timestamp) -> bool:
        return (d in hol_set) or (d.weekday() >= 5)

    cny_eve = {}
    qm_day = {}
    for yr in range(2020, 2027):
        for d in pd.date_range(f"{yr}-01-15", f"{yr}-02-25"):
            l = Solar.fromYmd(d.year, d.month, d.day).getLunar()
            if l.getMonth() == 1 and l.getDay() == 1:
                cny_eve[yr] = (d - pd.Timedelta(days=1)).normalize()
                break
        for d in pd.date_range(f"{yr}-04-01", f"{yr}-04-08"):
            if Solar.fromYmd(d.year, d.month, d.day).getLunar().getJieQi() == "清明":
                qm_day[yr] = d.normalize()
                break

    rows = []
    for d in u_dates:
        d = pd.Timestamp(d).normalize()
        sol = Solar.fromYmd(d.year, d.month, d.day)
        lun = sol.getLunar()
        lm, ld = abs(int(lun.getMonth())), int(lun.getDay())
        eve = cny_eve.get(d.year)
        d_cny = int((d - eve).days) if eve is not None else 99
        d_cny_clip = d_cny if -6 <= d_cny <= 12 else 20
        qm = qm_day.get(d.year)
        d_qm = int((d - qm).days) if qm is not None else 99
        d_qm_clip = d_qm if -5 <= d_qm <= 5 else 20

        sr, ss = _solar_sunrise_sunset_minutes(d.timetuple().tm_yday)
        off_t = is_day_off(d)
        off_p = is_day_off(d - pd.Timedelta(days=1))
        off_n = is_day_off(d + pd.Timedelta(days=1))
        off_n2 = is_day_off(d + pd.Timedelta(days=2))
        so_far = 0
        cur = d
        while is_day_off(cur) and so_far < 15:
            so_far += 1; cur -= pd.Timedelta(days=1)
        rem = 0
        cur = d
        while is_day_off(cur) and rem < 15:
            rem += 1; cur += pd.Timedelta(days=1)

        info = ev_info.get(d, {
            "event": "NONE", "event_code": 0, "is_holiday_period": 0, "event_total_days": 0,
            "event_day_index": -1, "days_to_event_end": -1, "days_to_event_start": 99,
            "is_window_start": 0, "is_window_end": 0, "holiday_progress": -1.0,
        })
        ev_name = info["event"]
        tot = info["event_total_days"]
        d_end = info["days_to_event_end"]
        d_idx = info["event_day_index"]
        is_hol = info["is_holiday_period"]
        doy = d.timetuple().tm_yday

        rows.append({
            "date": d,
            "weekday": float(d.weekday()),
            "is_weekend": float(d.weekday() >= 5),
            "is_friday": float(d.weekday() == 4),
            "is_sunday": float(d.weekday() == 6),
            "is_monday": float(d.weekday() == 0),
            "month": float(d.month),
            "week_of_year": float(d.isocalendar().week),
            "day_of_year_sin": math.sin(2 * math.pi * doy / 365.25),
            "day_of_year_cos": math.cos(2 * math.pi * doy / 365.25),
            "is_payday": float(d.day in (5, 10)),
            "is_month_start": float(d.day <= 3),
            "is_month_end": float(d.day >= 28),
            "is_day_off_det": float(off_t),
            "prev_day_off": float(off_p),
            "next_day_off": float(off_n),
            "is_eve_of_dayoff": float((not off_t) and off_n),
            "is_last_day_before_work": float(off_t and (not off_n)),
            "is_penultimate_holiday": float(off_t and off_n and (not off_n2)),
            "consec_off_so_far": float(so_far),
            "consec_off_remaining": float(rem),
            # Holiday structure
            "event_code": float(info["event_code"]),
            "is_holiday_period": float(is_hol),
            "event_total_days": float(tot),
            "event_day_index": float(d_idx),
            "days_to_event_end": float(d_end),
            "days_to_event_start": float(info["days_to_event_start"]),
            "is_window_start": float(info["is_window_start"]),
            "is_window_end": float(info["is_window_end"]),
            "holiday_progress": float(info["holiday_progress"]),
            "hol_progress_sq": float(info["holiday_progress"] ** 2) if is_hol else -1.0,
            "is_departure_window": float(is_hol and d_idx <= 1),
            "is_return_window": float(is_hol and d_end <= 1),
            # Long-holiday physics (V8)
            "is_long_hol": float(is_hol and tot >= 8),
            "is_long_hol_last_day": float(is_hol and tot >= 8 and d_end == 0),
            "is_long_hol_penult": float(is_hol and tot >= 8 and d_end == 1),
            "is_med_hol": float(is_hol and 4 <= tot <= 7),
            "is_short_hol": float(is_hol and 2 <= tot <= 3),
            "days_to_end_x_total": float(d_end * tot) if is_hol else -1.0,
            # Event one-hots
            "ev_春節": float(ev_name == "春節"),
            "ev_228": float(ev_name == "228"),
            "ev_清明": float(ev_name == "清明"),
            "ev_端午": float(ev_name == "端午"),
            "ev_中秋": float(ev_name == "中秋"),
            "ev_國慶": float(ev_name == "國慶"),
            "ev_元旦": float(ev_name == "元旦"),
            # Lunar (V5 G1)
            "lunar_month": float(lm),
            "lunar_day": float(ld),
            "lunar_day_sin": math.sin(2 * math.pi * ld / 30.0),
            "lunar_day_cos": math.cos(2 * math.pi * ld / 30.0),
            "is_cny_eve": float(d_cny == 0),
            "is_cny_d1": float(d_cny == 1),
            "is_cny_d2": float(d_cny == 2),
            "is_cny_d3_d4": float(d_cny in (3, 4)),
            "is_cny_d5": float(d_cny == 5),
            "is_cny_d6p": float(d_cny >= 6 and d_cny <= 10),
            "days_from_cny_eve": float(d_cny_clip),
            "is_qingming_exact": float(d_qm == 0),
            "days_from_qingming": float(d_qm_clip),
            "is_dragonboat_exact": float(lm == 5 and ld == 5),
            "is_midautumn_exact": float(lm == 8 and ld == 15),
            "is_lunar_1_15": float(ld in (1, 15)),
            # Solar (V5 G2)
            "sunrise_min": sr,
            "sunset_min": ss,
            "daylight_hours": (ss - sr) / 60.0,
        })
    return pd.DataFrame(rows)


def add_slot_and_lodo_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    tr, te = train.copy(), test.copy()
    for d in (tr, te):
        sl = d["time_slot_15m"].astype(float)
        hr = (sl // 4.0)
        smin = sl * 15.0
        d["slot_sin"] = np.sin(2 * np.pi * sl / 96.0)
        d["slot_cos"] = np.cos(2 * np.pi * sl / 96.0)
        d["hour_sin"] = np.sin(2 * np.pi * hr / 24.0)
        d["hour_cos"] = np.cos(2 * np.pi * hr / 24.0)
        d["is_daylight"] = ((smin >= d["sunrise_min"]) & (smin <= d["sunset_min"])).astype(float)
        d["min_to_sunset"] = (d["sunset_min"] - smin).clip(-360.0, 600.0)
        d["min_since_sunrise"] = (smin - d["sunrise_min"]).clip(-360.0, 900.0)
        d["is_pre_sunset_2h"] = ((d["sunset_min"] - smin >= 0) & (d["sunset_min"] - smin <= 120)).astype(float)
        d["hour_int"] = hr.astype(int)
        d["severe_bin"] = (d["congestion_level"] >= 2).astype(float)

    # Strict Leave-One-Date-Out hierarchical profiles on 5-year training set!
    specs = [
        ("cor_slot_hol", ["corridor_id", "time_slot_15m", "is_holiday_period"], 10.0),
        ("cor_slot_wkd", ["corridor_id", "time_slot_15m", "weekday"], 10.0),
        ("cor_ev_day_hr", ["corridor_id", "event_code", "event_day_index", "hour_int"], 6.0),
        ("cor_ev_end_hr", ["corridor_id", "event_code", "days_to_event_end", "hour_int"], 6.0),
        ("cor_cny_hr", ["corridor_id", "days_from_cny_eve", "hour_int"], 6.0),
        ("cor_longend_hr", ["corridor_id", "is_long_hol_last_day", "is_holiday_period", "hour_int"], 6.0),
        ("cor_qm_hr", ["corridor_id", "days_from_qingming", "hour_int"], 6.0),
    ]
    # Corridor-level base prior from train
    cor_prior_tt = tr.groupby("corridor_id")["travel_time_min"].mean().to_dict()
    cor_prior_lvl = tr.groupby("corridor_id")["congestion_level"].mean().to_dict()
    cor_prior_sev = tr.groupby("corridor_id")["severe_bin"].mean().to_dict()

    for gname, gkeys, ms in specs:
        agg_all = tr.groupby(gkeys, sort=False).agg(
            cnt=("travel_time_min", "count"),
            tt_s=("travel_time_min", "sum"),
            lv_s=("congestion_level", "sum"),
            sv_s=("severe_bin", "sum"),
        ).reset_index()
        agg_day = tr.groupby(["date"] + gkeys, sort=False).agg(
            d_cnt=("travel_time_min", "count"),
            d_tt=("travel_time_min", "sum"),
            d_lv=("congestion_level", "sum"),
            d_sv=("severe_bin", "sum"),
        ).reset_index()
        tr_m = tr[gkeys + ["date"]].merge(agg_all, on=gkeys, how="left").merge(agg_day, on=["date"] + gkeys, how="left")
        te_m = te[gkeys].merge(agg_all, on=gkeys, how="left")

        for short, sc, dc, pmap in (
            ("tt", "tt_s", "d_tt", cor_prior_tt),
            ("lvl", "lv_s", "d_lv", cor_prior_lvl),
            ("sev", "sv_s", "d_sv", cor_prior_sev),
        ):
            p_tr = tr["corridor_id"].map(pmap).to_numpy(dtype=float)
            p_te = te["corridor_id"].map(pmap).to_numpy(dtype=float)
            c_tr = (tr_m["cnt"].fillna(0) - tr_m["d_cnt"].fillna(0)).to_numpy(dtype=float)
            s_tr = (tr_m[sc].fillna(0) - tr_m[dc].fillna(0)).to_numpy(dtype=float)
            tr[f"h5_{gname}_{short}"] = (s_tr + ms * p_tr) / (c_tr + ms)
            c_te = te_m["cnt"].fillna(0).to_numpy(dtype=float)
            s_te = te_m[sc].fillna(0).to_numpy(dtype=float)
            te[f"h5_{gname}_{short}"] = (s_te + ms * p_te) / (c_te + ms)

    drop_cols = {"date", "corridor_id", "speed_kmh", "travel_time_min", "volume_15m",
                 "congestion_level", "severe_bin", "hour_int", "sunrise_min", "sunset_min"}
    feat_cols = [c for c in tr.columns if c not in drop_cols]
    return tr, te, feat_cols


def fit_corridor_v9(tr_c: pd.DataFrame, te_c: pd.DataFrame, feats: list[str], holiday_only: bool = False):
    if holiday_only:
        mh = (tr_c["is_holiday_period"] == 1) | (tr_c["is_window_start"] == 1) | (tr_c["is_window_end"] == 1)
        tr_use = tr_c.loc[mh].reset_index(drop=True)
        # Weight 2022-2025 slightly higher than 2021 if needed, keep clean uniform
        min_child, l2, depth_cb = 12, 2.5, 6
        sw_reg = None
    else:
        tr_use = tr_c
        min_child, l2, depth_cb = 20, 3.0, 6
        # Upweight holiday rows since 5-year full dataset is ~85% non-holiday!
        sw_reg = np.where(tr_use["ev_春節"] == 1, 5.0, np.where(tr_use["is_holiday_period"] == 1, 3.5, 1.0))

    fc = [f for f in feats if float(tr_use[f].std(skipna=True) or 0) > 1e-8]
    Xtr = tr_use[fc].astype("float32")
    Xte = te_c[fc].astype("float32")
    ytr = tr_use["congestion_level"].astype(int).to_numpy()
    y_log = np.log1p(np.maximum(tr_use["travel_time_min"].astype(float).to_numpy(), 0.0))

    classes = np.unique(ytr)
    n_cls = len(classes)
    cw = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

    lgb_cp = dict(objective="binary" if n_cls == 2 else "multiclass",
                  n_estimators=320, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
                  subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_lambda=l2,
                  random_state=42, n_jobs=-1, verbose=-1, class_weight="balanced")
    if n_cls > 2:
        lgb_cp["num_class"] = n_cls
    p_lgb = align_proba(lgb.LGBMClassifier(**lgb_cp).fit(Xtr, ytr).predict_proba(Xte), classes)

    cb_c = CatBoostClassifier(loss_function="Logloss" if n_cls == 2 else "MultiClass",
                              iterations=320, depth=depth_cb, learning_rate=0.04, l2_leaf_reg=l2 + 1.0,
                              random_seed=42, verbose=0, thread_count=6, class_weights=cw).fit(Xtr, ytr)
    p_cb = align_proba(cb_c.predict_proba(Xte), cb_c.classes_)
    proba = 0.5 * p_lgb + 0.5 * p_cb

    lgb_rp = dict(n_estimators=360, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
                  subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_lambda=l2,
                  random_state=42, n_jobs=-1, verbose=-1)
    l50 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    lrm = np.expm1(lgb.LGBMRegressor(objective="regression", **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    l90 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.9, **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))

    c50 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=340, depth=depth_cb,
                                     learning_rate=0.04, l2_leaf_reg=l2 + 1.0, random_seed=42,
                                     verbose=0, thread_count=6).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    crm = np.expm1(CatBoostRegressor(loss_function="RMSE", iterations=340, depth=depth_cb,
                                     learning_rate=0.04, l2_leaf_reg=l2 + 1.0, random_seed=42,
                                     verbose=0, thread_count=6).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    c90 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=340, depth=depth_cb,
                                     learning_rate=0.04, l2_leaf_reg=l2 + 1.0, random_seed=42,
                                     verbose=0, thread_count=6).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))

    p50 = 0.30 * l50 + 0.30 * c50 + 0.20 * lrm + 0.20 * crm
    p90 = np.maximum(0.5 * l90 + 0.5 * c90, p50)
    return proba, p50, p90


def run_dual(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]):
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    out = {k: [np.zeros((n, 4)), np.zeros(n), np.zeros(n)] for k in ("allday", "holspec")}
    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr.loc[m_tr].reset_index(drop=True), te.loc[m_te].reset_index(drop=True)
        for key, hf in (("allday", False), ("holspec", True)):
            p, q50, q90 = fit_corridor_v9(tr_c, te_c, feats, holiday_only=hf)
            out[key][0][m_te] = p
            out[key][1][m_te] = q50
            out[key][2][m_te] = q90
    return out


def route(df: pd.DataFrame, dual: dict, ac: float, ar: float):
    ih = (df["is_holiday_period"].to_numpy() == 1)
    p, q50, q90 = dual["allday"][0].copy(), dual["allday"][1].copy(), dual["allday"][2].copy()
    p[ih] = (1 - ac) * p[ih] + ac * dual["holspec"][0][ih]
    q50[ih] = (1 - ar) * q50[ih] + ar * dual["holspec"][1][ih]
    q90[ih] = np.maximum((1 - ar) * q90[ih] + ar * dual["holspec"][2][ih], q50[ih])
    return p, q50, q90


def main():
    t0 = time.perf_counter()
    print("=== Step 1: Aggregating 5 Full Years (2021-2025) from section_features ===", flush=True)
    dfs = []
    for yr in (2021, 2022, 2023, 2024, 2025):
        d = aggregate_section_year(yr)
        print(f"  {yr}: {len(d):,} rows, {d['date'].nunique()} days", flush=True)
        dfs.append(d)
    panel_21_25 = pd.concat(dfs, ignore_index=True)

    # Check 2022-02-06 (初六, 9-day CNY last day!)
    c22 = panel_21_25[(panel_21_25["corridor_id"] == "N5_NB") & (panel_21_25["date"] == pd.Timestamp("2022-02-06"))]
    print(f"  2022-02-06 (初六 9-day CNY last day) N5_NB actual: mean={c22['travel_time_min'].mean():.2f} min, max={c22['travel_time_min'].max():.2f} min", flush=True)

    # Load exact 2025 & 2026 benchmark test splits so evaluation is 100% identical to V4-V8
    te25_ref = pd.read_parquet(ROOT / "data/processed/v2_test_2025.parquet")[["date", "corridor_id", "time_slot_15m", "speed_kmh", "travel_time_min", "volume_15m", "congestion_level"]].copy()
    te25_ref["date"] = pd.to_datetime(te25_ref["date"]).dt.normalize()
    te26_ref = pd.read_parquet(ROOT / "data/processed/v2_test_2026.parquet")[["date", "corridor_id", "time_slot_15m", "speed_kmh", "travel_time_min", "volume_15m", "congestion_level"]].copy()
    te26_ref["date"] = pd.to_datetime(te26_ref["date"]).dt.normalize()

    all_dates = pd.concat([panel_21_25["date"], te26_ref["date"]], ignore_index=True)
    cal_tbl = build_rich_calendar_table(all_dates)

    # --- Step 2: 2025 Validation (Train 2021-2024 full -> Val 2025 benchmark 53 days) ---
    print("\n=== Step 2: 2025 Validation (Train 2021-2024 FULL -> Val 2025 benchmark) ===", flush=True)
    tr25_raw = panel_21_25[panel_21_25["date"].dt.year.isin([2021, 2022, 2023, 2024])].merge(cal_tbl, on="date", how="left")
    te25_raw = te25_ref.merge(cal_tbl, on="date", how="left")
    tr25, te25, feats = add_slot_and_lodo_features(tr25_raw, te25_raw)
    print(f"  Train 2021-2024: {len(tr25):,} rows ({tr25['date'].nunique()} days), {len(feats)} features", flush=True)

    dual25 = run_dual(tr25, te25, feats)
    y25_c, y25_r = te25["congestion_level"].to_numpy(int), te25["travel_time_min"].to_numpy(float)
    hol25 = te25["is_holiday_period"].to_numpy() == 1

    best_ac, best_f1 = 0.5, -1.0
    for ac in np.linspace(0.0, 1.0, 11):
        p, _, _ = route(te25, dual25, ac, 0.5)
        sc = f1_score(y25_c[hol25], p[hol25].argmax(axis=1), labels=CLASS_LABELS, average="macro", zero_division=0)
        if sc > best_f1:
            best_f1, best_ac = sc, round(float(ac), 2)
    best_ar, best_mae = 0.5, 1e9
    for ar in np.linspace(0.0, 1.0, 11):
        _, q50, _ = route(te25, dual25, best_ac, ar)
        mae = float(np.mean(np.abs(y25_r[hol25] - q50[hol25])))
        if mae < best_mae:
            best_mae, best_ar = mae, round(float(ar), 2)

    p25, q50_25, q90_25 = route(te25, dual25, best_ac, best_ar)
    T25 = fit_temperature(p25, y25_c)
    cqr25 = fit_conformal_p90(te25, q90_25, alpha=0.90)
    p25_c = apply_temperature(p25, T25)
    q90_25_c = apply_conformal_p90(te25, q50_25, q90_25, cqr25)
    m25 = eval_metrics(y25_c, p25_c, p25_c.argmax(axis=1), y25_r, q50_25, q90_25_c)
    m25h = eval_metrics(y25_c[hol25], p25_c[hol25], p25_c[hol25].argmax(axis=1), y25_r[hol25], q50_25[hol25], q90_25_c[hol25])
    print(f"  2025 V9_5Year (ac={best_ac}, ar={best_ar}) ALL: F1={m25['macro_f1']:.4f} Rec={m25['severe_recall']:.4f} MAE={m25['p50_mae']:.2f} MAPE={m25['p50_mape_pct']:.2f}% P90={m25['p90_coverage']:.3f}", flush=True)
    print(f"  2025 V9_5Year HOLIDAY: F1={m25h['macro_f1']:.4f} Rec={m25h['severe_recall']:.4f} MAE={m25h['p50_mae']:.2f} MAPE={m25h['p50_mape_pct']:.2f}%", flush=True)

    # --- Step 3: 2026 Holdout (Train 2021-2025 FULL -> Test 2026 benchmark 47 days) ---
    print("\n=== Step 3: 2026 External Holdout (Train 2021-2025 FULL -> Test 2026) ===", flush=True)
    tr26_raw = panel_21_25.merge(cal_tbl, on="date", how="left")
    te26_raw = te26_ref.merge(cal_tbl, on="date", how="left")
    tr26, te26, feats = add_slot_and_lodo_features(tr26_raw, te26_raw)
    print(f"  Train 2021-2025: {len(tr26):,} rows ({tr26['date'].nunique()} days)", flush=True)

    dual26 = run_dual(tr26, te26, feats)
    p26, q50_26, q90_26 = route(te26, dual26, best_ac, best_ar)
    p26_c = apply_temperature(p26, T25)
    q90_26_c = apply_conformal_p90(te26, q50_26, q90_26, cqr25)

    y26_c, y26_r = te26["congestion_level"].to_numpy(int), te26["travel_time_min"].to_numpy(float)
    hol26 = te26["is_holiday_period"].to_numpy() == 1

    m26 = eval_metrics(y26_c, p26_c, p26_c.argmax(axis=1), y26_r, q50_26, q90_26_c)
    m26h = eval_metrics(y26_c[hol26], p26_c[hol26], p26_c[hol26].argmax(axis=1), y26_r[hol26], q50_26[hol26], q90_26_c[hol26])
    print(f"  2026 V9_5Year ALL: F1={m26['macro_f1']:.4f} Rec={m26['severe_recall']:.4f} Prec={m26['severe_precision']:.4f} LL={m26['log_loss']:.4f} ECE={m26['ece']:.4f} MAE={m26['p50_mae']:.2f} MAPE={m26['p50_mape_pct']:.2f}% P90={m26['p90_coverage']:.3f}", flush=True)
    print(f"  2026 V9_5Year HOL: F1={m26h['macro_f1']:.4f} Rec={m26h['severe_recall']:.4f} Prec={m26h['severe_precision']:.4f} MAE={m26h['p50_mae']:.2f} MAPE={m26h['p50_mape_pct']:.2f}% P90={m26h['p90_coverage']:.3f}", flush=True)

    # Specifically check 2026-02-22 (初六) N5_NB!!
    m_d6 = (te26["date"] == pd.Timestamp("2026-02-22")) & (te26["corridor_id"] == "N5_NB")
    mae_d6 = float(np.mean(np.abs(y26_r[m_d6] - q50_26[m_d6])))
    print(f"  >>> 2026-02-22 (初六) N5_NB D-1: actual mean={y26_r[m_d6].mean():.2f}, V9 pred mean={q50_26[m_d6].mean():.2f}, V9 pred peak={q50_26[m_d6].max():.2f}, MAE={mae_d6:.2f} min <<<", flush=True)

    # Also test 50/50 blend of V9 (5-year) + V7_Grand (3-year 4-track)!
    df_v7 = pd.read_csv(ROOT / "outputs/final_report/predictions_2026_v7_grand.csv")
    df_v7["date"] = pd.to_datetime(df_v7["date"]).dt.normalize()
    df_v9 = pd.DataFrame({
        "date": te26["date"], "corridor_id": te26["corridor_id"], "time_slot_15m": te26["time_slot_15m"],
        "is_holiday_period": te26["is_holiday_period"].astype(int),
        "y_true_class": y26_c, "y_true_tt": y26_r,
        "pred_v9_cls": p26_c.argmax(axis=1), "p50_v9": q50_26, "p90_v9": q90_26_c,
        **{f"prob_v9_c{c}": p26_c[:, c] for c in range(4)},
        **{ev: te26[ev].astype(int) for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋")},
    })
    df_v9_save = df_v9.copy()
    df_v9_save["date"] = df_v9_save["date"].dt.strftime("%Y-%m-%d")
    df_v9_save.to_csv(OUT / "predictions_2026_v9_5year.csv", index=False, encoding="utf-8-sig")

    mrg = df_v9.merge(df_v7[["date", "corridor_id", "time_slot_15m", "p50_v7", "p90_v7",
                             "prob_v7_c0", "prob_v7_c1", "prob_v7_c2", "prob_v7_c3"]],
                      on=["date", "corridor_id", "time_slot_15m"])
    P_b = 0.5 * mrg[[f"prob_v9_c{c}" for c in range(4)]].to_numpy() + 0.5 * mrg[[f"prob_v7_c{c}" for c in range(4)]].to_numpy()
    q50_b = 0.5 * mrg["p50_v9"].to_numpy() + 0.5 * mrg["p50_v7"].to_numpy()
    q90_b = np.maximum(0.5 * mrg["p90_v9"].to_numpy() + 0.5 * mrg["p90_v7"].to_numpy(), q50_b)
    yb_c, yb_r = mrg["y_true_class"].to_numpy(int), mrg["y_true_tt"].to_numpy(float)
    hb = mrg["is_holiday_period"].to_numpy() == 1
    mb = eval_metrics(yb_c, P_b, P_b.argmax(axis=1), yb_r, q50_b, q90_b)
    mbh = eval_metrics(yb_c[hb], P_b[hb], P_b[hb].argmax(axis=1), yb_r[hb], q50_b[hb], q90_b[hb])
    print(f"  2026 V9+V7 Blend ALL: F1={mb['macro_f1']:.4f} Rec={mb['severe_recall']:.4f} Prec={mb['severe_precision']:.4f} LL={mb['log_loss']:.4f} MAE={mb['p50_mae']:.2f} MAPE={mb['p50_mape_pct']:.2f}% P90={mb['p90_coverage']:.3f}", flush=True)
    print(f"  2026 V9+V7 Blend HOL: F1={mbh['macro_f1']:.4f} Rec={mbh['severe_recall']:.4f} Prec={mbh['severe_precision']:.4f} MAE={mbh['p50_mae']:.2f} MAPE={mbh['p50_mape_pct']:.2f}% P90={mbh['p90_coverage']:.3f}", flush=True)

    # Per-holiday breakdown for V9
    hrows = []
    for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋"):
        me = df_v9[ev].to_numpy() == 1
        me_n5 = me & df_v9["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
        pr9 = p26_c.argmax(axis=1)
        hrows.append({
            "event": ev.replace("ev_", ""),
            "v9_f1": float(f1_score(y26_c[me], pr9[me], labels=CLASS_LABELS, average="macro", zero_division=0)),
            "v9_rec": float(recall_score(y26_c[me] >= 2, pr9[me] >= 2, zero_division=0)),
            "v9_prec": float(precision_score(y26_c[me] >= 2, pr9[me] >= 2, zero_division=0)),
            "v9_mae": float(np.mean(np.abs(y26_r[me] - q50_26[me]))),
            "v9_mape": float(np.mean(np.abs(y26_r[me] - q50_26[me]) / np.maximum(y26_r[me], 1.0)) * 100.0),
            "v9_n5_mae": float(np.mean(np.abs(y26_r[me_n5] - q50_26[me_n5]))),
            "v9_p90_cov": float(np.mean(y26_r[me] <= q90_26_c[me])),
        })
    df_h = pd.DataFrame(hrows)
    df_h.to_csv(OUT / "v9_per_holiday_2026.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2026 Per-Holiday (V9 5-Year Full) ===")
    print(df_h.to_string(index=False))

    # Plot 2026 CNY N5_NB: V7 (3-yr) vs V9 (5-yr incl. 2022 9-day CNY!) vs Actual
    c_m = mrg[(mrg["corridor_id"] == "N5_NB") & (mrg["ev_春節"] == 1)].sort_values(["date", "time_slot_15m"]).reset_index(drop=True)
    dates = sorted(c_m["date"].unique())[4:10]
    sub = c_m[c_m["date"].isin(dates)].reset_index(drop=True)
    mae7 = float(np.mean(np.abs(sub["y_true_tt"] - sub["p50_v7"])))
    mae9 = float(np.mean(np.abs(sub["y_true_tt"] - sub["p50_v9"])))
    m22 = sub["date"] == dates[-1]
    mae7_22 = float(np.mean(np.abs(sub.loc[m22, "y_true_tt"] - sub.loc[m22, "p50_v7"])))
    mae9_22 = float(np.mean(np.abs(sub.loc[m22, "y_true_tt"] - sub.loc[m22, "p50_v9"])))

    fig, ax = plt.subplots(figsize=(13.8, 5.0))
    t = np.arange(len(sub))
    ax.fill_between(t, sub["p50_v9"], sub["p90_v9"], color="#93C5FD", alpha=0.38, label="V9 五年模型 P50–P90 風險區間")
    ax.plot(t, sub["p50_v7"], color="#94A3B8", linestyle="--", linewidth=1.4, label=f"V7 三年模型 (6日 MAE={mae7:.2f}分, 初六={mae7_22:.2f}分)")
    ax.plot(t, sub["p50_v9"], color="#DC2626", linewidth=1.8, label=f"V9 五年完整模型 2021–2025 (6日 MAE={mae9:.2f}分, 初六={mae9_22:.2f}分)")
    ax.plot(t, sub["y_true_tt"], color="#0F172A", linewidth=1.45, alpha=0.92, label="高公局實際旅行時間")
    lbls = ["02-17\n(初一)", "02-18\n(初二)", "02-19\n(初三)", "02-20\n(初四)", "02-21\n(初五)", "02-22\n(初六)"]
    tpos = [sub.index[sub["date"] == d][0] + 48 for d in dates]
    for d in dates:
        ax.axvline(sub.index[sub["date"] == d][0], color="#CBD5E1", linestyle=":", linewidth=1)
    ax.set_xticks(tpos); ax.set_xticklabels(lbls, fontsize=9.5)
    ax.set_ylabel("國5 北向旅行時間（分鐘）"); ax.set_xlabel("2026 春節連假收假尖峰日期（純 D-1 事前預測）")
    ax.set_title("圖 10：納入 2021–2025 五年全量資料（含 2022 九天春節初六）後，純 D-1 預測對 2026 初六的改善", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGS / "fig10_v9_5year_cny_fix.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved fig10_v9_5year_cny_fix.png! Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
