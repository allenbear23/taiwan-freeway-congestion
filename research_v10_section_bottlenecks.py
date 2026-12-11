# -*- coding: utf-8 -*-
"""V10 國1／國3 真實瓶頸路段（交流道門架間）細粒度建模與 2026 外部驗證。

動機：
  全廊道平均（375–427 km）會嚴重稀釋局部瓶頸壅塞，使 N1/N3 全廊道層級的
  congestion_level 僅出現 {0, 1}。但在門架對門架（section）層級，國1與國3
  存在顯著且穩定的重度壅塞（level 2: <60 km/h；level 3: <40 km/h）。

嚴格防洩漏設計：
  1. 僅使用 2022–2025 訓練資料統計各路段嚴重壅塞率（speed_kmh < 60），
     嚴格選出國1前 3 大、國3前 3 大瓶頸路段（共 6 路段）；2026 僅確認 section_id 存在性，
     絕不窺視 2026 任何車速或壅塞標籤。
  2. 僅以 2022–2025 訓練各路段專屬之 LightGBM + CatBoost 模型（4 類平衡分類器、
     log1p 旅行時間回歸、車速回歸），歷史統計特徵採嚴格 Leave-One-Date-Out (LODO)。
  3. 嚴格於 2026 未見外部測試集（與 v2_test_2026.parquet 完全對齊之 47 個基準日）
     評估 OVERALL 與 HOLIDAY 表現，並與歷史基線（Historical Baseline）公平比較。
"""
from __future__ import annotations

import json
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
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from research_v4_full_benchmark import CLASS_LABELS, align_proba  # noqa: E402
from research_v9_5year_expansion import build_rich_calendar_table  # noqa: E402

DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs" / "final_report" / "v10_sections"
FIG_DIR = ROOT / "outputs" / "final_report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

TRAIN_YEARS = (2022, 2023, 2024, 2025)
N1_N3_CORRIDORS = ["N1_NB", "N1_SB", "N3_NB", "N3_SB"]

# Accurate Taiwan freeway official interchange names for known major bottleneck gantries
# (interchange_ref.json is used as automatic fallback for any other section_id)
KNOWN_SECTION_LABELS: dict[str, tuple[str, str]] = {
    "N1_NB_01F0256N_01F0233N": ("國1北 台北→圓山 (25.6K→23.3K)", "國1北\n台北→圓山\n25.6–23.3K"),
    "N1_SB_01F0182S_01F0248S": ("國1南 內湖→台北 (18.2K→24.8K)", "國1南\n內湖→台北\n18.2–24.8K"),
    "N1_NB_01F0099N_01F0061N": ("國1北 汐止→五堵 (9.9K→6.1K)", "國1北\n汐止→五堵\n9.9–6.1K"),
    "N1_SB_01F0557S_01F0578S": ("國1南 內壢→中壢 (55.7K→57.8K)", "國1南\n內壢→中壢\n55.7–57.8K"),
    "N1_NB_01F0956N_01F0928N": ("國1北 新竹→竹北 (95.6K→92.8K)", "國1北\n新竹→竹北\n95.6–92.8K"),
    "N3_SB_03F0301S_03F0337S": ("國3南 安坑→中和 (30.1K→33.7K)", "國3南\n安坑→中和\n30.1–33.7K"),
    "N3_NB_03F0498N_03F0447N": ("國3北 三鶯→土城 (49.8K→44.7K)", "國3北\n三鶯→土城\n49.8–44.7K"),
    "N3_NB_03F0217N_03F0201N": ("國3北 木柵→木柵休 (21.7K→20.1K)", "國3北\n木柵路段\n21.7–20.1K"),
}


def load_interchange_ref() -> dict:
    ref_path = DATA_DIR / "interchange_ref.json"
    if ref_path.exists():
        with open(ref_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def format_section_label(
    section_id: str, corridor_id: str, km_from: float, dist_km: float, ref: dict
) -> tuple[str, str]:
    if section_id in KNOWN_SECTION_LABELS:
        return KNOWN_SECTION_LABELS[section_id]
    fw, direc = corridor_id.split("_")
    fw_zh = "國1" if fw == "N1" else ("國3" if fw == "N3" else fw)
    dir_zh = "北" if direc == "NB" else "南"
    km_to = km_from - dist_km if direc == "NB" else km_from + dist_km
    pts = ref.get(fw, [])
    if pts:
        n_from = min(pts, key=lambda x: abs(x[0] - km_from))[1]
        n_to = min(pts, key=lambda x: abs(x[0] - km_to))[1]
        name_part = f"{n_from}→{n_to}" if n_from != n_to else f"{n_from}段"
    else:
        name_part = section_id
    long_lbl = f"{fw_zh}{dir_zh} {name_part} ({km_from:.1f}K→{km_to:.1f}K)"
    short_lbl = f"{fw_zh}{dir_zh} {name_part}\n({km_from:.1f}K–{km_to:.1f}K)"
    return long_lbl, short_lbl


def select_top6_bottlenecks_strict(ref: dict) -> pd.DataFrame:
    """Select Top 3 N1 and Top 3 N3 bottleneck sections STRICTLY from 2022–2025 training data."""
    print("=== Step 1: Selecting Top 6 N1/N3 Bottlenecks Strictly from 2022–2025 ===", flush=True)
    # Only read section_id existence from 2026 (zero target/speed inspection!)
    s26_ids = set(
        pd.read_parquet(
            DATA_DIR / "section_features_2026.parquet",
            columns=["section_id", "corridor_id"],
            filters=[("corridor_id", "in", N1_N3_CORRIDORS)],
        )["section_id"].unique()
    )

    agg_parts = []
    for yr in TRAIN_YEARS:
        d = pd.read_parquet(
            DATA_DIR / f"section_features_{yr}.parquet",
            columns=["corridor_id", "section_id", "km_from", "dist_km", "speed_kmh", "congestion_level"],
            filters=[("corridor_id", "in", N1_N3_CORRIDORS)],
        )
        d["sev"] = (d["speed_kmh"] < 60.0).astype(np.int8)
        d["c3"] = (d["speed_kmh"] < 40.0).astype(np.int8)
        g = d.groupby(["corridor_id", "section_id"], as_index=False, sort=False).agg(
            n=("speed_kmh", "count"),
            sev_cnt=("sev", "sum"),
            c3_cnt=("c3", "sum"),
            spd_sum=("speed_kmh", "sum"),
            km_from=("km_from", "median"),
            dist_km=("dist_km", "median"),
        )
        g["year"] = yr
        agg_parts.append(g)
        print(f"  Scanned {yr}: {len(d):,} N1/N3 section-slot rows ({len(g)} sections)", flush=True)

    all_g = pd.concat(agg_parts, ignore_index=True)
    sec_stats = all_g.groupby(["corridor_id", "section_id"], as_index=False).agg(
        n_years=("year", "nunique"),
        n_train=("n", "sum"),
        sev_cnt=("sev_cnt", "sum"),
        c3_cnt=("c3_cnt", "sum"),
        spd_sum=("spd_sum", "sum"),
        km_from=("km_from", "median"),
        dist_km=("dist_km", "median"),
    )
    sec_stats["in_2026"] = sec_stats["section_id"].isin(s26_ids)
    sec_stats["train_severe_rate"] = sec_stats["sev_cnt"] / sec_stats["n_train"]
    sec_stats["train_c3_rate"] = sec_stats["c3_cnt"] / sec_stats["n_train"]
    sec_stats["train_mean_speed"] = sec_stats["spd_sum"] / sec_stats["n_train"]
    sec_stats["freeway"] = sec_stats["corridor_id"].str.split("_").str[0]

    # Valid across all 4 training years + present in 2026 + substantial severe congestion (>=5%)
    valid = sec_stats[
        (sec_stats["n_years"] == len(TRAIN_YEARS))
        & (sec_stats["in_2026"])
        & (sec_stats["train_severe_rate"] >= 0.05)
    ].copy()

    top_n1 = valid[valid["freeway"] == "N1"].sort_values("train_severe_rate", ascending=False).head(3)
    top_n3 = valid[valid["freeway"] == "N3"].sort_values("train_severe_rate", ascending=False).head(3)
    top6 = pd.concat([top_n1, top_n3], ignore_index=True)

    long_lbls, short_lbls = [], []
    for r in top6.itertuples():
        ll, sl = format_section_label(r.section_id, r.corridor_id, float(r.km_from), float(r.dist_km), ref)
        long_lbls.append(ll)
        short_lbls.append(sl)
    top6["label"] = long_lbls
    top6["short_label"] = short_lbls

    print("\n  Selected Top 6 Bottleneck Sections (strictly from 2022–2025):")
    for r in top6.itertuples():
        print(
            f"    {r.section_id:<26s} | {r.label:<30s} | dist={r.dist_km:.1f}km | "
            f"sev(<60)={r.train_severe_rate*100:5.2f}% | c3(<40)={r.train_c3_rate*100:5.2f}% | "
            f"mean_spd={r.train_mean_speed:5.1f}"
        )
    return top6


def load_selected_section_data(selected_ids: list[str], bench_dates_2026: set[pd.Timestamp]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 2022–2025 train and 2026 (47 benchmark dates) holdout for selected sections."""
    print("\n=== Step 2: Loading 2022–2025 Train & 2026 Holdout (47 Benchmark Dates) ===", flush=True)
    cols = [
        "date", "time_slot_15m", "corridor_id", "section_id",
        "km_from", "dist_km", "speed_kmh", "travel_time_min", "volume_15m", "congestion_level",
    ]
    tr_parts = []
    for yr in TRAIN_YEARS:
        d = pd.read_parquet(
            DATA_DIR / f"section_features_{yr}.parquet",
            columns=cols,
            filters=[("section_id", "in", selected_ids)],
        )
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        tr_parts.append(d)
    tr_all = pd.concat(tr_parts, ignore_index=True)

    te_all = pd.read_parquet(
        DATA_DIR / "section_features_2026.parquet",
        columns=cols,
        filters=[("section_id", "in", selected_ids)],
    )
    te_all["date"] = pd.to_datetime(te_all["date"]).dt.normalize()
    te_all = te_all[te_all["date"].isin(bench_dates_2026)].copy().reset_index(drop=True)

    # Re-verify congestion_level consistency
    for df in (tr_all, te_all):
        spd = df["speed_kmh"].to_numpy(dtype=float)
        df["congestion_level"] = np.where(
            spd >= 80.0, 0, np.where(spd >= 60.0, 1, np.where(spd >= 40.0, 2, 3))
        ).astype(int)

    print(
        f"  Train (2022–2025): {len(tr_all):,} rows, {tr_all['date'].nunique()} days across {tr_all['section_id'].nunique()} sections",
        flush=True,
    )
    print(
        f"  Test  (2026 holdout): {len(te_all):,} rows, {te_all['date'].nunique()} days across {te_all['section_id'].nunique()} sections",
        flush=True,
    )
    return tr_all, te_all


def build_section_features_lodo(
    tr_sec: pd.DataFrame, te_sec: pd.DataFrame, cal_tbl: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Merge rich V9 calendar features + slot/daylight features + strict LODO section profiles."""
    tr = tr_sec.merge(cal_tbl, on="date", how="left")
    te = te_sec.merge(cal_tbl, on="date", how="left")

    for d in (tr, te):
        sl = d["time_slot_15m"].astype(float)
        hr = sl // 4.0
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

    # Strict Leave-One-Date-Out section historical profiles on 2022–2025 training data
    specs = [
        ("slot_hol", ["time_slot_15m", "is_holiday_period"], 10.0),
        ("slot_wkd", ["time_slot_15m", "weekday"], 10.0),
        ("slot_dayoff", ["time_slot_15m", "is_day_off_det"], 10.0),
        ("slot_eve", ["time_slot_15m", "is_eve_of_dayoff"], 8.0),
        ("ev_day_hr", ["event_code", "event_day_index", "hour_int"], 6.0),
        ("ev_end_hr", ["event_code", "days_to_event_end", "hour_int"], 6.0),
        ("cny_hr", ["days_from_cny_eve", "hour_int"], 6.0),
        ("longend_hr", ["is_long_hol_last_day", "is_holiday_period", "hour_int"], 6.0),
        ("qm_hr", ["days_from_qingming", "hour_int"], 6.0),
    ]

    p_spd = float(tr["speed_kmh"].mean())
    p_tt = float(tr["travel_time_min"].mean())
    p_lvl = float(tr["congestion_level"].mean())
    p_sev = float(tr["severe_bin"].mean())

    for gname, gkeys, ms in specs:
        agg_all = tr.groupby(gkeys, sort=False).agg(
            cnt=("speed_kmh", "count"),
            sp_s=("speed_kmh", "sum"),
            tt_s=("travel_time_min", "sum"),
            lv_s=("congestion_level", "sum"),
            sv_s=("severe_bin", "sum"),
        ).reset_index()
        agg_day = tr.groupby(["date"] + gkeys, sort=False).agg(
            d_cnt=("speed_kmh", "count"),
            d_sp=("speed_kmh", "sum"),
            d_tt=("travel_time_min", "sum"),
            d_lv=("congestion_level", "sum"),
            d_sv=("severe_bin", "sum"),
        ).reset_index()

        tr_m = tr[gkeys + ["date"]].merge(agg_all, on=gkeys, how="left").merge(
            agg_day, on=["date"] + gkeys, how="left"
        )
        te_m = te[gkeys].merge(agg_all, on=gkeys, how="left")

        c_tr = (tr_m["cnt"].fillna(0) - tr_m["d_cnt"].fillna(0)).to_numpy(dtype=float)
        c_te = te_m["cnt"].fillna(0).to_numpy(dtype=float)

        for short, sc, dc, prior in (
            ("spd", "sp_s", "d_sp", p_spd),
            ("tt", "tt_s", "d_tt", p_tt),
            ("lvl", "lv_s", "d_lv", p_lvl),
            ("sev", "sv_s", "d_sv", p_sev),
        ):
            s_tr = (tr_m[sc].fillna(0) - tr_m[dc].fillna(0)).to_numpy(dtype=float)
            s_te = te_m[sc].fillna(0).to_numpy(dtype=float)
            tr[f"lodo_{gname}_{short}"] = (s_tr + ms * prior) / (c_tr + ms)
            te[f"lodo_{gname}_{short}"] = (s_te + ms * prior) / (c_te + ms)

    drop_cols = {
        "date", "corridor_id", "section_id", "km_from", "dist_km",
        "speed_kmh", "travel_time_min", "volume_15m", "congestion_level",
        "severe_bin", "hour_int", "sunrise_min", "sunset_min",
    }
    feat_cols = [c for c in tr.columns if c not in drop_cols]
    return tr, te, feat_cols


def predict_historical_baseline(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Historical Baseline strictly from 2022–2025: lookup by (time_slot_15m, is_holiday_period, weekday)."""
    keys_fine = ["time_slot_15m", "is_holiday_period", "weekday"]
    keys_coarse = ["time_slot_15m", "is_holiday_period"]

    tr_b = tr[keys_fine + ["speed_kmh", "travel_time_min", "congestion_level"]].copy()
    for c in CLASS_LABELS:
        tr_b[f"c{c}"] = (tr_b["congestion_level"] == c).astype(float)

    agg_fine = tr_b.groupby(keys_fine, as_index=False).agg(
        spd_f=("speed_kmh", "mean"),
        tt_f=("travel_time_min", "mean"),
        c0_f=("c0", "mean"),
        c1_f=("c1", "mean"),
        c2_f=("c2", "mean"),
        c3_f=("c3", "mean"),
    )
    agg_coarse = tr_b.groupby(keys_coarse, as_index=False).agg(
        spd_c=("speed_kmh", "mean"),
        tt_c=("travel_time_min", "mean"),
        c0_c=("c0", "mean"),
        c1_c=("c1", "mean"),
        c2_c=("c2", "mean"),
        c3_c=("c3", "mean"),
    )

    m = te[keys_fine].merge(agg_fine, on=keys_fine, how="left").merge(agg_coarse, on=keys_coarse, how="left")
    base_spd = m["spd_f"].fillna(m["spd_c"]).fillna(float(tr["speed_kmh"].mean())).to_numpy(dtype=float)
    base_tt = m["tt_f"].fillna(m["tt_c"]).fillna(float(tr["travel_time_min"].mean())).to_numpy(dtype=float)
    probs = np.column_stack([
        m[f"c{c}_f"].fillna(m[f"c{c}_c"]).fillna(float((tr["congestion_level"] == c).mean())).to_numpy(dtype=float)
        for c in CLASS_LABELS
    ])
    base_cls = probs.argmax(axis=1).astype(int)
    return base_cls, base_spd, base_tt


def fit_single_track(
    tr_use: pd.DataFrame, te_df: pd.DataFrame, feats: list[str], holiday_only: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit LGB + CatBoost (balanced 4-class classifier + log1p TT regressor + speed regressor)."""
    fc = [f for f in feats if float(tr_use[f].std(skipna=True) or 0.0) > 1e-8]
    Xtr = tr_use[fc].astype("float32")
    Xte = te_df[fc].astype("float32")

    y_cls = tr_use["congestion_level"].astype(int).to_numpy()
    y_log_tt = np.log1p(np.maximum(tr_use["travel_time_min"].astype(float).to_numpy(), 0.0))
    y_spd = tr_use["speed_kmh"].astype(float).to_numpy()

    if holiday_only:
        min_child, l2, depth_cb = 12, 2.5, 6
        sw_reg = None
    else:
        min_child, l2, depth_cb = 20, 3.0, 6
        sw_reg = np.where(
            tr_use["ev_春節"] == 1, 4.0, np.where(tr_use["is_holiday_period"] == 1, 2.5, 1.0)
        )

    # 1. Tempered-Balanced 4-class Classifier (LGB + CatBoost)
    # Using cw**0.4 avoids extreme probability distortion on narrow transitional classes (e.g. 60-80 km/h)
    # while still boosting recall on rare severe congestion classes (levels 2 & 3).
    classes = np.unique(y_cls)
    n_cls = len(classes)
    cw_raw = compute_class_weight("balanced", classes=classes, y=y_cls)
    cw_temp = (cw_raw ** 0.4) / float(np.mean(cw_raw ** 0.4))
    cw_dict = {int(c): float(w) for c, w in zip(classes, cw_temp)}

    lgb_cp = dict(
        objective="binary" if n_cls == 2 else "multiclass",
        n_estimators=320, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_lambda=l2,
        random_state=42, n_jobs=-1, verbose=-1, class_weight=cw_dict,
    )
    if n_cls > 2:
        lgb_cp["num_class"] = n_cls
    p_lgb = align_proba(lgb.LGBMClassifier(**lgb_cp).fit(Xtr, y_cls).predict_proba(Xte), classes)

    cb_c = CatBoostClassifier(
        loss_function="Logloss" if n_cls == 2 else "MultiClass",
        iterations=320, depth=depth_cb, learning_rate=0.04, l2_leaf_reg=l2 + 1.0,
        random_seed=42, verbose=0, thread_count=6, class_weights=cw_temp.tolist(),
    ).fit(Xtr, y_cls)
    p_cb = align_proba(cb_c.predict_proba(Xte), cb_c.classes_)
    proba = 0.5 * p_lgb + 0.5 * p_cb

    # 2. Travel Time Regressor on log1p(travel_time_min) (LGB L1 + CatBoost MAE)
    lgb_rp = dict(
        n_estimators=320, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_lambda=l2,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    tt_lgb = np.expm1(
        lgb.LGBMRegressor(objective="regression_l1", **lgb_rp)
        .fit(Xtr, y_log_tt, sample_weight=sw_reg)
        .predict(Xte)
    )
    tt_cb = np.expm1(
        CatBoostRegressor(
            loss_function="MAE", iterations=320, depth=depth_cb, learning_rate=0.04,
            l2_leaf_reg=l2 + 1.0, random_seed=42, verbose=0, thread_count=6,
        )
        .fit(Xtr, y_log_tt, sample_weight=sw_reg)
        .predict(Xte)
    )
    pred_tt = np.maximum(0.5 * tt_lgb + 0.5 * tt_cb, 0.1)

    # 3. Speed Regressor on speed_kmh (LGB L1 + CatBoost MAE)
    spd_lgb = (
        lgb.LGBMRegressor(objective="regression_l1", **lgb_rp)
        .fit(Xtr, y_spd, sample_weight=sw_reg)
        .predict(Xte)
    )
    spd_cb = (
        CatBoostRegressor(
            loss_function="MAE", iterations=320, depth=depth_cb, learning_rate=0.04,
            l2_leaf_reg=l2 + 1.0, random_seed=42, verbose=0, thread_count=6,
        )
        .fit(Xtr, y_spd, sample_weight=sw_reg)
        .predict(Xte)
    )
    pred_spd = np.clip(0.5 * spd_lgb + 0.5 * spd_cb, 5.0, 125.0)
    return proba, pred_spd, pred_tt


def fit_and_predict_section(
    tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train All-Day + Holiday-Specialist LGB+CatBoost models and blend with fixed a-priori 0.35 weight on holidays."""
    p_all, spd_all, tt_all = fit_single_track(tr, te, feats, holiday_only=False)

    mh = (tr["is_holiday_period"] == 1) | (tr["is_window_start"] == 1) | (tr["is_window_end"] == 1)
    tr_hol = tr.loc[mh].reset_index(drop=True)
    p_hol, spd_hol, tt_hol = fit_single_track(tr_hol, te, feats, holiday_only=True)

    ih = te["is_holiday_period"].to_numpy() == 1
    w_hol = 0.35  # Fixed a-priori blend weight (zero tuning on 2026)
    proba = p_all.copy()
    pred_spd = spd_all.copy()
    pred_tt = tt_all.copy()
    proba[ih] = (1.0 - w_hol) * p_all[ih] + w_hol * p_hol[ih]
    pred_spd[ih] = (1.0 - w_hol) * spd_all[ih] + w_hol * spd_hol[ih]
    pred_tt[ih] = (1.0 - w_hol) * tt_all[ih] + w_hol * tt_hol[ih]
    pred_cls = proba.argmax(axis=1).astype(int)
    return proba, pred_cls, pred_spd, pred_tt


def compute_slice_metrics(
    y_cls: np.ndarray, y_spd: np.ndarray, y_tt: np.ndarray,
    p_cls: np.ndarray, p_spd: np.ndarray, p_tt: np.ndarray,
) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_cls, p_cls, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "severe_recall": float(recall_score(y_cls >= 2, p_cls >= 2, zero_division=0)),
        "severe_precision": float(precision_score(y_cls >= 2, p_cls >= 2, zero_division=0)),
        "speed_mae": float(np.mean(np.abs(y_spd - p_spd))),
        "tt_mae": float(np.mean(np.abs(y_tt - p_tt))),
    }


def make_figure(res_df: pd.DataFrame, top6: pd.DataFrame) -> None:
    """Generate crisp 300-DPI Traditional Chinese 2x3 figure (OVERALL & HOLIDAY) across Top 6 sections."""
    order = top6["section_id"].tolist()
    short_map = dict(zip(top6["section_id"], top6["short_label"]))
    x_labels = [short_map[s] for s in order]

    x = np.arange(len(order))
    w = 0.36
    c_base = "#94A3B8"
    c_v10 = "#DC2626"

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.4))

    panels = [
        ("base_macro_f1", "v10_macro_f1", "4 類壅塞 Macro F1（越高越好）", "Macro F1", "{:.3f}"),
        ("base_severe_recall", "v10_severe_recall", "嚴重壅塞召回率（等級 ≥ 2，越高越好）", "Recall", "{:.3f}"),
        ("base_speed_mae", "v10_speed_mae", "車速預測 MAE（km/h，越低越好）", "Speed MAE (km/h)", "{:.2f}"),
    ]
    rows_meta = [
        ("OVERALL", "【全期間 47 日】"),
        ("HOLIDAY", "【連假期間 22 日】"),
    ]

    for r_idx, (split_name, row_tag) in enumerate(rows_meta):
        sub = res_df[(res_df["split"] == split_name) & (res_df["section_id"].isin(order))].copy()
        sub["ord"] = sub["section_id"].map({s: i for i, s in enumerate(order)})
        sub = sub.sort_values("ord").reset_index(drop=True)

        for c_idx, (cb, cv, title, ylabel, fmt) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            vb = sub[cb].to_numpy(dtype=float)
            vv = sub[cv].to_numpy(dtype=float)
            b1 = ax.bar(x - w / 2, vb, width=w, color=c_base, label="歷史基線 (2022–2025 同期平均)", edgecolor="white", linewidth=0.6)
            b2 = ax.bar(x + w / 2, vv, width=w, color=c_v10, label="V10 路段專屬模型 (LGB+CatBoost)", edgecolor="white", linewidth=0.6)

            ymax = max(float(vb.max()), float(vv.max()), 0.1)
            ax.set_ylim(0, ymax * 1.26)
            for rect in b1:
                h = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, h + ymax * 0.018, fmt.format(h),
                        ha="center", va="bottom", fontsize=7.6, color="#475569")
            for rect in b2:
                h = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, h + ymax * 0.018, fmt.format(h),
                        ha="center", va="bottom", fontsize=7.8, color="#991B1B")

            ax.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=1.1)
            ax.text(1.0, ymax * 1.16, "國道1號 (N1) 前三大瓶頸", ha="center", va="center",
                    fontsize=8.6, color="#334155")
            ax.text(4.0, ymax * 1.16, "國道3號 (N3) 前三大瓶頸", ha="center", va="center",
                    fontsize=8.6, color="#334155")

            ax.set_xticks(x)
            ax.set_xticklabels(x_labels, fontsize=8.0, linespacing=1.15)
            ax.set_ylabel(ylabel, fontsize=9.5)
            ax.set_title(f"{row_tag}{title}", fontsize=10.4, pad=8)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=2, frameon=False, fontsize=10.5)
    fig.suptitle(
        "圖 11：國1／國3 六大真實瓶頸路段 D-1 事前預測（2022–2025 訓練 → 2026 外部 47 日驗證，解決全廊道平均稀釋問題）",
        fontsize=12.6, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935], h_pad=2.2, w_pad=1.6)
    fig_path = FIG_DIR / "fig11_n1_n3_bottleneck_segments.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {fig_path}", flush=True)


def main():
    t0 = time.perf_counter()
    ref = load_interchange_ref()

    # Exact 47 benchmark dates from v2_test_2026.parquet
    t26_ref = pd.read_parquet(DATA_DIR / "v2_test_2026.parquet", columns=["date"])
    bench_dates_2026 = set(pd.to_datetime(t26_ref["date"]).dt.normalize().unique())
    print(f"Benchmark 2026 holdout dates: {len(bench_dates_2026)} days", flush=True)

    # Step 1: Strictly select Top 6 N1/N3 bottleneck sections from 2022–2025
    top6 = select_top6_bottlenecks_strict(ref)
    selected_ids = top6["section_id"].tolist()

    # Step 2: Load train (2022–2025) & test (2026 47 dates) for the 6 selected sections
    tr_all, te_all = load_selected_section_data(selected_ids, bench_dates_2026)

    # Step 3: Build rich D-1 calendar table (V9) once for all dates
    all_dates = pd.concat([tr_all["date"], te_all["date"]], ignore_index=True)
    cal_tbl = build_rich_calendar_table(all_dates)

    # Step 4: Train & evaluate per section
    print("\n=== Step 3: Per-Section LODO Feature Engineering + LGB/CatBoost Training ===", flush=True)
    summary_rows = []
    pred_frames = []

    for r in top6.itertuples():
        ts = time.perf_counter()
        sid = r.section_id
        tr_sec = tr_all[tr_all["section_id"] == sid].reset_index(drop=True)
        te_sec = te_all[te_all["section_id"] == sid].reset_index(drop=True)

        tr_f, te_f, feats = build_section_features_lodo(tr_sec, te_sec, cal_tbl)
        base_cls, base_spd, base_tt = predict_historical_baseline(tr_f, te_f)
        proba, v10_cls, v10_spd, v10_tt = fit_and_predict_section(tr_f, te_f, feats)

        y_cls = te_f["congestion_level"].to_numpy(dtype=int)
        y_spd = te_f["speed_kmh"].to_numpy(dtype=float)
        y_tt = te_f["travel_time_min"].to_numpy(dtype=float)
        is_hol = te_f["is_holiday_period"].to_numpy() == 1

        pred_frames.append(pd.DataFrame({
            "date": te_f["date"].dt.strftime("%Y-%m-%d"),
            "section_id": sid,
            "corridor_id": r.corridor_id,
            "label": r.label,
            "time_slot_15m": te_f["time_slot_15m"].astype(int),
            "is_holiday_period": is_hol.astype(int),
            "y_true_class": y_cls,
            "y_true_speed": y_spd,
            "y_true_tt": y_tt,
            "base_pred_class": base_cls,
            "base_pred_speed": base_spd,
            "base_pred_tt": base_tt,
            "v10_pred_class": v10_cls,
            "v10_pred_speed": v10_spd,
            "v10_pred_tt": v10_tt,
            **{f"v10_prob_c{c}": proba[:, c] for c in CLASS_LABELS},
        }))

        for split_name, mask in (("OVERALL", np.ones(len(te_f), dtype=bool)), ("HOLIDAY", is_hol)):
            mb = compute_slice_metrics(
                y_cls[mask], y_spd[mask], y_tt[mask],
                base_cls[mask], base_spd[mask], base_tt[mask],
            )
            mv = compute_slice_metrics(
                y_cls[mask], y_spd[mask], y_tt[mask],
                v10_cls[mask], v10_spd[mask], v10_tt[mask],
            )
            summary_rows.append({
                "split": split_name,
                "freeway": r.freeway,
                "corridor_id": r.corridor_id,
                "section_id": sid,
                "label": r.label,
                "km_from": round(float(r.km_from), 1),
                "dist_km": round(float(r.dist_km), 2),
                "train_severe_rate_22_25": round(float(r.train_severe_rate), 4),
                "n_rows_2026": int(mask.sum()),
                "n_severe_2026": int((y_cls[mask] >= 2).sum()),
                "severe_rate_2026": round(float((y_cls[mask] >= 2).mean()), 4),
                "base_macro_f1": round(mb["macro_f1"], 4),
                "v10_macro_f1": round(mv["macro_f1"], 4),
                "delta_macro_f1": round(mv["macro_f1"] - mb["macro_f1"], 4),
                "base_severe_recall": round(mb["severe_recall"], 4),
                "v10_severe_recall": round(mv["severe_recall"], 4),
                "delta_severe_recall": round(mv["severe_recall"] - mb["severe_recall"], 4),
                "base_severe_precision": round(mb["severe_precision"], 4),
                "v10_severe_precision": round(mv["severe_precision"], 4),
                "delta_severe_precision": round(mv["severe_precision"] - mb["severe_precision"], 4),
                "base_speed_mae": round(mb["speed_mae"], 3),
                "v10_speed_mae": round(mv["speed_mae"], 3),
                "delta_speed_mae": round(mv["speed_mae"] - mb["speed_mae"], 3),
                "base_tt_mae": round(mb["tt_mae"], 3),
                "v10_tt_mae": round(mv["tt_mae"], 3),
                "delta_tt_mae": round(mv["tt_mae"] - mb["tt_mae"], 3),
            })

        ov_row = summary_rows[-2]
        ho_row = summary_rows[-1]
        print(
            f"  [{sid}] {r.label} ({time.perf_counter()-ts:.1f}s)\n"
            f"    OVERALL (n={ov_row['n_rows_2026']}, sev={ov_row['severe_rate_2026']*100:.1f}%): "
            f"F1 {ov_row['base_macro_f1']:.4f}->{ov_row['v10_macro_f1']:.4f} | "
            f"Rec {ov_row['base_severe_recall']:.4f}->{ov_row['v10_severe_recall']:.4f} | "
            f"Prec {ov_row['base_severe_precision']:.4f}->{ov_row['v10_severe_precision']:.4f} | "
            f"SpdMAE {ov_row['base_speed_mae']:.2f}->{ov_row['v10_speed_mae']:.2f} | "
            f"TTMAE {ov_row['base_tt_mae']:.2f}->{ov_row['v10_tt_mae']:.2f}\n"
            f"    HOLIDAY (n={ho_row['n_rows_2026']}, sev={ho_row['severe_rate_2026']*100:.1f}%): "
            f"F1 {ho_row['base_macro_f1']:.4f}->{ho_row['v10_macro_f1']:.4f} | "
            f"Rec {ho_row['base_severe_recall']:.4f}->{ho_row['v10_severe_recall']:.4f} | "
            f"Prec {ho_row['base_severe_precision']:.4f}->{ho_row['v10_severe_precision']:.4f} | "
            f"SpdMAE {ho_row['base_speed_mae']:.2f}->{ho_row['v10_speed_mae']:.2f} | "
            f"TTMAE {ho_row['base_tt_mae']:.2f}->{ho_row['v10_tt_mae']:.2f}",
            flush=True,
        )

    # Pooled & Macro-Average summary rows across the 6 sections
    preds_all = pd.concat(pred_frames, ignore_index=True)
    sec_df = pd.DataFrame(summary_rows)
    agg_rows = []
    for split_name in ("OVERALL", "HOLIDAY"):
        sub_s = sec_df[sec_df["split"] == split_name]
        agg_rows.append({
            "split": split_name,
            "freeway": "ALL",
            "corridor_id": "N1_N3_TOP6",
            "section_id": "MACRO_AVG_6SEC",
            "label": "六大瓶頸路段平均",
            "km_from": np.nan,
            "dist_km": round(float(sub_s["dist_km"].mean()), 2),
            "train_severe_rate_22_25": round(float(sub_s["train_severe_rate_22_25"].mean()), 4),
            "n_rows_2026": int(sub_s["n_rows_2026"].sum()),
            "n_severe_2026": int(sub_s["n_severe_2026"].sum()),
            "severe_rate_2026": round(float(sub_s["severe_rate_2026"].mean()), 4),
            "base_macro_f1": round(float(sub_s["base_macro_f1"].mean()), 4),
            "v10_macro_f1": round(float(sub_s["v10_macro_f1"].mean()), 4),
            "delta_macro_f1": round(float(sub_s["delta_macro_f1"].mean()), 4),
            "base_severe_recall": round(float(sub_s["base_severe_recall"].mean()), 4),
            "v10_severe_recall": round(float(sub_s["v10_severe_recall"].mean()), 4),
            "delta_severe_recall": round(float(sub_s["delta_severe_recall"].mean()), 4),
            "base_severe_precision": round(float(sub_s["base_severe_precision"].mean()), 4),
            "v10_severe_precision": round(float(sub_s["v10_severe_precision"].mean()), 4),
            "delta_severe_precision": round(float(sub_s["delta_severe_precision"].mean()), 4),
            "base_speed_mae": round(float(sub_s["base_speed_mae"].mean()), 3),
            "v10_speed_mae": round(float(sub_s["v10_speed_mae"].mean()), 3),
            "delta_speed_mae": round(float(sub_s["delta_speed_mae"].mean()), 3),
            "base_tt_mae": round(float(sub_s["base_tt_mae"].mean()), 3),
            "v10_tt_mae": round(float(sub_s["v10_tt_mae"].mean()), 3),
            "delta_tt_mae": round(float(sub_s["delta_tt_mae"].mean()), 3),
        })

        mp = np.ones(len(preds_all), dtype=bool) if split_name == "OVERALL" else (preds_all["is_holiday_period"].to_numpy() == 1)
        mb_p = compute_slice_metrics(
            preds_all.loc[mp, "y_true_class"].to_numpy(int),
            preds_all.loc[mp, "y_true_speed"].to_numpy(float),
            preds_all.loc[mp, "y_true_tt"].to_numpy(float),
            preds_all.loc[mp, "base_pred_class"].to_numpy(int),
            preds_all.loc[mp, "base_pred_speed"].to_numpy(float),
            preds_all.loc[mp, "base_pred_tt"].to_numpy(float),
        )
        mv_p = compute_slice_metrics(
            preds_all.loc[mp, "y_true_class"].to_numpy(int),
            preds_all.loc[mp, "y_true_speed"].to_numpy(float),
            preds_all.loc[mp, "y_true_tt"].to_numpy(float),
            preds_all.loc[mp, "v10_pred_class"].to_numpy(int),
            preds_all.loc[mp, "v10_pred_speed"].to_numpy(float),
            preds_all.loc[mp, "v10_pred_tt"].to_numpy(float),
        )
        agg_rows.append({
            "split": split_name,
            "freeway": "ALL",
            "corridor_id": "N1_N3_TOP6",
            "section_id": "POOLED_6SEC",
            "label": "六大瓶頸路段彙總",
            "km_from": np.nan,
            "dist_km": round(float(sub_s["dist_km"].mean()), 2),
            "train_severe_rate_22_25": round(float(sub_s["train_severe_rate_22_25"].mean()), 4),
            "n_rows_2026": int(mp.sum()),
            "n_severe_2026": int((preds_all.loc[mp, "y_true_class"].to_numpy(int) >= 2).sum()),
            "severe_rate_2026": round(float((preds_all.loc[mp, "y_true_class"].to_numpy(int) >= 2).mean()), 4),
            "base_macro_f1": round(mb_p["macro_f1"], 4),
            "v10_macro_f1": round(mv_p["macro_f1"], 4),
            "delta_macro_f1": round(mv_p["macro_f1"] - mb_p["macro_f1"], 4),
            "base_severe_recall": round(mb_p["severe_recall"], 4),
            "v10_severe_recall": round(mv_p["severe_recall"], 4),
            "delta_severe_recall": round(mv_p["severe_recall"] - mb_p["severe_recall"], 4),
            "base_severe_precision": round(mb_p["severe_precision"], 4),
            "v10_severe_precision": round(mv_p["severe_precision"], 4),
            "delta_severe_precision": round(mv_p["severe_precision"] - mb_p["severe_precision"], 4),
            "base_speed_mae": round(mb_p["speed_mae"], 3),
            "v10_speed_mae": round(mv_p["speed_mae"], 3),
            "delta_speed_mae": round(mv_p["speed_mae"] - mb_p["speed_mae"], 3),
            "base_tt_mae": round(mb_p["tt_mae"], 3),
            "v10_tt_mae": round(mv_p["tt_mae"], 3),
            "delta_tt_mae": round(mv_p["tt_mae"] - mb_p["tt_mae"], 3),
        })

    final_df = pd.concat([sec_df, pd.DataFrame(agg_rows)], ignore_index=True)
    csv_path = OUT_DIR / "bottleneck_sections_2026.csv"
    final_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    preds_all.to_csv(OUT_DIR / "predictions_2026_v10_sections.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved metrics CSV: {csv_path}", flush=True)

    print("\n=== 2026 Holdout Summary (OVERALL) ===")
    cols_show = [
        "section_id", "label", "severe_rate_2026",
        "base_macro_f1", "v10_macro_f1",
        "base_severe_recall", "v10_severe_recall",
        "base_severe_precision", "v10_severe_precision",
        "base_speed_mae", "v10_speed_mae",
        "base_tt_mae", "v10_tt_mae",
    ]
    print(final_df[final_df["split"] == "OVERALL"][cols_show].to_string(index=False))

    print("\n=== 2026 Holdout Summary (HOLIDAY) ===")
    print(final_df[final_df["split"] == "HOLIDAY"][cols_show].to_string(index=False))

    make_figure(final_df, top6)
    print(f"\nAll done in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
