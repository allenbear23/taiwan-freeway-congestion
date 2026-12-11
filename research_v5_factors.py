# -*- coding: utf-8 -*-
"""V5 特別因素探索、消融驗證與全線優化（涵蓋國道 1、3、5 雙向 6 走廊）。

嚴格防洩漏：
  - 所有 6 組新特別因素（農曆精確日序、太陽日出日落幾何、雙向預期心理、
    2023-2026 完整交管規則、精簡走廊專屬氣象、局部瓶頸比例）皆 100% 為 D-1 可取得之真實/確定性特徵。
  - 消融與特徵選擇嚴格在 2025 validation 執行，完全不偷看 2026 holdout。
  - 最終在 2026 holdout 上逐走廊（N1_NB/SB, N3_NB/SB, N5_NB/SB）對比 V4 vs V5。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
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
import optimize_v2 as o2  # noqa: E402
from research_v4_full_benchmark import (  # noqa: E402
    CLASS_LABELS, COR_DUMMIES, add_deterministic_dayoff, align_proba,
    apply_conformal_p90, apply_temperature, eval_metrics, fit_conformal_p90,
    fit_temperature, get_schema_safe_features,
)

OUT = ROOT / "outputs" / "final_report"
OUT.mkdir(parents=True, exist_ok=True)


def _solar_sunrise_sunset_minutes(day_of_year: int, lat_deg: float = 24.0, lon_deg: float = 121.0) -> tuple[float, float]:
    """純天文公式計算台灣（24°N, 121°E, UTC+8）當日日出與日落分鐘數（自 00:00 起）。"""
    gamma = 2.0 * math.pi / 365.0 * (day_of_year - 1)
    decl = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
            - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
            - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma))
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
                       - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma))
    lat_rad = math.radians(lat_deg)
    zenith = math.radians(90.833)
    cos_ha = (math.cos(zenith) / (math.cos(lat_rad) * math.cos(decl))) - math.tan(lat_rad) * math.tan(decl)
    cos_ha = max(-1.0, min(1.0, cos_ha))
    ha_deg = math.degrees(math.acos(cos_ha))
    tz_offset = 8.0 * 60.0
    solar_noon = 720.0 - 4.0 * lon_deg - eqtime + tz_offset
    sunrise = solar_noon - 4.0 * ha_deg
    sunset = solar_noon + 4.0 * ha_deg
    return sunrise, sunset


def _build_date_lookup(dates: pd.Series) -> pd.DataFrame:
    """對所有出現的日期（含前後延伸）計算農曆、節氣、日照與連假預期心理特徵。"""
    u_dates = sorted(pd.to_datetime(dates).dt.normalize().unique())
    # Build complete holiday set from config.HOLIDAY_EVENTS (2023-2026)
    hol_set = set()
    for ev in config.HOLIDAY_EVENTS:
        for d in pd.date_range(ev["start"], ev["end"], freq="D"):
            hol_set.add(d.normalize())

    def is_day_off(d: pd.Timestamp) -> bool:
        return (d in hol_set) or (d.weekday() >= 5)

    # Precompute CNY eve & Qingming exact date per year (2023-2026)
    cny_eve_by_year = {}
    qingming_by_year = {}
    for yr in range(2022, 2027):
        for d in pd.date_range(f"{yr}-01-15", f"{yr}-02-25", freq="D"):
            lun = Solar.fromYmd(d.year, d.month, d.day).getLunar()
            if lun.getMonth() == 1 and lun.getDay() == 1:
                cny_eve_by_year[yr] = (d - pd.Timedelta(days=1)).normalize()
                break
        for d in pd.date_range(f"{yr}-04-01", f"{yr}-04-08", freq="D"):
            jq = Solar.fromYmd(d.year, d.month, d.day).getLunar().getJieQi()
            if jq == "清明":
                qingming_by_year[yr] = d.normalize()
                break

    rows = []
    for d in u_dates:
        d = pd.Timestamp(d).normalize()
        sol = Solar.fromYmd(d.year, d.month, d.day)
        lun = sol.getLunar()
        lm = abs(int(lun.getMonth()))
        ld = int(lun.getDay())

        # Days from CNY eve
        eve = cny_eve_by_year.get(d.year)
        d_cny = int((d - eve).days) if eve is not None else 99
        if d_cny < -6 or d_cny > 12:
            d_cny_clip = 20
        else:
            d_cny_clip = d_cny

        # Days from Qingming exact day
        qm = qingming_by_year.get(d.year)
        d_qm = int((d - qm).days) if qm is not None else 99
        d_qm_clip = d_qm if -5 <= d_qm <= 5 else 20

        # Solar sunrise/sunset
        sr, ss = _solar_sunrise_sunset_minutes(d.timetuple().tm_yday)

        # Anticipatory / day-off streak
        off_today = is_day_off(d)
        off_prev = is_day_off(d - pd.Timedelta(days=1))
        off_next = is_day_off(d + pd.Timedelta(days=1))
        off_next2 = is_day_off(d + pd.Timedelta(days=2))

        so_far = 0
        cur = d
        while is_day_off(cur) and so_far < 15:
            so_far += 1
            cur -= pd.Timedelta(days=1)
        rem = 0
        cur = d
        while is_day_off(cur) and rem < 15:
            rem += 1
            cur += pd.Timedelta(days=1)

        rows.append({
            "date": d,
            # G1_LUNAR
            "lunar_month": float(lm),
            "lunar_day": float(ld),
            "lunar_day_sin": math.sin(2.0 * math.pi * ld / 30.0),
            "lunar_day_cos": math.cos(2.0 * math.pi * ld / 30.0),
            "is_cny_eve": float(d_cny == 0),
            "is_cny_d1": float(d_cny == 1),
            "is_cny_d2": float(d_cny == 2),
            "is_cny_d3_d4": float(d_cny in (3, 4)),
            "is_cny_d5": float(d_cny == 5),
            "days_from_cny_eve": float(d_cny_clip),
            "is_qingming_exact": float(d_qm == 0),
            "days_from_qingming": float(d_qm_clip),
            "is_dragonboat_exact": float(lm == 5 and ld == 5),
            "is_midautumn_exact": float(lm == 8 and ld == 15),
            "is_lunar_1_15": float(ld in (1, 15)),
            # G2_SOLAR (daily part)
            "sunrise_min": sr,
            "sunset_min": ss,
            "daylight_hours": (ss - sr) / 60.0,
            # G3_ANTICIP
            "prev_day_off": float(off_prev),
            "next_day_off": float(off_next),
            "is_eve_of_dayoff": float((not off_today) and off_next),
            "is_last_day_before_work": float(off_today and (not off_next)),
            "is_penultimate_holiday": float(off_today and off_next and (not off_next2)),
            "consec_off_so_far": float(so_far),
            "consec_off_remaining": float(rem),
        })
    return pd.DataFrame(rows)


def enrich_v5_factors(df: pd.DataFrame, date_lkp: pd.DataFrame) -> pd.DataFrame:
    d = add_deterministic_dayoff(df)
    d = d.merge(date_lkp, on="date", how="left")
    slot_min = pd.to_numeric(d["time_slot_15m"], errors="coerce").fillna(0).to_numpy(dtype=float) * 15.0

    # G2_SOLAR (slot-level)
    d["is_daylight"] = ((slot_min >= d["sunrise_min"]) & (slot_min <= d["sunset_min"])).astype(float)
    d["min_to_sunset"] = (d["sunset_min"] - slot_min).clip(-360.0, 600.0)
    d["min_since_sunrise"] = (slot_min - d["sunrise_min"]).clip(-360.0, 900.0)
    d["is_pre_sunset_2h"] = ((d["sunset_min"] - slot_min >= 0) & (d["sunset_min"] - slot_min <= 120)).astype(float)

    # G4_POLICY (deterministic 2023-2026 across all 6 corridors)
    is_hol = pd.to_numeric(d["is_holiday_period"], errors="coerce").fillna(0).to_numpy(dtype=float)
    is_ret = pd.to_numeric(d["is_return_window"], errors="coerce").fillna(0).to_numpy(dtype=float)
    cor = d["corridor_id"].to_numpy()
    # 00:00-05:00 free toll during holiday periods
    d["free_toll_active_v5"] = ((is_hol == 1) & (slot_min < 300.0)).astype(float)
    d["min_to_free_toll_end_v5"] = np.where(is_hol == 1, np.clip(300.0 - slot_min, -300.0, 300.0), -300.0)
    # N5_NB return HOV 13:00-18:00 (780-1080 min); N1_NB/N3_NB CNY/holiday return HOV 13:00-18:00
    hov_cond = (((cor == "N5_NB") & (is_hol == 1) & (slot_min >= 780.0) & (slot_min < 1080.0)) |
                ((np.isin(cor, ["N1_NB", "N3_NB"])) & (is_ret == 1) & (slot_min >= 780.0) & (slot_min < 1080.0)))
    d["hov_active_v5"] = hov_cond.astype(float)
    d["min_to_hov_release_v5"] = np.where(
        (is_hol == 1) & np.isin(cor, ["N5_NB", "N1_NB", "N3_NB"]),
        np.clip(1080.0 - slot_min, -360.0, 480.0), -360.0
    )
    d["n3_discount_active_v5"] = ((is_hol == 1) & np.isin(cor, ["N3_NB", "N3_SB"])).astype(float)

    # G5_WX_COMPACT (already in parquet, add good-weather indicator)
    p_sum = pd.to_numeric(d.get("cor_precip_sum_d1", 0), errors="coerce").fillna(0)
    t_mean = pd.to_numeric(d.get("cor_temp_mean_d1", 23), errors="coerce").fillna(23)
    d["is_good_weather_d1"] = ((p_sum < 1.0) & (t_mean >= 18.0) & (t_mean <= 29.0)).astype(float)

    # G6_BOTTLENECK (low-collinearity ratios from train-only historical stats)
    h_spd = pd.to_numeric(d["hist_mean_speed"], errors="coerce").fillna(85.0)
    h_tt = pd.to_numeric(d["hist_mean_travel"], errors="coerce").fillna(100.0)
    h_p90 = pd.to_numeric(d["hist_p90_travel"], errors="coerce").fillna(110.0)
    h_smin = pd.to_numeric(d["hist_sec_speed_min"], errors="coerce").fillna(80.0)
    d["hist_travel_p90_ratio"] = h_p90 / h_tt.clip(lower=1.0)
    d["hist_speed_min_ratio"] = h_smin / h_spd.clip(lower=1.0)
    return d


FACTOR_GROUPS = {
    "G1_LUNAR": [
        "lunar_month", "lunar_day", "lunar_day_sin", "lunar_day_cos",
        "is_cny_eve", "is_cny_d1", "is_cny_d2", "is_cny_d3_d4", "is_cny_d5",
        "days_from_cny_eve", "is_qingming_exact", "days_from_qingming",
        "is_dragonboat_exact", "is_midautumn_exact", "is_lunar_1_15",
    ],
    "G2_SOLAR": [
        "daylight_hours", "is_daylight", "min_to_sunset", "min_since_sunrise", "is_pre_sunset_2h",
    ],
    "G3_ANTICIP": [
        "prev_day_off", "next_day_off", "is_eve_of_dayoff", "is_last_day_before_work",
        "is_penultimate_holiday", "consec_off_so_far", "consec_off_remaining",
    ],
    "G4_POLICY": [
        "free_toll_active_v5", "min_to_free_toll_end_v5", "hov_active_v5",
        "min_to_hov_release_v5", "n3_discount_active_v5",
    ],
    "G5_WX_COMPACT": [
        "cor_precip_sum_d1", "cor_rain_hours_d1", "cor_precip_3d",
        "cor_temp_mean_d1", "cor_wind_max_d1", "precip_scissors_tpe_hsc_d1", "is_good_weather_d1",
    ],
    "G6_BOTTLENECK": [
        "hist_travel_p90_ratio", "hist_speed_min_ratio", "hist_sec_slow_share",
    ],
}


def eval_per_corr_cb_lgb(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]):
    """快速且強健的分走廊 LGB+CatBoost (log1p) 評測，回傳整體、N1/N3、N5 分組指標與預測。"""
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    proba_all = np.zeros((n, 4), dtype=float)
    p50_all = np.zeros(n, dtype=float)
    p90_all = np.zeros(n, dtype=float)

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr.loc[m_tr], te.loc[m_te]
        fc = [f for f in feats if f not in COR_DUMMIES and f in tr_c.columns and
              float(pd.to_numeric(tr_c[f], errors="coerce").std(skipna=True) or 0) > 1e-8]
        Xtr = tr_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
        Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
        ytr = tr_c["congestion_level"].astype(int).to_numpy()
        y_log = np.log1p(np.maximum(tr_c["travel_time_min"].astype(float).to_numpy(), 0.0))
        classes = np.unique(ytr)
        n_cls = len(classes)
        cw = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

        # LGBM
        lgb_cp = dict(objective="binary" if n_cls == 2 else "multiclass",
                      n_estimators=280, learning_rate=0.04, num_leaves=31, min_child_samples=25,
                      subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
                      random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight="balanced")
        if n_cls > 2:
            lgb_cp["num_class"] = n_cls
        p_lgb = align_proba(lgb.LGBMClassifier(**lgb_cp).fit(Xtr, ytr).predict_proba(Xte),
                            classes if n_cls == 2 else classes)
        lgb_rp = dict(objective="quantile", n_estimators=320, learning_rate=0.04, num_leaves=31,
                      min_child_samples=25, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
                      reg_lambda=3.0, random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
        l50 = np.expm1(lgb.LGBMRegressor(**lgb_rp, alpha=0.5).fit(Xtr, y_log).predict(Xte))
        l90 = np.maximum(np.expm1(lgb.LGBMRegressor(**lgb_rp, alpha=0.9).fit(Xtr, y_log).predict(Xte)), l50)

        # CatBoost
        cb_c = CatBoostClassifier(loss_function="Logloss" if n_cls == 2 else "MultiClass",
                                  iterations=260, depth=6, learning_rate=0.04, l2_leaf_reg=4.0,
                                  random_seed=config.RANDOM_STATE, verbose=0, thread_count=6, class_weights=cw).fit(Xtr, ytr)
        p_cb = align_proba(cb_c.predict_proba(Xte), cb_c.classes_)
        c50 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=300, depth=6,
                                         learning_rate=0.04, l2_leaf_reg=4.0, random_seed=config.RANDOM_STATE,
                                         verbose=0, thread_count=6).fit(Xtr, y_log).predict(Xte))
        c90 = np.maximum(np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=300, depth=6,
                                                    learning_rate=0.04, l2_leaf_reg=4.0, random_seed=config.RANDOM_STATE,
                                                    verbose=0, thread_count=6).fit(Xtr, y_log).predict(Xte)), c50)

        proba_all[m_te] = 0.5 * p_lgb + 0.5 * p_cb
        p50_all[m_te] = 0.5 * l50 + 0.5 * c50
        p90_all[m_te] = np.maximum(0.5 * l90 + 0.5 * c90, p50_all[m_te])

    yc = te["congestion_level"].astype(int).to_numpy()
    yr = te["travel_time_min"].astype(float).to_numpy()
    pr = proba_all.argmax(axis=1)
    m_all = eval_metrics(yc, proba_all, pr, yr, p50_all, p90_all)

    # Sub-group metrics: N1+N3 (Western Trunk) vs N5 (Xueshan Tunnel)
    m_west = te["corridor_id"].isin(["N1_NB", "N1_SB", "N3_NB", "N3_SB"]).to_numpy()
    m_n5 = ~m_west
    m_all["west_f1"] = float(f1_score(yc[m_west], pr[m_west], labels=[0, 1], average="macro", zero_division=0))
    m_all["west_mae"] = float(np.mean(np.abs(yr[m_west] - p50_all[m_west])))
    m_all["west_mape"] = float(np.mean(np.abs(yr[m_west] - p50_all[m_west]) / np.maximum(yr[m_west], 1.0)) * 100.0)
    m_all["n5_f1"] = float(f1_score(yc[m_n5], pr[m_n5], labels=CLASS_LABELS, average="macro", zero_division=0))
    m_all["n5_mae"] = float(np.mean(np.abs(yr[m_n5] - p50_all[m_n5])))
    return m_all, proba_all, p50_all, p90_all


def main():
    t0 = time.perf_counter()
    splits_raw = {tag: o2.load_split(tag) for tag in ("2024", "2025", "2026")}
    all_dates = pd.concat([df["date"] for pair in splits_raw.values() for df in pair], ignore_index=True)
    date_lkp = _build_date_lookup(all_dates)

    splits = {tag: (enrich_v5_factors(tr, date_lkp), enrich_v5_factors(te, date_lkp))
              for tag, (tr, te) in splits_raw.items()}
    base_feats = get_schema_safe_features(list(splits.values()))
    tr25, te25 = splits["2025"]
    tr26, te26 = splits["2026"]

    print(f"Base V4 schema-safe features: {len(base_feats)}", flush=True)
    print("\n=== Stage 1: Factor-by-Factor Ablation on 2025 Validation (All 6 Corridors: N1/N3/N5) ===", flush=True)

    ab_rows = []
    m_base, _, _, _ = eval_per_corr_cb_lgb(tr25, te25, base_feats)
    ab_rows.append({"exp": "V4_Base", "added_group": "None", "n_feats": len(base_feats), **m_base})
    print(f"  {'V4_Base':<18}: F1={m_base['macro_f1']:.4f} SevRec={m_base['severe_recall']:.4f} "
          f"MAE={m_base['p50_mae']:.2f} MAPE={m_base['p50_mape_pct']:.2f}% | "
          f"West(N1/N3) F1={m_base['west_f1']:.4f} MAE={m_base['west_mae']:.2f} | "
          f"N5 F1={m_base['n5_f1']:.4f} MAE={m_base['n5_mae']:.2f}", flush=True)

    winners_overall = []
    for gname, gcols in FACTOR_GROUPS.items():
        m, _, _, _ = eval_per_corr_cb_lgb(tr25, te25, base_feats + gcols)
        df1 = m["macro_f1"] - m_base["macro_f1"]
        dmae = m["p50_mae"] - m_base["p50_mae"]
        dmape = m["p50_mape_pct"] - m_base["p50_mape_pct"]
        dwf1 = m["west_f1"] - m_base["west_f1"]
        ab_rows.append({"exp": f"+{gname}", "added_group": gname, "n_feats": len(base_feats) + len(gcols), **m})
        tag_win = "KEEP" if (df1 > 0.0005 or dmae < -0.05 or dmape < -0.03 or dwf1 > 0.005) else "DROP"
        if tag_win == "KEEP":
            winners_overall.append(gname)
        print(f"  +{gname:<17}: F1={m['macro_f1']:.4f}({df1:+.4f}) SevRec={m['severe_recall']:.4f} "
              f"MAE={m['p50_mae']:.2f}({dmae:+.2f}) MAPE={m['p50_mape_pct']:.2f}%({dmape:+.2f}) | "
              f"West F1={m['west_f1']:.4f}({dwf1:+.4f}) MAE={m['west_mae']:.2f} | "
              f"N5 F1={m['n5_f1']:.4f} MAE={m['n5_mae']:.2f} -> [{tag_win}]", flush=True)

    # Test combined winners + all 6 groups
    win_cols = [c for g in winners_overall for c in FACTOR_GROUPS[g]]
    all_new_cols = [c for cols in FACTOR_GROUPS.values() for c in cols]

    if win_cols:
        m_win, p25_w, q50_25_w, q90_25_w = eval_per_corr_cb_lgb(tr25, te25, base_feats + win_cols)
        ab_rows.append({"exp": "V5_Winners", "added_group": "+".join(winners_overall),
                        "n_feats": len(base_feats) + len(win_cols), **m_win})
        print(f"  {'V5_Winners':<18}: F1={m_win['macro_f1']:.4f} SevRec={m_win['severe_recall']:.4f} "
              f"MAE={m_win['p50_mae']:.2f} MAPE={m_win['p50_mape_pct']:.2f}% | "
              f"West F1={m_win['west_f1']:.4f} MAE={m_win['west_mae']:.2f} | "
              f"N5 F1={m_win['n5_f1']:.4f} MAE={m_win['n5_mae']:.2f} [{','.join(winners_overall)}]", flush=True)
    else:
        m_win, p25_w, q50_25_w, q90_25_w = eval_per_corr_cb_lgb(tr25, te25, base_feats)

    m_all6, _, _, _ = eval_per_corr_cb_lgb(tr25, te25, base_feats + all_new_cols)
    ab_rows.append({"exp": "V5_All6Groups", "added_group": "ALL6",
                    "n_feats": len(base_feats) + len(all_new_cols), **m_all6})
    print(f"  {'V5_All6Groups':<18}: F1={m_all6['macro_f1']:.4f} SevRec={m_all6['severe_recall']:.4f} "
          f"MAE={m_all6['p50_mae']:.2f} MAPE={m_all6['p50_mape_pct']:.2f}% | "
          f"West F1={m_all6['west_f1']:.4f} MAE={m_all6['west_mae']:.2f} | "
          f"N5 F1={m_all6['n5_f1']:.4f} MAE={m_all6['n5_mae']:.2f}", flush=True)

    pd.DataFrame(ab_rows).to_csv(OUT / "v5_special_factors_ablation_2025.csv", index=False, encoding="utf-8-sig")

    # Pick best between V4_Base, V5_Winners, V5_All6Groups strictly by 2025 validation
    cands = [
        ("V4_Base", base_feats, m_base),
        ("V5_Winners", base_feats + win_cols, m_win),
        ("V5_All6Groups", base_feats + all_new_cols, m_all6),
    ]
    # Combined score on 2025 val: macro_f1 - 0.01 * p50_mape_pct
    best_name, best_feats, _ = max(cands, key=lambda x: x[2]["macro_f1"] - 0.01 * x[2]["p50_mape_pct"])
    print(f"\n=== Stage 2: 2026 Holdout Comparison (V4_Base vs {best_name}) ===", flush=True)

    # Fit CQR & Temp on 2025 for both V4_Base and best V5
    _, p25_b, q50_25_b, q90_25_b = eval_per_corr_cb_lgb(tr25, te25, base_feats)
    _, p25_v5, q50_25_v5, q90_25_v5 = eval_per_corr_cb_lgb(tr25, te25, best_feats)
    y25_c = te25["congestion_level"].astype(int).to_numpy()
    T_v4 = fit_temperature(p25_b, y25_c)
    T_v5 = fit_temperature(p25_v5, y25_c)
    cqr_v4 = fit_conformal_p90(te25, q90_25_b, alpha=0.90)
    cqr_v5 = fit_conformal_p90(te25, q90_25_v5, alpha=0.90)

    m26_v4, p26_v4, q50_26_v4, q90_26_v4 = eval_per_corr_cb_lgb(tr26, te26, base_feats)
    m26_v5, p26_v5, q50_26_v5, q90_26_v5 = eval_per_corr_cb_lgb(tr26, te26, best_feats)

    p26_v4_cal = apply_temperature(p26_v4, T_v4)
    p26_v5_cal = apply_temperature(p26_v5, T_v5)
    q90_26_v4_cal = apply_conformal_p90(te26, q50_26_v4, q90_26_v4, cqr_v4)
    q90_26_v5_cal = apply_conformal_p90(te26, q50_26_v5, q90_26_v5, cqr_v5)

    y26_c = te26["congestion_level"].astype(int).to_numpy()
    y26_r = te26["travel_time_min"].astype(float).to_numpy()

    comp26 = []
    for label, p, q50, q90 in (
        ("V4_Base (59 feats)", p26_v4_cal, q50_26_v4, q90_26_v4_cal),
        (f"{best_name} ({len(best_feats)} feats)", p26_v5_cal, q50_26_v5, q90_26_v5_cal),
    ):
        pr = p.argmax(axis=1)
        m_ov = eval_metrics(y26_c, p, pr, y26_r, q50, q90)
        comp26.append({"model": label, "corridor": "OVERALL", **m_ov})
        print(f"  2026 {label:<28} OVERALL: F1={m_ov['macro_f1']:.4f} SevRec={m_ov['severe_recall']:.4f} "
              f"SevPrec={m_ov['severe_precision']:.4f} LL={m_ov['log_loss']:.4f} ECE={m_ov['ece']:.4f} "
              f"MAE={m_ov['p50_mae']:.2f} MAPE={m_ov['p50_mape_pct']:.2f}% P90Cov={m_ov['p90_coverage']:.3f}", flush=True)
        for cor in sorted(te26["corridor_id"].unique()):
            mc = te26["corridor_id"].to_numpy() == cor
            m_c = eval_metrics(y26_c[mc], p[mc], pr[mc], y26_r[mc], q50[mc], q90[mc])
            comp26.append({"model": label, "corridor": cor, **m_c})

    df_c26 = pd.DataFrame(comp26)
    df_c26.to_csv(OUT / "v5_vs_v4_2026_per_corridor.csv", index=False, encoding="utf-8-sig")
    print("\n--- Per-Corridor 2026 (V4 vs V5) ---")
    print(df_c26[["model", "corridor", "macro_f1", "severe_recall", "p50_mae", "p50_mape_pct", "p90_coverage"]].to_string(index=False))
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
