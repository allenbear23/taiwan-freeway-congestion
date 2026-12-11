# -*- coding: utf-8 -*-
"""V8 Long-Holiday End-of-Holiday Physics Fix (Pure D-1, All 6 Corridors).

Goal:
  Fix the long-holiday last-day over-prediction (e.g., 2026 CNY Day 6 初六 02-22 on N5_NB)
  on pure D-1 modeling while verifying generalization across all 6 corridors
  (N1_NB, N1_SB, N3_NB, N3_SB, N5_NB, N5_SB) and all 5 holidays.

Strict Anti-Leakage Protocol:
  1. All new features are 100% deterministic D-1 calendar/physics features.
  2. All feature ablations and candidate selection are performed STRICTLY on
     2025 Validation (train 2023-2024, val 2025).
  3. The single winning V8 configuration is then evaluated ONCE out-of-sample on
     2026 Holdout (train 2023-2025, test 2026), with Temperature & CQR calibrated
     strictly on 2025 Validation.

Outputs (saved ONLY to outputs/final_report/v8_long_hol/):
  - ablation_2025.csv
  - comparison_2026.csv
  - cny_day_by_day_2026.csv
  - predictions_2026.csv
  - summary_v8.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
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
    COR_DUMMIES,
    align_proba,
    apply_conformal_p90,
    apply_temperature,
    eval_metrics,
    fit_conformal_p90,
    fit_temperature,
    get_schema_safe_features,
)
from research_v5_factors import (  # noqa: E402
    FACTOR_GROUPS,
    _build_date_lookup,
    enrich_v5_factors,
)

OUT = ROOT / "outputs" / "final_report" / "v8_long_hol"
OUT.mkdir(parents=True, exist_ok=True)


LONG_HOL_PHYSICS_COLS = [
    "is_long_hol",
    "is_long_hol_last_day",
    "is_long_hol_penult",
    "is_med_hol",
    "is_short_hol",
    "days_to_end_x_total_days",
    "hol_progress_sq",
    "cny_late_decay",
    "is_long_hol_last_day_x_slot_sin",
    "is_long_hol_last_day_x_slot_cos",
]


def enrich_v8_long_holiday_physics(df: pd.DataFrame) -> pd.DataFrame:
    """Add 100% deterministic D-1 Long-Holiday End-of-Holiday Physics features."""
    d = df.copy()
    is_hol = pd.to_numeric(d["is_holiday_period"], errors="coerce").fillna(0).to_numpy(dtype=float)
    ev_total = pd.to_numeric(d["event_total_days"], errors="coerce").fillna(0).to_numpy(dtype=float)
    d_end = pd.to_numeric(d["days_to_event_end"], errors="coerce").to_numpy(dtype=float)
    h_prog = pd.to_numeric(d["holiday_progress"], errors="coerce").to_numpy(dtype=float)
    d_cny = pd.to_numeric(d["days_from_cny_eve"], errors="coerce").fillna(20).to_numpy(dtype=float)
    ev_cny = pd.to_numeric(d.get("ev_春節", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    slot_sin = pd.to_numeric(d["slot_sin"], errors="coerce").fillna(0).to_numpy(dtype=float)
    slot_cos = pd.to_numeric(d["slot_cos"], errors="coerce").fillna(0).to_numpy(dtype=float)

    d_end_zero = (is_hol == 1) & (d_end == 0)
    d_end_one = (is_hol == 1) & (d_end == 1)

    is_long_hol = ((is_hol == 1) & (ev_total >= 8)).astype(float)
    is_long_hol_last_day = (is_long_hol == 1) & d_end_zero
    is_long_hol_penult = (is_long_hol == 1) & d_end_one

    d["is_long_hol"] = is_long_hol
    d["is_long_hol_last_day"] = is_long_hol_last_day.astype(float)
    d["is_long_hol_penult"] = is_long_hol_penult.astype(float)
    d["is_med_hol"] = ((is_hol == 1) & (ev_total >= 4) & (ev_total <= 7)).astype(float)
    d["is_short_hol"] = ((is_hol == 1) & (ev_total >= 2) & (ev_total <= 3)).astype(float)

    d["days_to_end_x_total_days"] = np.where(is_hol == 1, d_end * ev_total, np.nan)
    d["hol_progress_sq"] = np.where(is_hol == 1, h_prog ** 2, np.nan)

    # Guard against non-CNY sentinel d_cny == 20
    cny_late = np.where((is_hol == 1) & (d_cny <= 12), np.maximum(0.0, d_cny - 4.0), 0.0)
    d["cny_late_decay"] = cny_late * d_end_zero.astype(float)

    d["is_long_hol_last_day_x_slot_sin"] = d["is_long_hol_last_day"] * slot_sin
    d["is_long_hol_last_day_x_slot_cos"] = d["is_long_hol_last_day"] * slot_cos

    # Anti-memorization features for late CNY (prevents memorizing 2023's single 初六)
    d["days_from_cny_eve_cap4"] = np.where((d_cny >= 5) & (d_cny <= 12), 4.0, d_cny)
    d["cny_days_to_end"] = np.where((is_hol == 1) & (ev_cny == 1), d_end, -1.0)
    return d


def fit_predict_per_corridor(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]):
    """Per-corridor LGB + CatBoost (balanced clf + log1p Q50/RMSE/Q90)."""
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    proba_all = np.zeros((n, 4), dtype=float)
    p50_all = np.zeros(n, dtype=float)
    p90_all = np.zeros(n, dtype=float)

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr.loc[m_tr], te.loc[m_te]

        fc = [
            f for f in feats
            if f not in COR_DUMMIES
            and f in tr_c.columns
            and float(pd.to_numeric(tr_c[f], errors="coerce").std(skipna=True) or 0) > 1e-8
        ]
        Xtr = tr_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
        Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
        ytr = tr_c["congestion_level"].astype(int).to_numpy()
        y_log = np.log1p(np.maximum(tr_c["travel_time_min"].astype(float).to_numpy(), 0.0))

        classes = np.unique(ytr)
        n_cls = len(classes)
        cw = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

        # 1. Classifier: LGB + CatBoost (balanced)
        lgb_cp = dict(
            objective="binary" if n_cls == 2 else "multiclass",
            n_estimators=280,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            class_weight="balanced",
        )
        if n_cls > 2:
            lgb_cp["num_class"] = n_cls
        p_lgb = align_proba(lgb.LGBMClassifier(**lgb_cp).fit(Xtr, ytr).predict_proba(Xte), classes)

        cb_c = CatBoostClassifier(
            loss_function="Logloss" if n_cls == 2 else "MultiClass",
            iterations=280,
            depth=6,
            learning_rate=0.04,
            l2_leaf_reg=3.5,
            random_seed=config.RANDOM_STATE,
            verbose=0,
            thread_count=6,
            class_weights=cw,
        ).fit(Xtr, ytr)
        p_cb = align_proba(cb_c.predict_proba(Xte), cb_c.classes_)
        proba_all[m_te] = 0.5 * p_lgb + 0.5 * p_cb

        # 2. Regressor: log1p Q50 + log1p RMSE + log1p Q90
        lgb_rp = dict(
            n_estimators=340,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=15,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        l50 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_rp).fit(Xtr, y_log).predict(Xte))
        lrm = np.expm1(lgb.LGBMRegressor(objective="regression", **lgb_rp).fit(Xtr, y_log).predict(Xte))
        l90 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.9, **lgb_rp).fit(Xtr, y_log).predict(Xte))

        cb_rp = dict(
            iterations=320,
            depth=6,
            learning_rate=0.04,
            l2_leaf_reg=4.0,
            random_seed=config.RANDOM_STATE,
            verbose=0,
            thread_count=6,
        )
        c50 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.5", **cb_rp).fit(Xtr, y_log).predict(Xte))
        crm = np.expm1(CatBoostRegressor(loss_function="RMSE", **cb_rp).fit(Xtr, y_log).predict(Xte))
        c90 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.9", **cb_rp).fit(Xtr, y_log).predict(Xte))

        p50 = 0.30 * l50 + 0.30 * c50 + 0.20 * lrm + 0.20 * crm
        p90 = np.maximum(0.5 * l90 + 0.5 * c90, p50)
        p50_all[m_te] = p50
        p90_all[m_te] = p90

    return proba_all, p50_all, p90_all


def eval_slice(df: pd.DataFrame, mask: np.ndarray, proba: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> dict:
    yc = df["congestion_level"].astype(int).to_numpy()[mask]
    yr = df["travel_time_min"].astype(float).to_numpy()[mask]
    p = proba[mask]
    q50 = p50[mask]
    q90 = p90[mask]
    m = eval_metrics(yc, p, p.argmax(axis=1), yr, q50, q90)
    m["actual_mean_tt"] = float(np.mean(yr))
    m["pred_mean_tt"] = float(np.mean(q50))
    m["actual_peak_tt"] = float(np.max(yr))
    m["pred_peak_tt"] = float(np.max(q50))
    m["bias_tt"] = float(np.mean(q50 - yr))
    return m


def main():
    t0 = time.perf_counter()
    splits_raw = {tag: o2.load_split(tag) for tag in ("2024", "2025", "2026")}
    all_dates = pd.concat([df["date"] for pair in splits_raw.values() for df in pair], ignore_index=True)
    date_lkp = _build_date_lookup(all_dates)

    splits = {}
    for tag, (tr, te) in splits_raw.items():
        tr_e = enrich_v8_long_holiday_physics(enrich_v5_factors(tr, date_lkp))
        te_e = enrich_v8_long_holiday_physics(enrich_v5_factors(te, date_lkp))
        splits[tag] = (tr_e, te_e)

    base_feats = get_schema_safe_features(list(splits.values()))
    v5_feats = base_feats + FACTOR_GROUPS["G1_LUNAR"] + FACTOR_GROUPS["G2_SOLAR"] + FACTOR_GROUPS["G3_ANTICIP"]
    assert len(v5_feats) == 86, f"Expected 86 V5 features, got {len(v5_feats)}"

    v8a_feats = v5_feats + LONG_HOL_PHYSICS_COLS
    v8b_feats = [f for f in v8a_feats if f not in ("is_cny_d5", "days_from_cny_eve")] + [
        "days_from_cny_eve_cap4", "cny_days_to_end"
    ]
    v8c_feats = [f for f in v8a_feats if f != "is_cny_d5"] + ["cny_days_to_end"]
    v8d_feats = [
        f for f in v8a_feats
        if f not in ("is_cny_d5", "days_from_cny_eve", "lunar_day", "lunar_day_sin", "lunar_day_cos")
    ] + ["days_from_cny_eve_cap4", "cny_days_to_end"]

    candidates = [
        ("V5_Base", v5_feats),
        ("V8a_LongHolPhys", v8a_feats),
        ("V8b_CapCny4_DropD5", v8b_feats),
        ("V8c_DropD5_PairEnd", v8c_feats),
        ("V8d_CapCny4_NoLunarDay", v8d_feats),
    ]

    # =========================================================================
    # STAGE 1: 2025 Validation Ablation (STRICTLY NO 2026 PEEKING)
    # =========================================================================
    tr25, te25 = splits["2025"]
    hol25 = te25["is_holiday_period"].fillna(0).to_numpy() == 1
    cny25 = (te25["event_type"] == "春節").to_numpy() & hol25
    d5_25_n5 = (te25["date"] == pd.Timestamp("2025-02-02")).to_numpy() & (te25["corridor_id"] == "N5_NB").to_numpy()

    print("=== Stage 1: 2025 Validation Ablation (train 2023-2024, val 2025) ===", flush=True)
    ab_rows = []
    val25_preds = {}
    for name, feats in candidates:
        ts = time.perf_counter()
        p25, q50_25, q90_25 = fit_predict_per_corridor(tr25, te25, feats)
        val25_preds[name] = (p25, q50_25, q90_25)

        m_all = eval_slice(te25, np.ones(len(te25), dtype=bool), p25, q50_25, q90_25)
        m_hol = eval_slice(te25, hol25, p25, q50_25, q90_25)
        m_cny = eval_slice(te25, cny25, p25, q50_25, q90_25)
        m_d5 = eval_slice(te25, d5_25_n5, p25, q50_25, q90_25)

        for sl, md in (("OVERALL", m_all), ("HOLIDAY", m_hol), ("CNY", m_cny), ("2025-02-02_N5NB", m_d5)):
            ab_rows.append({"model": name, "n_feats": len(feats), "slice": sl, **md})

        print(
            f"  {name:<23} ({len(feats):2d}f, {time.perf_counter()-ts:4.1f}s) | "
            f"ALL: F1={m_all['macro_f1']:.4f} MAE={m_all['p50_mae']:.2f} MAPE={m_all['p50_mape_pct']:.2f}% | "
            f"HOL: F1={m_hol['macro_f1']:.4f} MAE={m_hol['p50_mae']:.2f} | "
            f"CNY: F1={m_cny['macro_f1']:.4f} MAE={m_cny['p50_mae']:.2f} | "
            f"25-02-02 N5NB: MAE={m_d5['p50_mae']:.2f} (pred={m_d5['pred_mean_tt']:.1f}/pk={m_d5['pred_peak_tt']:.1f} vs act={m_d5['actual_mean_tt']:.1f}/pk={m_d5['actual_peak_tt']:.1f})",
            flush=True,
        )

    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(OUT / "ablation_2025.csv", index=False, encoding="utf-8-sig")

    # Select best V8 candidate strictly on 2025 Validation:
    # Composite score balancing OVERALL + HOLIDAY + CNY (higher is better):
    #   score = 0.5 * ALL_F1 + 0.5 * HOL_F1 - 0.015 * ALL_MAE - 0.015 * HOL_MAE - 0.01 * CNY_MAE
    v8_cands = [c for c in candidates if c[0] != "V5_Base"]
    scores_2025 = {}
    for name, _ in candidates:
        r_all = ab_df[(ab_df["model"] == name) & (ab_df["slice"] == "OVERALL")].iloc[0]
        r_hol = ab_df[(ab_df["model"] == name) & (ab_df["slice"] == "HOLIDAY")].iloc[0]
        r_cny = ab_df[(ab_df["model"] == name) & (ab_df["slice"] == "CNY")].iloc[0]
        sc = (
            0.5 * r_all["macro_f1"]
            + 0.5 * r_hol["macro_f1"]
            - 0.015 * r_all["p50_mae"]
            - 0.015 * r_hol["p50_mae"]
            - 0.010 * r_cny["p50_mae"]
        )
        scores_2025[name] = float(sc)

    best_v8_name, best_v8_feats = max(v8_cands, key=lambda c: scores_2025[c[0]])
    print("\n  2025 Validation Composite Scores:", {k: round(v, 5) for k, v in scores_2025.items()}, flush=True)
    print(f"  -> Selected V8 Winner (strictly on 2025 val): {best_v8_name} ({len(best_v8_feats)} feats)", flush=True)

    # =========================================================================
    # STAGE 2: Fit Temperature & CQR on 2025 Val, Evaluate ONCE on 2026 Holdout
    # =========================================================================
    print(f"\n=== Stage 2: 2026 External Holdout (V5_Base vs {best_v8_name}) ===", flush=True)
    tr26, te26 = splits["2026"]
    y25_c = te25["congestion_level"].astype(int).to_numpy()

    results_26 = {}
    for label, cand_key, feats in (
        ("V5_Base", "V5_Base", v5_feats),
        ("V8_LongHolFix", best_v8_name, best_v8_feats),
    ):
        # Calibration fitted strictly on 2025 val
        p25, q50_25, q90_25 = val25_preds[cand_key]
        T_cal = fit_temperature(p25, y25_c)
        cqr_cal = fit_conformal_p90(te25, q90_25, alpha=0.90)

        # Train 2023-2025, predict 2026
        p26_raw, q50_26, q90_26_raw = fit_predict_per_corridor(tr26, te26, feats)
        p26 = apply_temperature(p26_raw, T_cal)
        q90_26 = apply_conformal_p90(te26, q50_26, q90_26_raw, cqr_cal)
        results_26[label] = {
            "cand_key": cand_key,
            "n_feats": len(feats),
            "T": float(T_cal),
            "proba": p26,
            "p50": q50_26,
            "p90": q90_26,
        }

    # Build comprehensive comparison_2026.csv
    hol26 = te26["is_holiday_period"].fillna(0).to_numpy() == 1
    corridors = sorted(te26["corridor_id"].unique())
    holidays = ["春節", "228", "清明", "端午", "中秋"]

    comp_rows = []
    for label in ("V5_Base", "V8_LongHolFix"):
        res = results_26[label]
        p, q50, q90 = res["proba"], res["p50"], res["p90"]

        # Overall & Holiday
        for grp, sub, mask in (
            ("SUMMARY", "OVERALL", np.ones(len(te26), dtype=bool)),
            ("SUMMARY", "HOLIDAY", hol26),
            ("SUMMARY", "NON_HOLIDAY", ~hol26),
        ):
            comp_rows.append({"model": label, "group": grp, "slice": sub, **eval_slice(te26, mask, p, q50, q90)})

        # All 6 corridors (overall + holiday)
        for cor in corridors:
            mc = (te26["corridor_id"] == cor).to_numpy()
            comp_rows.append({"model": label, "group": "CORRIDOR", "slice": cor, **eval_slice(te26, mc, p, q50, q90)})
            comp_rows.append({"model": label, "group": "CORRIDOR_HOL", "slice": cor, **eval_slice(te26, mc & hol26, p, q50, q90)})

        # All 5 holidays
        for h in holidays:
            mh = (te26["event_type"] == h).to_numpy() & hol26
            if mh.sum() > 0:
                comp_rows.append({"model": label, "group": "HOLIDAY_TYPE", "slice": h, **eval_slice(te26, mh, p, q50, q90)})

        # Specific target: 2026-02-22 初六 N5_NB and all corridors
        m_d6_n5 = (te26["date"] == pd.Timestamp("2026-02-22")).to_numpy() & (te26["corridor_id"] == "N5_NB").to_numpy()
        m_d6_all = (te26["date"] == pd.Timestamp("2026-02-22")).to_numpy()
        comp_rows.append({"model": label, "group": "TARGET_DAY", "slice": "2026-02-22_N5_NB", **eval_slice(te26, m_d6_n5, p, q50, q90)})
        comp_rows.append({"model": label, "group": "TARGET_DAY", "slice": "2026-02-22_ALL", **eval_slice(te26, m_d6_all, p, q50, q90)})

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "comparison_2026.csv", index=False, encoding="utf-8-sig")

    # Build predictions_2026.csv
    pred_df = te26[
        ["date", "time_slot_15m", "corridor_id", "event_type", "is_holiday_period",
         "event_total_days", "event_day_index", "days_to_event_end", "days_from_cny_eve",
         "congestion_level", "travel_time_min"]
    ].copy()
    pred_df = pred_df.rename(columns={"congestion_level": "y_true_cls", "travel_time_min": "y_true_tt"})
    for tag, key in (("v5", "V5_Base"), ("v8", "V8_LongHolFix")):
        r = results_26[key]
        pred_df[f"pred_cls_{tag}"] = r["proba"].argmax(axis=1)
        pred_df[f"p_sev_{tag}"] = r["proba"][:, 2] + r["proba"][:, 3]
        pred_df[f"p50_{tag}"] = r["p50"]
        pred_df[f"p90_{tag}"] = r["p90"]
    pred_df.to_csv(OUT / "predictions_2026.csv", index=False, encoding="utf-8-sig")

    # Build cny_day_by_day_2026.csv (N5_NB and ALL corridors)
    cny_df = pred_df[(pred_df["event_type"] == "春節") & (pred_df["is_holiday_period"] == 1)].copy()
    cny_rows = []
    for scope, sub in [("N5_NB", cny_df[cny_df["corridor_id"] == "N5_NB"]), ("ALL_6_CORRIDORS", cny_df)]:
        for dt, g in sub.groupby("date", sort=True):
            d_cny = int(g["days_from_cny_eve"].iloc[0])
            d_end = int(g["days_to_event_end"].iloc[0])
            cny_rows.append({
                "scope": scope,
                "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                "days_from_cny_eve": d_cny,
                "days_to_event_end": d_end,
                "actual_mean_tt": float(g["y_true_tt"].mean()),
                "actual_peak_tt": float(g["y_true_tt"].max()),
                "v5_mean_tt": float(g["p50_v5"].mean()),
                "v5_peak_tt": float(g["p50_v5"].max()),
                "v5_mae": float(np.mean(np.abs(g["y_true_tt"] - g["p50_v5"]))),
                "v5_bias": float(np.mean(g["p50_v5"] - g["y_true_tt"])),
                "v8_mean_tt": float(g["p50_v8"].mean()),
                "v8_peak_tt": float(g["p50_v8"].max()),
                "v8_mae": float(np.mean(np.abs(g["y_true_tt"] - g["p50_v8"]))),
                "v8_bias": float(np.mean(g["p50_v8"] - g["y_true_tt"])),
                "mae_delta_v8_minus_v5": float(
                    np.mean(np.abs(g["y_true_tt"] - g["p50_v8"])) - np.mean(np.abs(g["y_true_tt"] - g["p50_v5"]))
                ),
            })
    cny_day_df = pd.DataFrame(cny_rows)
    cny_day_df.to_csv(OUT / "cny_day_by_day_2026.csv", index=False, encoding="utf-8-sig")

    # Print formatted tables
    print("\n--- 2026 Holdout Summary (V5_Base vs V8_LongHolFix) ---", flush=True)
    cols_show = ["model", "group", "slice", "macro_f1", "severe_recall", "p50_mae", "p50_mape_pct", "p90_coverage", "actual_peak_tt", "pred_peak_tt"]
    print(comp_df[comp_df["group"].isin(["SUMMARY", "CORRIDOR", "HOLIDAY_TYPE", "TARGET_DAY"])][cols_show].to_string(index=False), flush=True)

    print("\n--- 2026 CNY Day-by-Day (N5_NB) ---", flush=True)
    print(cny_day_df[cny_day_df["scope"] == "N5_NB"].to_string(index=False), flush=True)

    summary = {
        "selected_v8_variant": best_v8_name,
        "v8_n_feats": len(best_v8_feats),
        "v5_n_feats": len(v5_feats),
        "scores_2025": scores_2025,
        "T_v5": results_26["V5_Base"]["T"],
        "T_v8": results_26["V8_LongHolFix"]["T"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT / "summary_v8.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s. Outputs saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
