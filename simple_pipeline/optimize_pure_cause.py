# -*- coding: utf-8 -*-
"""Systematic, strictly anti-leakage optimization of the Pure Cause (0-history)
Corridor model on 2025 Validation ONLY (train 2021-2024 -> val 2025).

Never touches 2026 during model/feature/hyperparameter selection!
Tests:
  1. Target formulation: log1p(tt) + additive FF30d vs log(tt / ff_past30) multiplicative
  2. Categorical handling: event_code & weekday as true LightGBM categoricals
  3. Regularization & weighting grid on 2025 val
  4. Feature pruning (can we simplify from 19 features to <=15 with equal/better MAE?)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simple_pipeline.features import (  # noqa: E402
    PURE_CAUSE_FEATURES,
    add_slot_trig,
    aggregate_corridor_year,
    build_clean_calendar_table,
)
from simple_pipeline.train_corridor import compute_past30_freeflow  # noqa: E402

CORRIDORS = ["N1_NB", "N1_SB", "N3_NB", "N3_SB", "N5_NB", "N5_SB"]
OUT_DIR = ROOT / "outputs" / "simple_v1" / "corridor"


def load_2021_2025():
    cal = build_clean_calendar_table("2021-01-01", "2026-12-31")
    panel = pd.concat([aggregate_corridor_year(yr) for yr in (2021, 2022, 2023, 2024, 2025)], ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = add_slot_trig(panel.merge(cal, on="date", how="left"))
    ff = compute_past30_freeflow(panel)
    panel = panel.merge(ff, on=["corridor_id", "date"], how="left")
    # Validate on ALL 365 days of 2025 (every holiday + every weekday/weekend, zero peeking at 2026!)
    tr = panel[panel["date"].dt.year <= 2024].copy()
    va = panel[panel["date"].dt.year == 2025].copy()
    return tr, va


def eval_config(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    features: list[str],
    target_mode: str = "log_ratio",
    use_cat: bool = True,
    lgb_params: dict | None = None,
    recency_base: float = 1.18,
    hol_w: float = 1.8,
    last_day_w: float = 1.5,
) -> dict:
    params = dict(
        objective="regression_l1",
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=47,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    if lgb_params:
        params.update(lgb_params)

    cat_cols = [c for c in ("event_code", "weekday") if c in features] if use_cat else []
    preds = []
    for cid in CORRIDORS:
        tc = tr[tr["corridor_id"] == cid]
        vc = va[va["corridor_id"] == cid].copy()

        Xtr = tc[features].copy()
        Xva = vc[features].copy()
        for c in cat_cols:
            Xtr[c] = Xtr[c].astype(int)
            Xva[c] = Xva[c].astype(int)

        yr = tc["date"].dt.year.to_numpy()
        w = np.power(recency_base, yr - int(yr.max())).astype(float)
        w *= np.where(tc["is_holiday_period"].to_numpy() == 1, hol_w, 1.0)
        w *= np.where(tc["is_long_hol_last_day"].to_numpy() == 1, last_day_w, 1.0)

        m = lgb.LGBMRegressor(**params)
        if target_mode == "log1p_add":
            y_tr = np.log1p(np.maximum(tc["travel_time_min"].to_numpy(float), 0.0))
            m.fit(Xtr, y_tr, sample_weight=w, categorical_feature=cat_cols if cat_cols else "auto")
            p_raw = np.expm1(m.predict(Xva))
            ff_mask = (tc["time_slot_15m"].between(8, 19)) & (tc["is_holiday_period"] == 0)
            ff_ref = float(np.median(np.expm1(m.predict(Xtr.loc[ff_mask]))))
            vc["pred"] = np.maximum(p_raw + (vc["ff_past30"].to_numpy(float) - ff_ref), 1.0)
        elif target_mode == "log_ratio":
            ff_tr = np.maximum(tc["ff_past30"].to_numpy(float), 1.0)
            y_tr = np.log(np.clip(tc["travel_time_min"].to_numpy(float) / ff_tr, 0.5, 6.0))
            m.fit(Xtr, y_tr, sample_weight=w, categorical_feature=cat_cols if cat_cols else "auto")
            pred_mult = np.exp(np.clip(m.predict(Xva), -0.3, 1.8))
            vc["pred"] = np.maximum(vc["ff_past30"].to_numpy(float) * pred_mult, 1.0)
        else:
            raise ValueError(target_mode)
        preds.append(vc[["date", "corridor_id", "is_holiday_period", "travel_time_min", "pred"]])

    res = pd.concat(preds, ignore_index=True)
    yt = res["travel_time_min"].to_numpy(float)
    yp = res["pred"].to_numpy(float)
    mh = res["is_holiday_period"].to_numpy() == 1
    m_n5 = res["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
    return {
        "overall_mae": round(float(np.mean(np.abs(yt - yp))), 4),
        "overall_mape": round(float(np.mean(np.abs(yt - yp) / np.maximum(yt, 1.0)) * 100), 3),
        "holiday_mae": round(float(np.mean(np.abs(yt[mh] - yp[mh]))), 4),
        "nonhol_mae": round(float(np.mean(np.abs(yt[~mh] - yp[~mh]))), 4),
        "n5_mae": round(float(np.mean(np.abs(yt[m_n5] - yp[m_n5]))), 4),
    }


def main():
    t0 = time.perf_counter()
    tr, va = load_2021_2025()
    print(f"Loaded 2021-2024 train={len(tr):,}, 2025 val={len(va):,} ({va['date'].nunique()} days)", flush=True)

    rows = []
    experiments = [
        ("0_Baseline_log1p_add_nocat", PURE_CAUSE_FEATURES, "log1p_add", False, dict(n_estimators=600, learning_rate=0.04, num_leaves=63, min_child_samples=40), 1.18, 1.8, 1.5),
        ("1_LogRatio_nocat", PURE_CAUSE_FEATURES, "log_ratio", False, dict(n_estimators=600, learning_rate=0.04, num_leaves=63, min_child_samples=40), 1.18, 1.8, 1.5),
        ("2_LogRatio_cat", PURE_CAUSE_FEATURES, "log_ratio", True, dict(n_estimators=600, learning_rate=0.04, num_leaves=63, min_child_samples=40), 1.18, 1.8, 1.5),
        ("3_LogRatio_cat_L31_lr03", PURE_CAUSE_FEATURES, "log_ratio", True, dict(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=50, reg_lambda=5.0), 1.18, 1.8, 1.5),
        ("4_LogRatio_cat_L47_lr03", PURE_CAUSE_FEATURES, "log_ratio", True, dict(n_estimators=700, learning_rate=0.03, num_leaves=47, min_child_samples=50, reg_lambda=5.0), 1.18, 1.8, 1.5),
        ("5_LogRatio_cat_L31_rec125_hol25", PURE_CAUSE_FEATURES, "log_ratio", True, dict(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=50, reg_lambda=5.0), 1.25, 2.5, 1.8),
        ("6_LogRatio_cat_L31_rec110_hol15", PURE_CAUSE_FEATURES, "log_ratio", True, dict(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=50, reg_lambda=5.0), 1.10, 1.5, 1.5),
        ("7_LogRatio_cat_L31_min80_reg10", PURE_CAUSE_FEATURES, "log_ratio", True, dict(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=80, reg_lambda=10.0), 1.18, 1.8, 1.5),
        ("8_LogRatio_cat_L63_min60_reg8", PURE_CAUSE_FEATURES, "log_ratio", True, dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=60, reg_lambda=8.0), 1.18, 1.8, 1.5),
    ]

    for name, feats, tmode, use_cat, p, rb, hw, lw in experiments:
        r = eval_config(tr, va, feats, tmode, use_cat, p, rb, hw, lw)
        r["exp"] = name
        r["n_feat"] = len(feats)
        rows.append(r)
        print(f"  {name:34s} | ALL={r['overall_mae']:.4f} ({r['overall_mape']:.2f}%) | HOL={r['holiday_mae']:.4f} | NON={r['nonhol_mae']:.4f} | N5={r['n5_mae']:.4f}", flush=True)

    # Pick best config from experiments 0..8 based strictly on 2025 Val overall_mae
    best_idx = int(np.argmin([r["overall_mae"] for r in rows]))
    best_exp = experiments[best_idx]
    print(f"\nBest base config on 2025 Val: {best_exp[0]} (ALL={rows[best_idx]['overall_mae']:.4f}, HOL={rows[best_idx]['holiday_mae']:.4f})", flush=True)

    # Feature simplification ablation (strictly on 2025 Val!)
    _, _, b_tmode, b_cat, b_p, b_rb, b_hw, b_lw = best_exp
    drop_candidates = [
        ("Drop_is_school_break", ["is_school_break"]),
        ("Drop_is_eve_of_dayoff", ["is_eve_of_dayoff"]),
        ("Drop_days_from_qingming", ["days_from_qingming"]),
        ("Drop_is_holiday_period", ["is_holiday_period"]),
        ("Drop_event_total_days", ["event_total_days"]),
        ("Drop_slot_trig_keep_raw", ["slot_sin", "slot_cos"]),
        ("Drop_doy_trig", ["doy_sin", "doy_cos"]),
        ("Compact_15_feats", ["is_school_break", "is_eve_of_dayoff", "days_from_qingming", "is_holiday_period"]),
        ("Compact_14_feats", ["is_school_break", "is_eve_of_dayoff", "days_from_qingming", "is_holiday_period", "event_total_days"]),
    ]
    print("\n--- Feature Simplification Ablation (2025 Val ONLY) ---", flush=True)
    for dname, drops in drop_candidates:
        fsub = [f for f in PURE_CAUSE_FEATURES if f not in drops]
        r = eval_config(tr, va, fsub, b_tmode, b_cat, b_p, b_rb, b_hw, b_lw)
        r["exp"] = dname
        r["n_feat"] = len(fsub)
        rows.append(r)
        print(f"  {dname:34s} ({len(fsub):2d}f) | ALL={r['overall_mae']:.4f} ({r['overall_mape']:.2f}%) | HOL={r['holiday_mae']:.4f} | NON={r['nonhol_mae']:.4f} | N5={r['n5_mae']:.4f}", flush=True)

    df_out = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_DIR / "pure_cause_2025_val_optimization.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved {OUT_DIR / 'pure_cause_2025_val_optimization.csv'} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
