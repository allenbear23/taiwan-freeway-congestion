# -*- coding: utf-8 -*-
"""Ultra-clean Single-Task Corridor Travel-Time Pipeline (Simple V1).

Architecture:
  - Single task: Travel Time P50 & P90 ONLY (NO congestion classifier).
  - Single algorithm: LightGBM on log1p(travel_time_min) using 22 zero-collinearity
    features from `simple_pipeline/features.py` (CLEAN_FEATURES).
  - Strictly anti-leakage Past-30-Day Free-Flow Drift Alignment (`d-30 .. d-1`,
    02:00-05:00 median via `shift(1)`).
  - Conformal P90 calibration fit ONLY on 2025 validation (train 2021-2024 -> val 2025).
  - 20-line Ridge H-1h Nowcast residual module fit ONLY on 2025 validation using
    strictly `lag >= 4` slots (`t-4` and earlier on the same day).
  - Strictly out-of-sample evaluation on 2026 holdout (train 2021-2025 -> test 47
    benchmark dates in `data/processed/v2_test_2026.parquet`).
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from simple_pipeline.features import (
    CLEAN_FEATURES,
    EVENT_CODE_MAP,
    FEATURE_GROUPS,
    FEATURE_ZH,
    ROOT,
    add_lodo_travel_profiles,
    add_slot_trig,
    aggregate_corridor_year,
    build_clean_calendar_table,
)

OUT_DIR = ROOT / "outputs" / "simple_v1" / "corridor"
MODEL_DIR = OUT_DIR / "models"
V11_PATH = ROOT / "outputs" / "final_report" / "v9_5year" / "predictions_2026_v9_v7_aligned.csv"

CORRIDORS = ["N1_NB", "N1_SB", "N3_NB", "N3_SB", "N5_NB", "N5_SB"]
INV_EVENT_MAP = {v: k for k, v in EVENT_CODE_MAP.items()}
HOLIDAYS_2026 = ["春節", "228", "清明", "端午", "中秋"]

LGB_BASE_PARAMS = dict(
    n_estimators=700,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.85,
    reg_alpha=0.5,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


# ---------------------------------------------------------------------------
# 1. Data loading & Past-30-day free-flow drift table (strictly shift(1))
# ---------------------------------------------------------------------------
def load_corridor_panel(years: list[int], cal: pd.DataFrame) -> pd.DataFrame:
    parts = [aggregate_corridor_year(yr) for yr in years]
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.merge(cal, on="date", how="left")
    df = add_slot_trig(df)
    return df


def compute_past30_freeflow(panel: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal past-30-day (d-30 .. d-1) 02:00-05:00 free-flow median."""
    ff_raw = (
        panel[panel["time_slot_15m"].between(8, 19)]
        .groupby(["corridor_id", "date"], as_index=False)["travel_time_min"]
        .median()
        .rename(columns={"travel_time_min": "ff_daily"})
    )
    out = []
    full_dates = pd.date_range(panel["date"].min(), panel["date"].max(), freq="D")
    for cid, g in ff_raw.groupby("corridor_id"):
        s = g.set_index("date")["ff_daily"].reindex(full_dates)
        # Strictly shift(1): date d only sees d-30 .. d-1
        ff_p30 = s.shift(1).rolling(window=30, min_periods=5).median()
        ff_p30 = ff_p30.bfill()
        out.append(pd.DataFrame({"corridor_id": cid, "date": full_dates, "ff_past30": ff_p30.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def make_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Mild recency + holiday emphasis weights (validated on 2025 full-year val)."""
    yr = df["date"].dt.year.to_numpy()
    max_yr = int(yr.max())
    w = np.power(1.25, yr - max_yr).astype(float)
    w *= np.where(df["is_holiday_period"].to_numpy() == 1, 2.5, 1.0)
    w *= np.where(df["is_long_hol_last_day"].to_numpy() == 1, 1.8, 1.0)
    return w


# ---------------------------------------------------------------------------
# 2. Single-Algorithm LightGBM training & D-1 prediction (Log Congestion Ratio)
# ---------------------------------------------------------------------------
def train_and_predict_d1(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    ff_table: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    tr_feat = train_df.merge(ff_table, on=["corridor_id", "date"], how="left")
    ev_feat = eval_df.merge(ff_table, on=["corridor_id", "date"], how="left")
    cat_cols = [c for c in ("event_code", "weekday") if c in CLEAN_FEATURES]

    preds_list = []
    artifacts: dict[str, dict] = {}

    for cid in CORRIDORS:
        tr_c = tr_feat[tr_feat["corridor_id"] == cid]
        ev_c = ev_feat[ev_feat["corridor_id"] == cid].copy()

        X_tr = tr_c[CLEAN_FEATURES].copy()
        X_ev = ev_c[CLEAN_FEATURES].copy()
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(int)
            X_ev[c] = X_ev[c].astype(int)

        ff_tr = np.maximum(tr_c["ff_past30"].to_numpy(dtype=np.float64), 1.0)
        y_tr_ratio = np.log(np.clip(tr_c["travel_time_min"].to_numpy(dtype=np.float64) / ff_tr, 0.5, 6.0))
        w_tr = make_sample_weights(tr_c)

        m_p50 = lgb.LGBMRegressor(objective="regression_l1", **LGB_BASE_PARAMS)
        m_p50.fit(X_tr, y_tr_ratio, sample_weight=w_tr, categorical_feature=cat_cols)

        m_p90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **LGB_BASE_PARAMS)
        m_p90.fit(X_tr, y_tr_ratio, sample_weight=w_tr, categorical_feature=cat_cols)

        ff_ev = np.maximum(ev_c["ff_past30"].to_numpy(dtype=np.float64), 1.0)
        p50_mult = np.exp(np.clip(m_p50.predict(X_ev), -0.35, 1.85))
        p90_mult = np.exp(np.clip(m_p90.predict(X_ev), -0.35, 2.05))

        ev_c["p50_d1"] = np.maximum(ff_ev * p50_mult, 1.0)
        ev_c["p90_d1_uncal"] = np.maximum(ff_ev * p90_mult, ev_c["p50_d1"].to_numpy())
        preds_list.append(ev_c)

        artifacts[cid] = {
            "p50": m_p50,
            "p90": m_p90,
            "target_mode": "log_ratio",
        }

    out = pd.concat(preds_list, ignore_index=True)
    return out, artifacts


# ---------------------------------------------------------------------------
# 3. 20-line Ridge H-1h Nowcast Residual Module (strictly lag >= 4 slots)
# ---------------------------------------------------------------------------
NOWCAST_COLS = ["r_lag4", "r_lag5", "r_lag6", "r_lag8", "r_trend", "r_roll4"]


def build_h1_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal same-day lag >= 4 residual features (t-4 and earlier ONLY)."""
    d = df.sort_values(["corridor_id", "date", "time_slot_15m"]).copy()
    d["_res"] = d["travel_time_min"] - d["p50_d1"]
    g = d.groupby(["corridor_id", "date"], sort=False)["_res"]
    d["r_lag4"] = g.shift(4).fillna(0.0)
    d["r_lag5"] = g.shift(5).fillna(0.0)
    d["r_lag6"] = g.shift(6).fillna(0.0)
    d["r_lag8"] = g.shift(8).fillna(0.0)
    d["r_trend"] = d["r_lag4"] - d["r_lag6"]
    d["r_roll4"] = (d["r_lag4"] + d["r_lag5"] + d["r_lag6"] + g.shift(7).fillna(0.0)) / 4.0
    return d.drop(columns=["_res"])


def fit_ridge_nowcast(val_df: pd.DataFrame) -> dict[str, Ridge]:
    models: dict[str, Ridge] = {}
    for cid, g in val_df.groupby("corridor_id"):
        # Fit on slots >= 4 where lag >= 4 is actually observed
        sub = g[g["time_slot_15m"] >= 4]
        y_res = (sub["travel_time_min"] - sub["p50_d1"]).to_numpy(dtype=float)
        m = Ridge(alpha=100.0, fit_intercept=False)
        m.fit(sub[NOWCAST_COLS].to_numpy(dtype=float), y_res)
        models[cid] = m
    return models


def apply_ridge_nowcast(df: pd.DataFrame, ridge_models: dict[str, Ridge]) -> pd.DataFrame:
    d = df.copy()
    p50_h1 = np.empty(len(d), dtype=float)
    p90_h1_uncal = np.empty(len(d), dtype=float)
    for cid, idx in d.groupby("corridor_id").groups.items():
        X = d.loc[idx, NOWCAST_COLS].to_numpy(dtype=float)
        corr = ridge_models[cid].predict(X)
        # Slots < 4 have no same-day lag >= 4 -> zero adjustment (pure D-1)
        corr = np.where(d.loc[idx, "time_slot_15m"].to_numpy() >= 4, corr, 0.0)
        p50_val = np.maximum(d.loc[idx, "p50_d1"].to_numpy() + corr, 1.0)
        p90_val = np.maximum(d.loc[idx, "p90_d1_uncal"].to_numpy() + corr, p50_val)
        p50_h1[idx] = p50_val
        p90_h1_uncal[idx] = p90_val
    d["p50_h1"] = p50_h1
    d["p90_h1_uncal"] = p90_h1_uncal
    return d


# ---------------------------------------------------------------------------
# 4. Conformal P90 Calibration (fit ONLY on 2025 validation)
# ---------------------------------------------------------------------------
def fit_conformal_offsets(val_df: pd.DataFrame, col_p90_uncal: str, alpha: float = 0.90) -> dict[tuple[str, int], float]:
    offsets: dict[tuple[str, int], float] = {}
    for (cid, hol), g in val_df.groupby(["corridor_id", "is_holiday_period"]):
        scores = (g["travel_time_min"] - g[col_p90_uncal]).to_numpy(dtype=float)
        n = len(scores)
        q_level = min(np.ceil(alpha * (n + 1)) / n, 1.0)
        offsets[(cid, int(hol))] = float(np.quantile(scores, q_level))
    return offsets


def apply_conformal_offsets(
    df: pd.DataFrame,
    col_p50: str,
    col_p90_uncal: str,
    offsets: dict[tuple[str, int], float],
) -> np.ndarray:
    adj = np.array(
        [offsets[(c, int(h))] for c, h in zip(df["corridor_id"], df["is_holiday_period"])],
        dtype=float,
    )
    return np.maximum(df[col_p90_uncal].to_numpy(dtype=float) + adj, df[col_p50].to_numpy(dtype=float))


# ---------------------------------------------------------------------------
# 5. Anti-leakage perturbation checks
# ---------------------------------------------------------------------------
def verify_no_leakage(
    panel_all: pd.DataFrame,
    test_2026_df: pd.DataFrame,
    ridge_models: dict[str, Ridge],
) -> None:
    # Check 1: Perturbing future slots (s > t-4) on 2026-02-22 N5_NB must NOT change p50_h1 at t=40
    target_date = pd.Timestamp("2026-02-22")
    target_cid = "N5_NB"
    target_slot = 40

    sub = test_2026_df[(test_2026_df["corridor_id"] == target_cid) & (test_2026_df["date"] == target_date)].copy()
    orig = apply_ridge_nowcast(build_h1_lag_features(sub).reset_index(drop=True), ridge_models)
    orig_val = float(orig.loc[orig["time_slot_15m"] == target_slot, "p50_h1"].iloc[0])

    sub_pert = sub.copy()
    sub_pert.loc[sub_pert["time_slot_15m"] > (target_slot - 4), "travel_time_min"] += 500.0
    pert = apply_ridge_nowcast(build_h1_lag_features(sub_pert).reset_index(drop=True), ridge_models)
    pert_val = float(pert.loc[pert["time_slot_15m"] == target_slot, "p50_h1"].iloc[0])

    diff_h1 = abs(pert_val - orig_val)
    assert diff_h1 < 1e-12, f"H-1h leakage detected! diff={diff_h1}"

    # Check 2: Perturbing target_date itself must NOT change ff_past30 on target_date
    ff_orig = compute_past30_freeflow(panel_all[panel_all["corridor_id"] == target_cid])
    v_orig = float(ff_orig.loc[ff_orig["date"] == target_date, "ff_past30"].iloc[0])

    p_pert = panel_all[panel_all["corridor_id"] == target_cid].copy()
    p_pert.loc[p_pert["date"] >= target_date, "travel_time_min"] += 500.0
    ff_pert = compute_past30_freeflow(p_pert)
    v_pert = float(ff_pert.loc[ff_pert["date"] == target_date, "ff_past30"].iloc[0])

    diff_ff = abs(v_pert - v_orig)
    assert diff_ff < 1e-12, f"Past-30d free-flow drift leakage detected! diff={diff_ff}"
    print(f"[Anti-Leakage PASS] H-1h future perturbation diff={diff_h1:.1e}, Past-30d drift diff={diff_ff:.1e}")


# ---------------------------------------------------------------------------
# 6. Metrics & Feature Importance Tables
# ---------------------------------------------------------------------------
def slice_metrics(df: pd.DataFrame, y_col: str, p50_col: str, p90_col: str) -> tuple[float, float, float]:
    y = df[y_col].to_numpy(dtype=float)
    p50 = df[p50_col].to_numpy(dtype=float)
    p90 = df[p90_col].to_numpy(dtype=float)
    mae = float(np.mean(np.abs(y - p50)))
    mape = float(np.mean(np.abs(y - p50) / np.maximum(y, 1e-6)) * 100.0)
    cov = float(np.mean(y <= p90) * 100.0)
    return mae, mape, cov


def build_metrics_table(pred_2026: pd.DataFrame) -> pd.DataFrame:
    # Load V11 reference predictions for direct slice-by-slice comparison
    v11 = pd.read_csv(V11_PATH, usecols=["date", "corridor_id", "time_slot_15m", "p50_cor", "p90_cor"])
    v11["date"] = pd.to_datetime(v11["date"]).dt.normalize()
    merged = pred_2026.merge(v11, on=["date", "corridor_id", "time_slot_15m"], how="left")

    slices: list[tuple[str, str, pd.DataFrame]] = [
        ("summary", "OVERALL", merged),
        ("summary", "HOLIDAY", merged[merged["is_holiday_period"] == 1]),
        ("summary", "NON-HOLIDAY", merged[merged["is_holiday_period"] == 0]),
    ]
    for cid in CORRIDORS:
        slices.append(("corridor", cid, merged[merged["corridor_id"] == cid]))
    for h_name in HOLIDAYS_2026:
        h_code = EVENT_CODE_MAP[h_name]
        slices.append(("holiday", h_name, merged[(merged["is_holiday_period"] == 1) & (merged["event_code"] == h_code)]))
    slices.append((
        "case",
        "2026-02-22 初六 N5_NB",
        merged[(merged["date"] == pd.Timestamp("2026-02-22")) & (merged["corridor_id"] == "N5_NB")],
    ))

    rows = []
    for stype, sname, sub in slices:
        d1_mae, d1_mape, d1_cov = slice_metrics(sub, "y_true_tt", "p50_d1", "p90_d1")
        h1_mae, h1_mape, h1_cov = slice_metrics(sub, "y_true_tt", "p50_h1", "p90_h1")
        v11_mae, v11_mape, v11_cov = slice_metrics(sub, "y_true_tt", "p50_cor", "p90_cor")
        rows.append({
            "slice_type": stype,
            "slice": sname,
            "n_rows": len(sub),
            "simple_d1_mae": round(d1_mae, 3),
            "simple_d1_mape_pct": round(d1_mape, 2),
            "simple_d1_p90_cov_pct": round(d1_cov, 2),
            "simple_h1_mae": round(h1_mae, 3),
            "simple_h1_mape_pct": round(h1_mape, 2),
            "simple_h1_p90_cov_pct": round(h1_cov, 2),
            "v11_d1_mae": round(v11_mae, 3),
            "v11_d1_mape_pct": round(v11_mape, 2),
            "v11_d1_p90_cov_pct": round(v11_cov, 2),
            "delta_d1_vs_v11_mae": round(d1_mae - v11_mae, 3),
            "delta_h1_vs_v11_mae": round(h1_mae - v11_mae, 3),
        })
    return pd.DataFrame(rows)


def build_feature_weights_table(artifacts_2026: dict[str, dict]) -> pd.DataFrame:
    feat_to_group = {f: grp for grp, flist in FEATURE_GROUPS.items() for f in flist}
    per_cor_pct = {}
    for cid in CORRIDORS:
        gains = artifacts_2026[cid]["p50"].booster_.feature_importance(importance_type="gain").astype(float)
        per_cor_pct[cid] = gains / max(gains.sum(), 1e-12) * 100.0

    mat = np.vstack([per_cor_pct[cid] for cid in CORRIDORS])
    mean_pct = mat.mean(axis=0)
    mean_pct = mean_pct / mean_pct.sum() * 100.0

    rows = []
    for i, f in enumerate(CLEAN_FEATURES):
        row = {
            "level": "feature",
            "name": f,
            "name_zh": FEATURE_ZH[f],
            "group": feat_to_group[f],
            "gain_pct": round(float(mean_pct[i]), 3),
        }
        for cid in CORRIDORS:
            row[f"gain_pct_{cid}"] = round(float(per_cor_pct[cid][i]), 3)
        rows.append(row)

    feat_df = pd.DataFrame(rows).sort_values("gain_pct", ascending=False).reset_index(drop=True)

    grp_rows = []
    for grp, flist in FEATURE_GROUPS.items():
        sub = feat_df[feat_df["name"].isin(flist)]
        grow = {
            "level": "group",
            "name": grp,
            "name_zh": grp,
            "group": grp,
            "gain_pct": round(float(sub["gain_pct"].sum()), 3),
        }
        for cid in CORRIDORS:
            grow[f"gain_pct_{cid}"] = round(float(sub[f"gain_pct_{cid}"].sum()), 3)
        grp_rows.append(grow)
    grp_df = pd.DataFrame(grp_rows).sort_values("gain_pct", ascending=False).reset_index(drop=True)

    return pd.concat([grp_df, feat_df], ignore_index=True)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading 2021-2026 corridor panel & 22 clean features...")
    cal = build_clean_calendar_table("2021-01-01", "2026-12-31")
    panel = load_corridor_panel([2021, 2022, 2023, 2024, 2025, 2026], cal)
    ff_table = compute_past30_freeflow(panel)

    val_dates_2025 = set(pd.to_datetime(
        pd.read_parquet(ROOT / "data/processed/v2_test_2025.parquet", columns=["date"])["date"]
    ).dt.normalize().unique())
    test_dates_2026 = set(pd.to_datetime(
        pd.read_parquet(ROOT / "data/processed/v2_test_2026.parquet", columns=["date"])["date"]
    ).dt.normalize().unique())

    # --- Stage A: Validation on 2025 (train 2021-2024 -> val 53 dates in 2025) ---
    print("2. Stage A: Training 2021-2024 -> validating on 2025 (53 dates)...")
    tr_21_24 = panel[panel["date"].dt.year <= 2024].copy()
    va_2025 = panel[(panel["date"].dt.year == 2025) & (panel["date"].isin(val_dates_2025))].copy()
    val_pred, _ = train_and_predict_d1(tr_21_24, va_2025, ff_table)

    # Fit Conformal P90 (D-1) & Ridge H-1h Nowcast ONLY on 2025 validation
    conformal_d1 = fit_conformal_offsets(val_pred, "p90_d1_uncal", alpha=0.90)
    val_pred["p90_d1"] = apply_conformal_offsets(val_pred, "p50_d1", "p90_d1_uncal", conformal_d1)

    val_pred = build_h1_lag_features(val_pred).reset_index(drop=True)
    ridge_models = fit_ridge_nowcast(val_pred)
    val_pred = apply_ridge_nowcast(val_pred, ridge_models)
    conformal_h1 = fit_conformal_offsets(val_pred, "p90_h1_uncal", alpha=0.90)
    val_pred["p90_h1"] = apply_conformal_offsets(val_pred, "p50_h1", "p90_h1_uncal", conformal_h1)

    v_d1 = slice_metrics(val_pred, "travel_time_min", "p50_d1", "p90_d1")
    v_h1 = slice_metrics(val_pred, "travel_time_min", "p50_h1", "p90_h1")
    print(f"   [2025 Val] Simple_D1: MAE={v_d1[0]:.3f}, MAPE={v_d1[1]:.2f}%, P90_Cov={v_d1[2]:.2f}%")
    print(f"   [2025 Val] Simple_H1: MAE={v_h1[0]:.3f}, MAPE={v_h1[1]:.2f}%, P90_Cov={v_h1[2]:.2f}%")

    # --- Stage B: Holdout Test on 2026 (train 2021-2025 -> test 47 dates in 2026) ---
    print("3. Stage B: Training 2021-2025 -> testing on 2026 holdout (47 dates)...")
    tr_21_25 = panel[panel["date"].dt.year <= 2025].copy()
    te_2026 = panel[(panel["date"].dt.year == 2026) & (panel["date"].isin(test_dates_2026))].copy()
    test_pred, artifacts_2026 = train_and_predict_d1(tr_21_25, te_2026, ff_table)

    # Apply 2025-fitted Conformal P90 & Ridge H-1h Nowcast strictly out-of-sample
    test_pred["p90_d1"] = apply_conformal_offsets(test_pred, "p50_d1", "p90_d1_uncal", conformal_d1)
    test_pred = build_h1_lag_features(test_pred).reset_index(drop=True)
    test_pred = apply_ridge_nowcast(test_pred, ridge_models)
    test_pred["p90_h1"] = apply_conformal_offsets(test_pred, "p50_h1", "p90_h1_uncal", conformal_h1)

    # Anti-leakage verification
    verify_no_leakage(panel, test_pred, ridge_models)

    # --- Save Outputs ---
    print("4. Saving outputs to outputs/simple_v1/corridor/...")
    out_pred = test_pred[[
        "date", "corridor_id", "time_slot_15m", "is_holiday_period", "event_code",
        "travel_time_min", "p50_d1", "p90_d1", "p50_h1", "p90_h1",
    ]].rename(columns={"travel_time_min": "y_true_tt"}).copy()
    out_pred["is_holiday_period"] = out_pred["is_holiday_period"].astype(int)
    out_pred["event_code"] = out_pred["event_code"].astype(int)
    out_pred["date_str"] = out_pred["date"].dt.strftime("%Y-%m-%d")

    pred_csv = out_pred[[
        "date_str", "corridor_id", "time_slot_15m", "is_holiday_period", "event_code",
        "y_true_tt", "p50_d1", "p90_d1", "p50_h1", "p90_h1",
    ]].rename(columns={"date_str": "date"})
    pred_csv.to_csv(OUT_DIR / "predictions_2026_corridor_simple.csv", index=False)

    metrics_df = build_metrics_table(out_pred.drop(columns=["date_str"]))
    metrics_df.to_csv(OUT_DIR / "metrics_corridor_simple_2026.csv", index=False)

    weights_df = build_feature_weights_table(artifacts_2026)
    weights_df.to_csv(OUT_DIR / "feature_weights_clean_22.csv", index=False)

    for cid in CORRIDORS:
        ff_latest = float(ff_table[ff_table["corridor_id"] == cid]["ff_past30"].dropna().iloc[-1])
        joblib.dump(
            {
                "corridor_id": cid,
                "features": CLEAN_FEATURES,
                "p50_model": artifacts_2026[cid]["p50"],
                "p90_model": artifacts_2026[cid]["p90"],
                "target_mode": artifacts_2026[cid].get("target_mode", "log_ratio"),
                "ff_latest": ff_latest,
                "ridge_h1": ridge_models[cid],
                "conformal_d1": {h: conformal_d1[(cid, h)] for h in (0, 1)},
                "conformal_h1": {h: conformal_h1[(cid, h)] for h in (0, 1)},
            },
            MODEL_DIR / f"lgb_{cid}_2021_2025.joblib",
        )

    elapsed = time.perf_counter() - t0
    print(f"\n=== 2026 Holdout Results (Runtime: {elapsed:.1f}s) ===")
    print(metrics_df.to_string(index=False))
    print("\n=== Top Feature Groups ===")
    print(weights_df[weights_df["level"] == "group"][["name", "gain_pct"]].to_string(index=False))
    print("\n=== Top 10 Individual Features ===")
    print(weights_df[weights_df["level"] == "feature"][["name", "name_zh", "gain_pct"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
