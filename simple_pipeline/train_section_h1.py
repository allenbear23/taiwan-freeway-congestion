# -*- coding: utf-8 -*-
"""Stage 3: Apply the exact 20-line Ridge H-1h Nowcast (fitted strictly on 2025 Val,
zero fitting on 2026!) to ALL 314 sections across 2026 Holdout.

Strictly anti-leakage:
  - Uses ONLY same-day lags >= 4 slots (t-4, t-5, t-6, t-8 and earlier).
  - Runs explicit future-perturbation test (+500 min at t >= target_slot -> diff MUST be 0.0).
  - Evaluates ALL 314 sections AND all 6 representative local/full interchange trips.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SEC_DIR = ROOT / "outputs" / "simple_v1" / "section"
MODEL_DIR = ROOT / "outputs" / "simple_v1" / "corridor" / "models"
NOWCAST_COLS = ["r_lag4", "r_lag5", "r_lag6", "r_lag8", "r_trend", "r_roll4"]

TRIPS = [
    ("TRIP: 國1南 台北→新竹 (25K-95K)", "N1_SB", 25.0, 95.0),
    ("TRIP: 國1南 台中→高雄 (178K-370K)", "N1_SB", 178.0, 370.0),
    ("TRIP: 國3南 基隆→屏東全線 (0K-427K)", "N3_SB", 0.0, 427.0),
    ("TRIP: 國3北 新竹→台北 (100K-20K)", "N3_NB", 20.0, 100.0),
    ("TRIP: 國5北 頭城→南港全線 (0K-31K)", "N5_NB", 0.0, 31.0),
    ("TRIP: 國5南 南港→頭城全線 (0K-31K)", "N5_SB", 0.0, 31.0),
]


def add_section_h1_lags(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["section_id", "date", "time_slot_15m"]).copy()
    d["_res"] = d["travel_time_min"] - d["p50"]
    g = d.groupby(["section_id", "date"], sort=False)["_res"]
    d["r_lag4"] = g.shift(4).fillna(0.0)
    d["r_lag5"] = g.shift(5).fillna(0.0)
    d["r_lag6"] = g.shift(6).fillna(0.0)
    d["r_lag8"] = g.shift(8).fillna(0.0)
    d["r_trend"] = d["r_lag4"] - d["r_lag6"]
    d["r_roll4"] = (d["r_lag4"] + d["r_lag5"] + d["r_lag6"] + g.shift(7).fillna(0.0)) / 4.0
    return d.drop(columns=["_res"])


def apply_2025_ridge(df: pd.DataFrame, ridge_by_cor: dict) -> np.ndarray:
    out = df["p50"].to_numpy(dtype=float).copy()
    for cid, m in ridge_by_cor.items():
        mask = df["corridor_id"].to_numpy() == cid
        if not mask.any():
            continue
        adj = m.predict(df.loc[mask, NOWCAST_COLS].to_numpy(dtype=float))
        # Slots < 4 have no observed lag >= 4 -> keep pure D-1
        adj = np.where(df.loc[mask, "time_slot_15m"].to_numpy() >= 4, adj, 0.0)
        out[mask] = np.maximum(out[mask] + adj, 0.05)
    return out


def main() -> None:
    t0 = time.perf_counter()
    pred_path = SEC_DIR / "section_predictions_2026_simple.csv"
    pred = pd.read_csv(pred_path)
    pred["date"] = pd.to_datetime(pred["date"]).dt.normalize()

    act = pd.read_parquet(
        ROOT / "data/processed/section_features_2026.parquet",
        columns=["date", "section_id", "time_slot_15m", "speed_kmh", "travel_time_min"],
    )
    act["date"] = pd.to_datetime(act["date"]).dt.normalize()
    df = pred.merge(act, on=["date", "section_id", "time_slot_15m"], how="inner")

    # Load 2025-fitted corridor Ridge lag models (ZERO fitting on 2026!)
    ridge_by_cor = {}
    for cid in sorted(df["corridor_id"].unique()):
        b = joblib.load(MODEL_DIR / f"lgb_{cid}_2021_2025.joblib")
        ridge_by_cor[cid] = b["ridge_h1"]

    df_lag = add_section_h1_lags(df)
    df_lag["p50_h1"] = apply_2025_ridge(df_lag, ridge_by_cor)
    df_lag["pred_speed_h1"] = np.clip(df_lag["dist_km"] * 60.0 / df_lag["p50_h1"], 5.0, 115.0)

    # Strict Anti-Leakage Perturbation Test
    sample_sec = df_lag["section_id"].iloc[0]
    sample_dt = pd.Timestamp("2026-02-20")
    target_slot = 60
    sub_orig = df[(df["section_id"] == sample_sec) & (df["date"] == sample_dt)].copy()
    sub_pert = sub_orig.copy()
    sub_pert.loc[sub_pert["time_slot_15m"] >= target_slot - 3, "travel_time_min"] += 500.0

    o_df = add_section_h1_lags(sub_orig)
    p_df = add_section_h1_lags(sub_pert)
    o_val = apply_2025_ridge(o_df, ridge_by_cor)[o_df["time_slot_15m"].to_numpy() == target_slot][0]
    p_val = apply_2025_ridge(p_df, ridge_by_cor)[p_df["time_slot_15m"].to_numpy() == target_slot][0]
    diff = abs(float(o_val - p_val))
    assert diff < 1e-12, f"Section H-1h leakage detected! diff={diff}"
    print(f"[Anti-Leakage PASS] 314-Section H-1h future perturbation diff={diff:.1e}", flush=True)

    # Evaluate D-1 vs H-1h on ALL 314 sections + 6 trips
    rows = []
    for scope, sub in [("ALL_314_SECTIONS_OVERALL", df_lag)]:
        for mname, tcol, scol in [
            ("Pure_D1", "p50", "pred_speed"),
            ("Pure_H1h_Ridge", "p50_h1", "pred_speed_h1"),
        ]:
            tt_mae = float(np.mean(np.abs(sub["travel_time_min"] - sub[tcol])))
            tt_mape = float(np.mean(np.abs(sub["travel_time_min"] - sub[tcol]) / np.maximum(sub["travel_time_min"], 0.1)) * 100)
            spd_mae = float(np.mean(np.abs(sub["speed_kmh"] - sub[scol])))
            rows.append({"scope": scope, "model": mname, "tt_mae_min": round(tt_mae, 4), "tt_mape_pct": round(tt_mape, 2), "spd_mae_kmh": round(spd_mae, 2)})

    for tname, cid, lo, hi in TRIPS:
        sub = df_lag[(df_lag["corridor_id"] == cid) & (df_lag["km_from"] >= lo) & (df_lag["km_from"] <= hi)]
        agg = sub.groupby(["date", "time_slot_15m"], as_index=False).agg(
            y=("travel_time_min", "sum"), d1=("p50", "sum"), h1=("p50_h1", "sum")
        )
        for mname, col in [("Pure_D1", "d1"), ("Pure_H1h_Ridge", "h1")]:
            mae = float(np.mean(np.abs(agg["y"] - agg[col])))
            mape = float(np.mean(np.abs(agg["y"] - agg[col]) / np.maximum(agg["y"], 1.0)) * 100)
            rows.append({"scope": tname, "model": mname, "tt_mae_min": round(mae, 3), "tt_mape_pct": round(mape, 2), "spd_mae_kmh": np.nan})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(SEC_DIR / "metrics_section_h1_2026.csv", index=False, encoding="utf-8-sig")
    print("\n=== 314-Section D-1 vs H-1h Ridge (2026 Holdout, 0 fitting on 2026) ===")
    print(res_df.to_string(index=False))

    # Save enriched section predictions with p50_h1
    out_cols = list(pred.columns) + (["p50_h1"] if "p50_h1" not in pred.columns else [])
    df_lag["date"] = df_lag["date"].dt.strftime("%Y-%m-%d")
    df_lag[out_cols].to_csv(pred_path, index=False)
    print(f"\nUpdated {pred_path} with p50_h1 in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
