# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"

# Load 2026 predictions (percorr) which has y_true
preds = pd.read_csv(OUT / "predictions_2026_percorr.csv")
preds["date"] = pd.to_datetime(preds["date"])
print("Columns:", list(preds.columns))
print("Shape:", preds.shape)
print("Date range:", preds["date"].min(), "to", preds["date"].max())
print()

# Holiday dates in 2026
holidays = {
    "春節": ["2026-02-14", "2026-02-15", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20", "2026-02-21", "2026-02-22"],
    "228": ["2026-02-27", "2026-02-28", "2026-03-01"],
    "清明": ["2026-04-03", "2026-04-04", "2026-04-05", "2026-04-06"],
    "端午": ["2026-06-19", "2026-06-20", "2026-06-21"],
    "中秋": ["2026-09-25", "2026-09-26", "2026-09-27"],
    "國慶": ["2026-10-09", "2026-10-10", "2026-10-11"],
}

for hol_name, dates in holidays.items():
    sub = preds[preds["date"].isin(pd.to_datetime(dates))]
    if sub.empty:
        print(f"=== {hol_name}: 無資料 ===")
        continue
    # For N5 (most congested corridor), show hourly congestion comparison
    for cor in ["N5_NB", "N5_SB"]:
        csub = sub[sub["corridor_id"] == cor]
        if csub.empty:
            continue
        # Aggregate by hour: max congestion level (actual vs predicted)
        csub = csub.copy()
        csub["hour"] = csub["time_slot_15m"] // 4
        actual_hourly = csub.groupby("hour")["y_true_class"].max()
        pred_hourly = csub.groupby("hour")["y_pred_class"].max()
        # Find peak congestion hours
        peak_actual = actual_hourly.idxmax() if len(actual_hourly) > 0 else -1
        peak_pred = pred_hourly.idxmax() if len(pred_hourly) > 0 else -1
        severe_actual = (csub["y_true_class"] >= 2).sum()
        severe_pred = (csub["y_pred_class"] >= 2).sum()
        mae_p50 = (csub["y_true_class"] - csub["y_pred_class"]).abs().mean() if "y_true_class" in csub else 0
        print(f"=== {hol_name} | {cor} ===")
        print(f"  峰值壅塞時段: 實際 {peak_actual:02d}:00, 預測 {peak_pred:02d}:00")
        print(f"  嚴重壅塞筆數: 實際 {severe_actual}, 預測 {severe_pred}")
        # Show a few key hours
        for h in [6, 8, 10, 12, 14, 16, 18, 20]:
            if h in actual_hourly.index:
                a = int(actual_hourly[h])
                p = int(pred_hourly[h])
                match = "✓" if a == p else "✗"
                print(f"    {h:02d}:00  實際={a} 預測={p} {match}")
        print()
