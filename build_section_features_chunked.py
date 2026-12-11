# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(".").resolve()
OUT = ROOT / "data/processed/section_features.parquet"
PANEL = ROOT / "data/processed/section_panel.parquet"
BASE = ROOT / "data/processed/features_v2_base.parquet"

def lvl(s):
    if pd.isna(s): return -1
    if s>=80: return 0
    if s>=60: return 1
    if s>=40: return 2
    return 3

def main():
    base = pd.read_parquet(BASE)
    base["date"] = pd.to_datetime(base["date"]).dt.normalize()
    drop_cols = ["speed_kmh","volume_15m","travel_time_min","heavy_share","congestion_level","severe_flag"]
    sec_cols = [c for c in base.columns if c.startswith("sec_")]
    base = base.drop(columns=drop_cols + sec_cols, errors="ignore")
    print("base cols:", base.shape[1], "rows:", len(base))

    # Process panel in chunks by year
    panel = pd.read_parquet(PANEL)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["time_slot_15m"] = pd.to_numeric(panel["time_slot_15m"], errors="coerce").astype(int)
    panel["corridor_id"] = panel["corridor_id"].astype(str)
    panel["section_id"] = panel["corridor_id"] + "_" + panel["GantryFrom"].astype(str) + "_" + panel["GantryTo"].astype(str)
    for c in ["speed_kmh","volume_15m","travel_time_min","km_from","dist_km"]:
        panel[c] = pd.to_numeric(panel[c], errors="coerce")

    # Historical features from 2023-2024
    train_hist = panel[panel["date"].dt.year.isin([2023,2024])].copy()
    hist = train_hist.groupby(["corridor_id","section_id","time_slot_15m"]).agg(
        hist_sec_speed_mean=("speed_kmh","mean"),
        hist_sec_speed_p10=("speed_kmh", lambda s: s.quantile(0.10)),
        hist_sec_speed_p90=("speed_kmh", lambda s: s.quantile(0.90)),
        hist_sec_volume_mean=("volume_15m","mean"),
        hist_sec_travel_mean=("travel_time_min","mean"),
        hist_sec_n=("speed_kmh","count"),
    ).reset_index()
    print("hist", hist.shape)
    del train_hist

    # Process by year, save incrementally
    years = sorted(panel["date"].dt.year.unique())
    first = True
    for yr in years:
        print(f"Processing year {yr}...")
        sub = panel[panel["date"].dt.year == yr].copy()
        sub = sub.merge(base, on=["date","corridor_id","time_slot_15m"], how="left", validate="many_to_one")
        sub = sub.merge(hist, on=["corridor_id","section_id","time_slot_15m"], how="left", validate="many_to_one")
        for c in ["hist_sec_speed_mean","hist_sec_speed_p10","hist_sec_speed_p90","hist_sec_volume_mean","hist_sec_travel_mean"]:
            sub[c] = sub[c].fillna(sub[c].mean())
        sub["section_km"] = sub["km_from"]
        sub["section_dist"] = sub["dist_km"]
        sub["congestion_level"] = sub["speed_kmh"].apply(lvl).astype(int)
        # Append to parquet
        if first:
            sub.to_parquet(OUT, index=False)
            first = False
        else:
            # append by reading and concatenating (memory heavy but necessary)
            existing = pd.read_parquet(OUT)
            combined = pd.concat([existing, sub], ignore_index=True)
            combined.to_parquet(OUT, index=False)
            del existing, combined
        del sub
        print(f"  Year {yr} done")

    # Final
    df = pd.read_parquet(OUT)
    print("saved", OUT, df.shape)

if __name__ == "__main__":
    main()
PYEOF
echo "created"