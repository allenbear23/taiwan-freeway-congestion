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

# 1. Load section panel
panel = pd.read_parquet(PANEL)
print("panel", panel.shape)

# 2. Load global features (corridor level) - keep feature cols + keys
base = pd.read_parquet(BASE)
base["date"] = pd.to_datetime(base["date"]).dt.normalize()
# drop sec_* and target cols, keep global features
drop_cols = ["speed_kmh","volume_15m","travel_time_min","heavy_share","congestion_level","severe_flag"]
sec_cols = [c for c in base.columns if c.startswith("sec_")]
base = base.drop(columns=drop_cols + sec_cols, errors="ignore")
# keys: date, corridor_id, time_slot_15m
print("base cols:", base.shape[1])

# 3. Merge global features into section panel
panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
merged = panel.merge(base, on=["date","corridor_id","time_slot_15m"], how="left", validate="many_to_one")
print("merged", merged.shape)

# 4. Historical per-section features from training data (2023-2024)
train = merged[merged["date"].dt.year.isin([2023,2024])].copy()
hist = train.groupby(["corridor_id","section_id","time_slot_15m"]).agg(
    hist_sec_speed_mean=("speed_kmh","mean"),
    hist_sec_speed_p10=("speed_kmh", lambda s: s.quantile(0.10)),
    hist_sec_speed_p90=("speed_kmh", lambda s: s.quantile(0.90)),
    hist_sec_volume_mean=("volume_15m","mean"),
    hist_sec_travel_mean=("travel_time_min","mean"),
    hist_sec_n=("speed_kmh","count"),
).reset_index()
print("hist", hist.shape)

# merge hist into merged
merged = merged.merge(hist, on=["corridor_id","section_id","time_slot_15m"], how="left", validate="many_to_one")
# fill missing hist with corridor-level hist (fallback: global mean)
for c in ["hist_sec_speed_mean","hist_sec_speed_p10","hist_sec_speed_p90","hist_sec_volume_mean","hist_sec_travel_mean"]:
    merged[c] = merged[c].fillna(merged[c].mean())

# 5. Add section-level identifiers as features
merged["section_km"] = merged["km_from"]
merged["section_dist"] = merged["dist_km"]

# 6. Congestion level (already in panel, but recompute to be safe)
def lvl(s):
    if pd.isna(s): return -1
    if s>=80: return 0
    if s>=60: return 1
    if s>=40: return 2
    return 3
merged["congestion_level"] = merged["speed_kmh"].apply(lvl).astype(int)

# 7. Save
merged.to_parquet(OUT, index=False)
print("saved", OUT, merged.shape)
