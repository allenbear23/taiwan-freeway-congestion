# -*- coding: utf-8 -*-
"""建立 section-level 面板：每段 (corridor, gantry pair) × 每時段。"""
from __future__ import annotations
import sys, glob, os
from pathlib import Path
import pandas as pd

ROOT = Path(".").resolve()
OUT = ROOT / "data" / "processed" / "section_panel.parquet"

frames = []
for p in sorted(glob.glob(str(ROOT / "data/processed/days/*/section.parquet"))):
    df = pd.read_parquet(p)
    frames.append(df)
print(f"reading {len(frames)} day files...")
panel = pd.concat(frames, ignore_index=True)
panel["date"] = pd.to_datetime(panel["date"], errors="coerce").dt.normalize()
panel = panel.dropna(subset=["date"])
panel["time_slot_15m"] = pd.to_numeric(panel["time_slot_15m"], errors="coerce").astype(int)
panel["corridor_id"] = panel["corridor_id"].astype(str)
panel["section_id"] = panel["corridor_id"] + "_" + panel["GantryFrom"].astype(str) + "_" + panel["GantryTo"].astype(str)
panel["speed_kmh"] = pd.to_numeric(panel["speed_kmh"], errors="coerce")
panel["volume_15m"] = pd.to_numeric(panel["volume_15m"], errors="coerce")
panel["travel_time_min"] = pd.to_numeric(panel["travel_time_min"], errors="coerce")
panel["km_from"] = pd.to_numeric(panel["km_from"], errors="coerce")
panel["dist_km"] = pd.to_numeric(panel["dist_km"], errors="coerce")
# congestion level from speed
import numpy as np
def lvl(s):
    if pd.isna(s): return -1
    if s>=80: return 0
    if s>=60: return 1
    if s>=40: return 2
    return 3
panel["congestion_level"] = panel["speed_kmh"].apply(lvl).astype(int)
panel = panel.sort_values(["date","corridor_id","section_id","time_slot_15m"]).reset_index(drop=True)
panel.to_parquet(OUT, index=False)
print(f"saved {OUT}: {panel.shape}")
print(panel["corridor_id"].value_counts())
