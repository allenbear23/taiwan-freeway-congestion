# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(".").resolve()
DAYS = ROOT / "data/processed/days"
OUT = ROOT / "data/processed/historical_ref.parquet"

def lvl(s):
    if pd.isna(s): return -1
    if s>=80: return 0
    if s>=60: return 1
    if s>=40: return 2
    return 3

frames = []
for d in sorted(DAYS.iterdir()):
    if not d.is_dir(): continue
    sp = d / "section.parquet"
    if not sp.exists(): continue
    df = pd.read_parquet(sp)
    # only historical years 2023-2025
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].dt.year.max() > 2025:
        # skip 2026 to keep as "unseen" comparison? Actually include all for ref
        pass
    df["congestion_level"] = df["speed_kmh"].apply(lvl).astype(int)
    df["weekday"] = df["date"].dt.weekday
    frames.append(df[["corridor_id","km_from","weekday","time_slot_15m","congestion_level","travel_time_min"]])

all_df = pd.concat(frames, ignore_index=True)
print("total rows:", len(all_df))

agg = all_df.groupby(["corridor_id","km_from","weekday","time_slot_15m"]).agg(
    hist_cong=("congestion_level","mean"),
    hist_p50=("travel_time_min","mean"),
    n=("congestion_level","size"),
).reset_index()
agg["hist_cong"] = agg["hist_cong"].round(2)
agg["hist_p50"] = agg["hist_p50"].round(2)
agg.to_parquet(OUT, index=False)
print("saved", OUT, agg.shape)
