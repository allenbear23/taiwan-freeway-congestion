# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "data/processed/section_features.parquet"
OUT_V2 = ROOT / "data/processed/section_features_v2.parquet"

# Known Taiwan election dates
ELECTION_DATES = {
    "2024-01-13",  # 總統+立委
    "2026-11-28",  # 九合一
}

def main():
    print("Loading section_features...")
    df = pd.read_parquet(OUT)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    print(f"Loaded {len(df)} rows")

    # 1. Election day feature
    df["is_election_day"] = df["date"].dt.strftime("%Y-%m-%d").isin(ELECTION_DATES).astype(int)
    print(f"Election days: {df['is_election_day'].sum()}")

    # 2. Anticipatory: next-day historical congestion
    # For each (corridor, section, time_slot), compute mean congestion of next calendar day
    # We'll use a 1-day shift within the same corridor/section
    df = df.sort_values(["corridor_id", "section_id", "date", "time_slot_15m"]).reset_index(drop=True)
    
    # Compute next-day congestion proxy: shift congestion_level by 96 slots (1 day)
    df["next_day_cong"] = df.groupby(["corridor_id", "section_id", "time_slot_15m"])["congestion_level"].shift(-1)
    df["next_day_cong"] = df["next_day_cong"].fillna(df["congestion_level"])
    
    # 3. Is day before peak return (for holidays)
    # Approximate: if next_day_cong > current cong, flag as anticipatory day
    df["is_anticipatory"] = (df["next_day_cong"] > df["congestion_level"]).astype(int)
    
    # 4. Days to election
    election_ts = pd.Timestamp("2026-11-28")
    df["days_to_election"] = (election_ts - df["date"]).dt.days.clip(-365, 365)
    
    print(f"New features added. Saving to {OUT_V2}...")
    df.to_parquet(OUT_V2, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
