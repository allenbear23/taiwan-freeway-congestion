# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(".").resolve()
OUT_DIR = ROOT / "data/processed"

ELECTION_DATES = {"2024-01-13", "2026-11-28"}

def process_year(yr):
    path = OUT_DIR / f"section_features_{yr}.parquet"
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    print(f"Year {yr}: {len(df)} rows")

    df["is_election_day"] = df["date"].dt.strftime("%Y-%m-%d").isin(ELECTION_DATES).astype(int)
    df = df.sort_values(["corridor_id", "section_id", "date", "time_slot_15m"]).reset_index(drop=True)
    df["next_day_cong"] = df.groupby(["corridor_id", "section_id", "time_slot_15m"])["congestion_level"].shift(-1)
    df["next_day_cong"] = df["next_day_cong"].fillna(df["congestion_level"])
    df["is_anticipatory"] = (df["next_day_cong"] > df["congestion_level"]).astype(int)
    election_ts = pd.Timestamp("2026-11-28")
    df["days_to_election"] = (election_ts - df["date"]).dt.days.clip(-365, 365)

    out_path = OUT_DIR / f"section_features_{yr}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"  Saved {out_path}")

if __name__ == "__main__":
    for yr in [2021, 2022, 2023, 2024, 2025, 2026]:
        process_year(yr)