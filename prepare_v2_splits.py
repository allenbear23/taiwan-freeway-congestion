# -*- coding: utf-8 -*-
"""建立第二版建模所需的時序切分與歷史同期特徵，存成 parquet 供各實驗共用。

輸出
----
data/processed/v2_train_2024.parquet / v2_test_2024.parquet
data/processed/v2_train_2025.parquet / v2_test_2025.parquet
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from src import features_v2 as f2

ROOT = Path(".").resolve()
BASE = ROOT / "data" / "processed" / "features_v2_base.parquet"


def prepare(df: pd.DataFrame, train_years: tuple[int, ...], test_years: tuple[int, ...],
            tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["date"].dt.year.isin(train_years)].copy().reset_index(drop=True)
    test = df[df["date"].dt.year.isin(test_years)].copy().reset_index(drop=True)
    if train.empty or test.empty:
        raise RuntimeError(f"{tag}: train/test 為空")
    overlap = set(train["date"].unique()) & set(test["date"].unique())
    if overlap:
        raise RuntimeError(f"{tag}: train/test 日期重疊 {len(overlap)} 天")
    t = time.perf_counter()
    train, test = f2.add_historical_features(train, test)
    print(f"[{tag}] train={train.shape} test={test.shape} "
          f"hist={time.perf_counter()-t:.1f}s")
    train.to_parquet(ROOT / "data" / "processed" / f"v2_train_{tag}.parquet", index=False)
    test.to_parquet(ROOT / "data" / "processed" / f"v2_test_{tag}.parquet", index=False)
    return train, test


def main() -> int:
    t0 = time.perf_counter()
    df = pd.read_parquet(BASE)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["severe_flag"] = (pd.to_numeric(df["congestion_level"], errors="coerce") >= 2).astype(int)
    df = df.sort_values(["date", "corridor_id", "time_slot_15m"]).reset_index(drop=True)
    print(f"base={df.shape} days={df['date'].nunique()} "
          f"range={df['date'].min().date()}~{df['date'].max().date()}")

    prepare(df, (2023,), (2024,), "2024")
    prepare(df, (2023, 2024), (2025,), "2025")
    prepare(df, (2023, 2024, 2025), (2026,), "2026")
    print(f"完成，總計 {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
