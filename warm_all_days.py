# -*- coding: utf-8 -*-
"""處理所有可用日期的 M05A 資料（非僅代表性日期）。"""
from __future__ import annotations
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(".").resolve()))
from config import PROCESSED
from eda_screener import *  # noqa
from src.clean import CleaningAudit, aggregate
from src.tdcs import ensure_day, read_m05a_day
from src.utils import load_gantry_overrides

ROADS = {"01", "03", "05"}

def warm_one(ds: str) -> tuple[str, str]:
    day_dir = PROCESSED / "days" / ds
    cached = day_dir / "section.parquet"
    if cached.exists():
        return ds, "cached"
    try:
        desc = ensure_day("M05A", pd.Timestamp(ds))
        raw = read_m05a_day(desc, roads=ROADS)
        if raw.empty:
            return ds, "empty"
        audit = CleaningAudit()
        c, s, f, a = aggregate(raw, overrides=load_gantry_overrides(), audit=audit)
        if s.empty:
            return ds, "no_section"
        day_dir.mkdir(parents=True, exist_ok=True)
        s.to_parquet(day_dir / "section.parquet", index=False)
        return ds, "ok"
    except Exception as e:
        return ds, f"error:{str(e)[:80]}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-06-22")
    ap.add_argument("--end", default="2026-09-28")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    start = pd.Timestamp(args.start).date()
    end = pd.Timestamp(args.end).date()
    todo = []
    d = start
    while d <= end:
        todo.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)

    # Skip already cached
    existing = set()
    days_dir = PROCESSED / "days"
    if days_dir.exists():
        existing = set(p.name for p in days_dir.iterdir() if p.is_dir())
    todo = [ds for ds in todo if ds not in existing]
    print(f"目標 {len(todo)} 天（已快取 {len(existing)} 天），workers={args.workers}", flush=True)

    done = 0; failed = 0; ok = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(warm_one, ds): ds for ds in todo}
        for fut in as_completed(futures):
            ds, status = fut.result()
            done += 1
            if status == "ok":
                ok += 1
            elif status.startswith("error"):
                failed += 1
            if done % 10 == 0 or status.startswith("error"):
                print(f"[{done}/{len(todo)}] {ds} {status} (ok={ok}, fail={failed})", flush=True)
    print(f"DONE: ok={ok}, failed={failed}, cached_skipped={len(existing)}")

if __name__ == "__main__":
    main()