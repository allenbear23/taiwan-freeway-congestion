# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT_DIR = ROOT / "data" / "raw" / "M05A"

def download_one(date_str):
    url = f"https://tisvcloud.freeway.gov.tw/history/TDCS/M05A/M05A_{date_str}.tar.gz"
    out_path = OUT_DIR / f"M05A_{date_str}.tar.gz"
    if out_path.exists():
        return date_str, "SKIP (exists)"
    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 200:
            out_path.write_bytes(resp.content)
            return date_str, "OK"
        else:
            return date_str, f"HTTP {resp.status_code}"
    except Exception as e:
        return date_str, f"ERROR: {e}"

def main(start_date, end_date, max_workers=16):
    from datetime import date, timedelta
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dates = []
    d = pd_date(start_date)
    end = pd_date(end_date)
    while d <= end:
        dates.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)
    
    print(f"Downloading {len(dates)} days with {max_workers} workers...")
    ok = 0; skip = 0; fail = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_one, ds): ds for ds in dates}
        for future in as_completed(futures):
            ds, status = future.result()
            if status == "OK":
                ok += 1
            elif "SKIP" in status:
                skip += 1
            else:
                fail += 1
            if (ok + skip + fail) % 50 == 0:
                print(f"Progress: {ok+skip+fail}/{len(dates)} (OK={ok}, SKIP={skip}, FAIL={fail})")
    print(f"Done: OK={ok}, SKIP={skip}, FAIL={fail}")

def pd_date(s):
    from datetime import datetime
    return datetime.strptime(s, "%Y-%m-%d").date()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2022-12-31")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    main(args.start, args.end, args.workers)
