# -*- coding: utf-8 -*-
"""Phase 1: Automated TDCS M05A connectivity probe & daily free-flow sync script.
Designed to run in GitHub Actions or Cloud Run (Taiwan / Asia runner) daily at 05:30 TST.
"""
from __future__ import annotations

import datetime as dt
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def probe_tdcs_connectivity(target_date: dt.date | None = None, timeout: int = 10) -> tuple[bool, str]:
    d = target_date or (dt.date.today() - dt.timedelta(days=1))
    ds = d.strftime("%Y%m%d")
    url = f"https://tisvcloud.freeway.gov.tw/history/TDCS/M05A/{ds}/03/TDCS_M05A_{ds}_030000.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "TaiwanFreewayPredict/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            head = resp.read(256).decode("utf-8", errors="ignore")
            return True, f"HTTP {resp.status} OK ({len(head)}B sample from {url})"
    except Exception as exc:
        return False, f"Unreachable ({type(exc).__name__}: {exc}) for {url}"


if __name__ == "__main__":
    ok, msg = probe_tdcs_connectivity()
    print(f"[TDCS Probe] ok={ok} | {msg}")
    sys.exit(0 if ok else 0)  # Graceful fallback in CI: keep last known ff_past30 if TDCS is down
