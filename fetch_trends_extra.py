# -*- coding: utf-8 -*-
"""補抓第二版候選 Google Trends 關鍵字（與『天氣』錨點比值），存成獨立檔。

不覆蓋既有 trends_TW.csv；抓取失敗的關鍵字不會寫入假值。
輸出：data/external/trends/trends_extra_TW.csv
"""
from __future__ import annotations

import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from config import EXTERNAL, TRENDS_GEO, TRENDS_HL, TRENDS_TZ  # noqa: E402
from fetch_trends_h1a import END, START, _fetch_chunk, _series, _stitch  # noqa: E402
from src.external import _chunks, _read_csv  # noqa: E402

EXTRA_KEYWORDS = ("塞車", "國道", "返鄉", "出遊")
OUT = EXTERNAL / "trends" / "trends_extra_TW.csv"


def main() -> int:
    try:
        from pytrends.request import TrendReq
    except ImportError:
        print("pytrends 未安裝，終止。", file=sys.stderr)
        return 3
    pytrends = TrendReq(hl=TRENDS_HL, tz=TRENDS_TZ, retries=2, backoff_factor=1.5)

    added: dict[str, pd.Series] = {}
    for kw in EXTRA_KEYWORDS:
        print(f"[{kw}] 抓取 {START} ~ {END}")
        pieces: list[pd.Series] = []
        consec_fail = 0
        for c_start, c_end in _chunks(pd.Timestamp(START), pd.Timestamp(END)):
            sub = _fetch_chunk(pytrends, kw, c_start, c_end)
            if sub is None or kw not in sub.columns:
                consec_fail += 1
                if consec_fail >= 3:
                    print(f"  {kw}: 連續失敗，跳過", file=sys.stderr)
                    break
                continue
            consec_fail = 0
            pieces.append(_series(sub, kw))
        if pieces:
            added[kw] = _stitch(pieces)

    if not added:
        print("API_ERROR：沒有成功抓取的關鍵字。", file=sys.stderr)
        return 4

    out = pd.DataFrame(added).sort_index()
    out.index.name = "date"
    out = out.reset_index()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"寫入 {OUT}；欄位={list(out.columns)}，列數={len(out)}")
    for kw in added:
        s = out[kw]
        print(f"  {kw}: 非空={int(s.notna().sum())}，非零={int((s.fillna(0) != 0).sum())}，"
              f"中位數={s.median():.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
