# -*- coding: utf-8 -*-
"""建立第二版特徵表，供 optimize_v2 / nowcast / conformal 共用。

輸出
----
data/processed/features_v2_base.parquet : 不含同日 target 的 D-1 特徵 + 同日 section
                                          統計（僅供歷史特徵擬合，不直接入模型）
data/processed/features_v2_lags.parquet : 上述 + 同日短期動態（nowcast 專用）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from src import features_v2 as f2
from src import model_features as mf

ROOT = Path(".").resolve()
BASE_OUT = ROOT / "data" / "processed" / "features_v2_base.parquet"
LAGS_OUT = ROOT / "data" / "processed" / "features_v2_lags.parquet"

# 同日 section 統計：只可用來擬合「歷史同期」特徵，不可直接當 day-ahead 特徵。
SECTION_COLS = [
    "sec_speed_min", "sec_speed_p10", "sec_speed_std", "sec_speed_range",
    "sec_slow_share", "sec_med_share", "sec_volume_sum", "sec_volume_cv",
    "sec_bottleneck_pos", "sec_speed_gradient", "sec_travel_sum",
    "sec_n_sections", "sec_volume_weighted_speed",
]
TARGET_COLS = ["speed_kmh", "volume_15m", "travel_time_min", "heavy_share", "congestion_level"]


def main() -> int:
    t0 = time.perf_counter()
    panel, sec, meta = f2.load_panel_with_sections(ROOT)
    print(f"[1/6] 面板 {panel.shape} / section {sec.shape} ({time.perf_counter()-t0:.1f}s)")

    t = time.perf_counter()
    calendar, calendar_status = mf.load_calendar(ROOT)
    events = mf.build_events(calendar, not calendar.empty)
    weather_old, weather_old_status = mf.load_weather(ROOT)
    trends_old, trends_old_status, trend_keywords = mf.load_trends(ROOT)
    policy, policy_status, policy_cols = mf.load_policy(ROOT)
    static, source_status = mf.build_static_features(
        panel, events, not calendar.empty, weather_old, weather_old_status,
        trends_old, trends_old_status, policy)
    print(f"[2/6] 舊版靜態特徵 {static.shape} ({time.perf_counter()-t:.1f}s)")

    t = time.perf_counter()
    weather_ext, weather_ext_status = f2.load_weather_ext(ROOT)
    wx, wx_status = f2.build_weather_features(panel, weather_ext, weather_ext_status)
    cal = f2.build_calendar_features(panel, calendar, events)
    trends_all, trends_all_status = f2.load_trends_all(ROOT)
    tr = f2.build_trends_features(panel, trends_all)
    print(f"[3/6] 新版外部特徵 wx={wx.shape} cal={cal.shape} tr={tr.shape} "
          f"({time.perf_counter()-t:.1f}s)")

    full = panel.copy()
    for col in static.columns:
        if col in full.columns:
            raise ValueError(f"舊版靜態特徵撞名：{col}")
        full[col] = static[col].to_numpy()

    # 只保留不與舊版重複的新日曆欄位
    cal_new = cal.drop(columns=[c for c in cal.columns if c in full.columns and c != "date"], errors="ignore")
    # 舊版 search_anxiety_d1 已由 static 提供；tr 只補新欄位
    tr_new = tr.drop(columns=[c for c in tr.columns if c in full.columns and c != "date"], errors="ignore")
    for df in (wx, cal_new, tr_new):
        if df.empty:
            continue
        keys = ["date", "corridor_id"] if "corridor_id" in df.columns else ["date"]
        full = full.merge(df, on=keys, how="left", validate="many_to_one")

    # 方向互動與 one-hot
    full["is_southbound"] = full["corridor_id"].isin(["N1_SB", "N5_SB"]).astype(int)
    full["is_northbound"] = full["corridor_id"].eq("N5_NB").astype(int)
    full["departure_x_south"] = full["is_departure_window"] * full["is_southbound"]
    full["return_x_north"] = full["is_return_window"] * full["is_northbound"]
    full["is_summer_break"] = (full["is_school_break"].eq(1) & full["month"].isin([7, 8])).astype(int)
    full["is_winter_break"] = (full["is_school_break"].eq(1) & full["month"].isin([1, 2])).astype(int)
    for cor in ("N1_SB", "N5_NB", "N5_SB"):
        full[f"cor_{cor}"] = full["corridor_id"].eq(cor).astype(int)
    for ev, code in f2.EVENT_CODES.items():
        if ev == "NONE":
            continue
        full[f"ev_{ev}"] = full["event_code"].eq(code).astype(int)

    # 欄位排序：識別鍵、target、其餘特徵
    id_cols = ["date", "corridor_id", "time_slot_15m"]
    target_cols = [c for c in TARGET_COLS if c in full.columns]
    other = [c for c in full.columns if c not in id_cols + target_cols]
    full = full[id_cols + target_cols + other]
    full = full.sort_values(["date", "corridor_id", "time_slot_15m"]).reset_index(drop=True)
    full.to_parquet(BASE_OUT, index=False)
    print(f"[4/6] 寫入 {BASE_OUT} {full.shape} ({BASE_OUT.stat().st_size/1e6:.1f} MB)")

    t = time.perf_counter()
    lagged = f2.add_lag_features(full)
    lagged.to_parquet(LAGS_OUT, index=False)
    print(f"[5/6] 寫入 {LAGS_OUT} {lagged.shape} ({LAGS_OUT.stat().st_size/1e6:.1f} MB) "
          f"({time.perf_counter()-t:.1f}s)")

    # 摘要
    summary = {
        "panel_rows": int(len(full)),
        "panel_days": int(full["date"].nunique()),
        "corridors": sorted(full["corridor_id"].unique().tolist()),
        "date_min": str(full["date"].min().date()),
        "date_max": str(full["date"].max().date()),
        "n_features_total": int(len(full.columns) - len(id_cols) - len(target_cols)),
        "weather_ext": weather_ext_status,
        "weather_features": wx_status,
        "trends_all": trends_all_status,
        "calendar": calendar_status,
        "policy": policy_status,
        "trend_keywords": trend_keywords,
        "policy_columns": policy_cols,
        "section_meta": meta,
    }
    import json
    (ROOT / "outputs" / "optimized").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "optimized" / "feature_build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[6/6] 完成，總計 {time.perf_counter()-t0:.1f}s")
    print(f"  特徵欄位數（不含 id/target）：{summary['n_features_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
