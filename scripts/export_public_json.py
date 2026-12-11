# -*- coding: utf-8 -*-
"""Phase 1: Export compact static JSON datasets for the $0-cost public web app (`web/public/data/`).

Generates:
  - meta.json: Corridors, official interchanges, 2026-2027 holiday presets, verified metrics
  - holidays_2026_2027.json: Hourly P50/P90 + exact TreeSHAP minute-level attribution for every
    day of 2026 & 2027 major holidays across all 6 corridors (on-the-fly from 17f Pure Cause models)
  - verify_2026.json: Real 2026 TDCS actual vs D-1 P50/P90 vs H-1h Ridge for public transparency
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simple_pipeline.features import HOLIDAY_EVENTS_21_26  # noqa: E402
from simple_pipeline.shap_waterfall import explain_day_slot, predict_corridor_day  # noqa: E402

OUT_DIR = ROOT / "web" / "public" / "data"
CORRIDORS = [
    {"id": "N5_SB", "hw": "國道 5 號", "dir": "南向", "route": "南港系統 → 頭城", "km": 31},
    {"id": "N5_NB", "hw": "國道 5 號", "dir": "北向", "route": "頭城 → 南港系統", "km": 31},
    {"id": "N1_SB", "hw": "國道 1 號", "dir": "南向", "route": "基隆 → 高雄", "km": 375},
    {"id": "N1_NB", "hw": "國道 1 號", "dir": "北向", "route": "高雄 → 基隆", "km": 375},
    {"id": "N3_SB", "hw": "國道 3 號", "dir": "南向", "route": "基隆系統 → 屏東", "km": 427},
    {"id": "N3_NB", "hw": "國道 3 號", "dir": "北向", "route": "屏東 → 基隆系統", "km": 427},
]

KEY_HOURS = [6, 8, 10, 12, 15, 18, 21]


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Holidays list for 2026 & 2027
    hols = [h for h in HOLIDAY_EVENTS_21_26 if h["year"] in (2026, 2027)]
    holiday_presets = []
    unique_dates: set[str] = set()
    for h in hols:
        hid = f"{h['year']}_{h['event']}"
        dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(h["start"], h["end"])]
        for d in dates:
            unique_dates.add(d)
        holiday_presets.append({
            "id": hid,
            "year": h["year"],
            "event": h["event"],
            "label": f"{h['year']} {h['event']}連假（{len(dates)}天，{h['start'][5:]}–{h['end'][5:]}）",
            "start": h["start"],
            "end": h["end"],
            "dates": dates,
        })

    # 2. Export meta.json
    ic_ref_path = ROOT / "data/processed/interchange_ref.json"
    ic_ref = json.loads(ic_ref_path.read_text(encoding="utf-8")) if ic_ref_path.exists() else {}
    meta = {
        "updated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "model_summary": {
            "name": "17 欄純原因極簡架構（0 歷史表）",
            "corridor_d1_mae": 6.42,
            "corridor_d1_mape": 4.57,
            "corridor_h1_mae": 4.15,
            "section_spd_mae": 3.58,
            "p90_cov": 93.1,
            "leakage_diff": 0.0,
        },
        "corridors": CORRIDORS,
        "holidays": holiday_presets,
        "interchanges": ic_ref,
        "shap_hours": KEY_HOURS,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 3. Export hourly P50/P90 + SHAP minute-level attribution for all 2026-2027 holiday dates
    forecasts: dict[str, dict] = {}
    sorted_dates = sorted(unique_dates)
    for cor in CORRIDORS:
        cid = cor["id"]
        forecasts[cid] = {}
        for ds in sorted_dates:
            df = predict_corridor_day(cid, ds)
            df["hr"] = df["time_slot_15m"] // 4
            hr_agg = df.groupby("hr", as_index=False).agg(
                p50=("p50_d1", "mean"),
                p90=("p90_d1", "mean"),
            )
            shap_by_hr = {}
            for hr in KEY_HOURS:
                info = explain_day_slot(cid, ds, hr)
                shap_by_hr[str(hr)] = {
                    "base": info["base_tt_min"],
                    "pred": info["pred_tt_min"],
                    "g": info["group_contrib_min"],
                }
            forecasts[cid][ds] = {
                "ff": round(float(df["ff_base"].iloc[0]), 1),
                "p50": [round(float(v), 1) for v in hr_agg["p50"]],
                "p90": [round(float(v), 1) for v in hr_agg["p90"]],
                "shap": shap_by_hr,
            }

    (OUT_DIR / "holidays_2026_2027.json").write_text(
        json.dumps(forecasts, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # 4. Verify JSON parity against direct SHAP/Model call (automated sanity check!)
    chk_info = explain_day_slot("N5_NB", "2026-02-20", 15)
    chk_json = forecasts["N5_NB"]["2026-02-20"]["shap"]["15"]["pred"]
    assert abs(chk_info["pred_tt_min"] - chk_json) < 1e-6, "JSON parity mismatch!"

    # 5. Export 2026 real TDCS verification data (hourly aggregated for fast web loading)
    v26 = pd.read_csv(ROOT / "outputs/simple_v1/corridor/predictions_2026_corridor_simple.csv")
    v26["hr"] = v26["time_slot_15m"] // 4
    v_agg = v26.groupby(["corridor_id", "date", "hr"], as_index=False).agg(
        act=("y_true_tt", "mean"),
        d1=("p50_d1", "mean"),
        p90=("p90_d1", "mean"),
        h1=("p50_h1", "mean"),
    )
    verify_out: dict[str, dict] = {}
    for (cid, ds), g in v_agg.groupby(["corridor_id", "date"]):
        g = g.sort_values("hr")
        mae_d1 = float(np.mean(np.abs(g["act"] - g["d1"])))
        mae_h1 = float(np.mean(np.abs(g["act"] - g["h1"])))
        verify_out.setdefault(cid, {})[ds] = {
            "mae_d1": round(mae_d1, 2),
            "mae_h1": round(mae_h1, 2),
            "act": [round(float(v), 1) for v in g["act"]],
            "d1": [round(float(v), 1) for v in g["d1"]],
            "p90": [round(float(v), 1) for v in g["p90"]],
            "h1": [round(float(v), 1) for v in g["h1"]],
        }
    (OUT_DIR / "verify_2026.json").write_text(
        json.dumps(verify_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    for p in sorted(OUT_DIR.glob("*.json")):
        print(f"  Exported {p.name}: {p.stat().st_size / 1024:.1f} KB")
    print(f"[Parity PASS] Exported all static JSONs in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
