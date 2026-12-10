# -*- coding: utf-8 -*-
"""[MOCK_TEST_ONLY] 2026 前瞻驗證管線的端到端測試，僅驗證程式邏輯，絕不作為研究結論。

用合成面板（隨機種子固定）跑完整鏈路：
  phase2_model.py（train 2023–2025 / test 2026）→ prospective_2026.py（分層報告）
驗證：檔名跟著測試年份走、2026 makeup_week_flag 恆為 0、分層表與報告檔產出、
指標落在合理範圍。真實 2026 數字必須等 TISVCLOUD 資料下載後重跑。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import generate_policy_rules as gpr  # noqa: E402
import phase2_model as pm  # noqa: E402
import prospective_2026 as p26  # noqa: E402


def _synthetic_panel(root: Path, seed: int = 7) -> None:
    """[MOCK_TEST_ONLY] 合成走廊面板：3 走廊 × 96 時段，速度含連假尖峰下凹。"""
    rng = np.random.default_rng(seed)
    base_speed = {"N5_SB": 78.0, "N5_NB": 72.0, "N1_SB": 88.0}
    km = {"N5_SB": 31.0, "N5_NB": 31.0, "N1_SB": 55.0}
    rows = []
    for ev in config.HOLIDAY_EVENTS:
        start = pd.Timestamp(ev["start"]) - pd.Timedelta(days=1)
        end = pd.Timestamp(ev["end"]) + pd.Timedelta(days=1)
        for d in pd.date_range(start, end):
            in_core = pd.Timestamp(ev["start"]) <= d <= pd.Timestamp(ev["end"])
            for cid, spd0 in base_speed.items():
                for slot in range(96):
                    hour = slot * 15 / 60
                    peak = (6 <= hour < 12) if cid.endswith("_SB") else (13 <= hour < 18)
                    dip = 28.0 if (in_core and peak) else (8.0 if peak else 0.0)
                    speed = float(np.clip(spd0 - dip + rng.normal(0, 4), 25, 110))
                    level = 0 if speed >= 80 else (1 if speed >= 60 else (2 if speed >= 40 else 3))
                    rows.append({
                        "date": d, "time_slot_15m": slot, "corridor_id": cid,
                        "speed_kmh": speed, "volume_15m": float(rng.integers(50, 400)),
                        "travel_time_min": km[cid] / speed * 60.0,
                        "heavy_share": float(rng.uniform(0.05, 0.2)),
                        "congestion_level": level, "n_sections": 5,
                    })
    panel = pd.DataFrame(rows)
    for d, sub in panel.groupby(panel["date"].dt.strftime("%Y%m%d")):
        out = root / "data" / "processed" / "days" / d
        out.mkdir(parents=True, exist_ok=True)
        sub.to_parquet(out / "corridor.parquet", index=False)


def _synthetic_external(root: Path) -> None:
    """[MOCK_TEST_ONLY] 最小外部資料：日曆、天氣、Trends、規則重建政策表。"""
    ext = root / "data" / "external"
    # 日曆：連假日本體＋週末放假；2024-02-17 標一筆補班（僅供測試 makeup 旗標邏輯）
    for year in (2023, 2024, 2025, 2026):
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
        off = pd.Series(0, index=days)
        for ev in config.HOLIDAY_EVENTS:
            if ev["year"] == year:
                off.loc[pd.Timestamp(ev["start"]):pd.Timestamp(ev["end"])] = 2
        off.loc[days.weekday >= 5] = 2
        note = pd.Series("", index=days, dtype=object)
        if year == 2024:
            note.loc[pd.Timestamp("2024-02-17")] = "補班"
            off.loc[pd.Timestamp("2024-02-17")] = 0
        cal = pd.DataFrame({
            "西元日期": days.strftime("%Y%m%d").astype(int),
            "星期": days.strftime("%a").str[0],
            "是否放假": off.to_numpy(dtype=int),
            "備註": note.to_numpy(),
        })
        (ext / "calendar").mkdir(parents=True, exist_ok=True)
        cal.to_csv(ext / "calendar" / f"office_calendar_{year}.csv",
                   index=False, encoding="utf-8-sig")
    # 天氣：每站每小時一列（僅日統計會被用到）
    dates = pd.date_range("2023-01-01", "2026-12-31", freq="D")
    rng = np.random.default_rng(11)
    for st in ("TPE", "YLP", "TAY"):
        hourly = pd.DataFrame({
            "datetime": np.repeat(dates.to_numpy(), 24),
            "precip_mm": rng.uniform(0, 3, len(dates) * 24),
            "temp_c": rng.uniform(15, 30, len(dates) * 24),
        })
        (ext / "weather").mkdir(parents=True, exist_ok=True)
        hourly.to_csv(ext / "weather" / f"hourly_{st}.csv", index=False, encoding="utf-8-sig")
    # Trends：四關鍵字每日值
    tr = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "geo": "TW"})
    for kw in ("高乘載", "雪隧", "國道5號", "天氣"):
        tr[kw] = rng.uniform(0, 100, len(dates)).round(1)
    (ext / "trends").mkdir(parents=True, exist_ok=True)
    tr.to_csv(ext / "trends" / "trends_TW.csv", index=False, encoding="utf-8-sig")
    # 政策表：沿用規則重建（2023–2026）
    (ext / "policy").mkdir(parents=True, exist_ok=True)
    gpr.build().to_csv(ext / "policy" / "holiday_controls.csv", index=False, encoding="utf-8-sig")


class TestProspective2026(unittest.TestCase):
    def test_full_pipeline_on_synthetic_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _synthetic_panel(root)
            _synthetic_external(root)
            # 1) 2026 日曆邏輯：makeup 恆為 0、9 場連假
            import src.model_features as mf
            cal, _ = mf.load_calendar(root)
            ev = mf.build_events(cal, not cal.empty)
            ev26 = ev[ev["year"] == 2026]
            self.assertEqual(len(ev26), 9, "[MOCK_TEST_ONLY] 2026 應有 9 場連假")
            self.assertTrue((ev26["makeup_week_flag"] == 0).all(),
                            "[MOCK_TEST_ONLY] 2026 makeup_week_flag 應恆為 0")
            self.assertEqual(int(ev26[ev26["event"] == "中秋"]["total_days"].iloc[0]), 4,
                             "[MOCK_TEST_ONLY] 中秋應為 9/25–9/28 共 4 天")
            # 2) phase2：train 2023–2025 / test 2026，檔名跟著年份走
            pm.main(["--root", str(root), "--train-years", "2023,2024,2025",
                     "--test-years", "2026", "--out-subdir", "phase2_2026"])
            out_dir = root / "outputs" / "phase2_2026"
            self.assertTrue((out_dir / "predictions_2026.csv").exists())
            self.assertTrue((out_dir / "predictions_2026_all_models.csv").exists())
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["split"]["test_years"], "2026")
            self.assertIn("makeup_week_flag", summary["feature_lists"]["C"],
                            "[MOCK_TEST_ONLY] 模型 C 應含補班特徵（2026 年值恆為 0）")
            m = summary["metrics"]["C"]
            self.assertTrue(0 <= m["macro_f1"] <= 1)
            self.assertTrue(0 <= m["p90_coverage"] <= 1)
            # 3) 前瞻腳本：分層報告產出，新假日型態分層存在
            rc = p26.main(["--root", str(root)])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "prospective_2026_report.md").exists())
            strat = pd.read_csv(out_dir / "prospective_2026_metrics.csv", encoding="utf-8-sig")
            strata = set(strat["stratum"])
            self.assertIn("全部", strata)
            self.assertIn("新假日型態", strata)
            self.assertIn("舊假日型態", strata)
            self.assertTrue(any(s.startswith("連假:勞動節") for s in strata),
                            "[MOCK_TEST_ONLY] 應有勞動節分層")
            report = (out_dir / "prospective_2026_report.md").read_text(encoding="utf-8")
            self.assertIn("2025 test", report)
            self.assertIn("makeup_week_flag", report)


if __name__ == "__main__":
    unittest.main()
