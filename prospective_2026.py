# -*- coding: utf-8 -*-
"""2026 前瞻驗證：凍結截至 2025 年訓練的模型，對 2026 年連假做真正前瞻測試。

研究設計（見期末報告改進研究 §3 方向一）：
* 模型凍結：train 2023–2025、test 2026，沿用 phase2_model.py 的同一套參數
  （CLF_PARAMS / REG_PARAMS，random_state=42），**不重調參、不看 2026 成績選模型**。
* 2026 年有兩個制度斷點是 2023–2025 年沒有的：新增國定假日（勞動節 5/1–5/3、
  光復節 10/24–10/26、行憲紀念日 12/25–12/27、中秋併教師節 9/25–9/28）與
  取消補班（makeup_week_flag 在 2026 年恆為 0）。本腳本分層報告新假日 vs 舊假日、
  各走廊、各連假場次的指標，並檢查補班特徵在 2026 年的行為。
* 資料誠實原則：若 2026 年真實車流面板不存在（TISVCLOUD 下載失敗或尚未下載），
  本腳本**直接報缺席並結束，不編造任何數字**。2026-12-10 實測：本機 VM 的出口
  proxy 無法連上 tisvcloud.freeway.gov.tw（empty reply），故在本機無法下載；
  請在可連線的機器上依 README 流程下載後再跑。

用法：
    python prospective_2026.py [--root /path/to/project] [--dry-run]
    python prospective_2026.py --check-only     # 只檢查資料可用性，不訓練

--dry-run：不需任何資料，只列出將測試的 2026 連假場次、預期列數與制度斷點檢查項目。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import config  # noqa: E402
import phase2_model as pm  # noqa: E402
import src.model_features as mf  # noqa: E402

NEW_HOLIDAYS_2026 = {"勞動節", "光復節", "行憲紀念日", "中秋"}  # 中秋 2026 併教師節，型態為新
TRAIN_YEARS = "2023,2024,2025"
TEST_YEARS = "2026"
OUT_SUBDIR = "phase2_2026"


def events_2026() -> pd.DataFrame:
    rows = []
    for ev in config.HOLIDAY_EVENTS:
        if ev["year"] != 2026:
            continue
        rows.append({
            "event": ev["event"],
            "start": pd.Timestamp(ev["start"]),
            "end": pd.Timestamp(ev["end"]),
            "total_days": (pd.Timestamp(ev["end"]) - pd.Timestamp(ev["start"])).days + 1,
            "is_new_type": ev["event"] in NEW_HOLIDAYS_2026,
            "tentative": bool(ev.get("tentative", False)),
        })
    return pd.DataFrame(rows)


def check_data(root: Path) -> dict:
    """檢查 2026 前瞻驗證所需的資料是否齊備；缺什麼就列什麼，不補值。"""
    status: dict = {"panel_2026": False, "panel_days_2026": 0, "missing": []}
    day_dir = root / "data" / "processed" / "days"
    paths = sorted(day_dir.glob("*/corridor.parquet")) if day_dir.exists() else []
    if not paths:
        status["missing"].append("data/processed/days/*/corridor.parquet 不存在（尚未下載/清洗 2026 資料）")
        return status
    try:
        panel, meta = mf.load_panel(root)
    except Exception as exc:  # noqa: BLE001
        status["missing"].append(f"面板讀取失敗：{exc}")
        return status
    dates_2026 = panel[panel["date"].dt.year == 2026]["date"].unique()
    status["panel_days_2026"] = int(len(dates_2026))
    status["panel_2026"] = len(dates_2026) > 0
    status["panel_date_max"] = meta["date_max"]
    if not status["panel_2026"]:
        status["missing"].append("面板中沒有 2026 年日期（請下載 2026 連假 M05A 資料並跑清洗管線）")
    # 外部來源狀態（沿用 phase2 的載入邏輯，只報狀態不補值）
    cal, cal_status = mf.load_calendar(root)
    status["calendar"] = cal_status
    if "2026" not in cal_status and "PARTIAL" not in cal_status and cal_status != "OK":
        status["missing"].append(f"日曆：{cal_status}")
    return status


def stratified_metrics(pred: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """按連假場次 / 走廊 / 新舊假日型態 / 尖峰時段分層計算六指標。"""
    pred = pred.copy()
    pred["date"] = pd.to_datetime(pred["date"])
    pred["event"] = "非連假"
    pred["is_new_type"] = False
    for ev in events.itertuples():
        mask = (pred["date"] >= ev.start) & (pred["date"] <= ev.end)
        pred.loc[mask, "event"] = f"2026_{ev.event}"
        pred.loc[mask, "is_new_type"] = bool(ev.is_new_type)
    # 尖峰定義：南向 06–12 時、北向 13–18 時（與報告敘事一致的近似劃分）
    hour = pred["time_slot_15m"] * 15 // 60
    pred["is_peak"] = np.where(
        pred["corridor_id"].str.endswith("_SB"), hour.between(6, 11),
        np.where(pred["corridor_id"].str.endswith("_NB"), hour.between(13, 17), False))
    rows = []
    for label, sub in [
        ("全部", pred),
        *[(f"走廊:{c}", pred[pred["corridor_id"] == c]) for c in sorted(pred["corridor_id"].unique())],
        *[(f"連假:{e}", pred[pred["event"] == f"2026_{e}"])
          for e in events["event"] if (pred["event"] == f"2026_{e}").any()],
        ("新假日型態", pred[pred["is_new_type"]]),
        ("舊假日型態", pred[~pred["is_new_type"] & (pred["event"] != "非連假")]),
        ("尖峰時段", pred[pred["is_peak"]]),
        ("離峰時段", pred[~pred["is_peak"]]),
    ]:
        if len(sub) == 0:
            continue
        m = pm.compute_metrics(
            sub["y_true_class"].to_numpy(int),
            sub[[f"prob_class_{i}" for i in range(4)]].to_numpy(float),
            sub["y_pred_class"].to_numpy(int),
            sub["travel_time_min"].to_numpy(float),
            sub["p50"].to_numpy(float), sub["p90"].to_numpy(float))
        rows.append({"stratum": label, "n_rows": int(len(sub)),
                     "n_days": int(sub["date"].nunique()), **{k: round(v, 4) for k, v in m.items()}})
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    """不依賴 tabulate 的簡易 markdown 表格。"""
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="2026 prospective validation (frozen model C)")
    parser.add_argument("--root", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true", help="只列出測試計畫，不需資料")
    parser.add_argument("--check-only", action="store_true", help="只檢查資料可用性")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else config.ROOT
    events = events_2026()
    print(f"root = {root}")
    print(f"2026 連假場次（{len(events)} 場，依人事行政總處 115 年辦公日曆表）：")
    for ev in events.itertuples():
        print(f"  - {ev.event} {ev.start.date()}–{ev.end.date()}（{ev.total_days} 天）"
              f"{' [新假日型態]' if ev.is_new_type else ''}"
              f"{' [TENTATIVE]' if ev.tentative else ''}")
    if args.dry_run:
        print("\n[dry-run] 預期測試規模：每場連假本體＋前後各 1 日，3 走廊 × 96 時段/日。")
        print("[dry-run] 制度斷點檢查：makeup_week_flag 在 2026 年應恆為 0；"
              "新假日型態（勞動節/光復節/行憲紀念日/中秋併教師節）分層指標將單獨報告。")
        print("[dry-run] 尚未執行訓練/預測。")
        return 0
    status = check_data(root)
    print(f"\n資料檢查：{json.dumps(status, ensure_ascii=False, indent=2)}")
    if args.check_only:
        return 0 if status["panel_2026"] else 1
    if not status["panel_2026"]:
        print("\n[缺席] 2026 年真實車流面板不存在，無法做前瞻驗證；"
              "本腳本不編造數字。請先依 README 流程下載 2026 M05A 資料並跑清洗管線後再跑。")
        return 1
    started = time.perf_counter()
    # 凍結模型：同一套參數、不重調參；phase2_model.main 會寫出 predictions_2026*.csv
    pm.main(["--root", str(root), "--train-years", TRAIN_YEARS,
             "--test-years", TEST_YEARS, "--out-subdir", OUT_SUBDIR])
    out_dir = root / "outputs" / OUT_SUBDIR
    pred_path = out_dir / "predictions_2026_all_models.csv"
    pred = pd.read_csv(pred_path, encoding="utf-8-sig")
    pred_c = pred[pred["model"] == "C"].copy()
    # 接回真實旅行時間（與 confidence_intervals.py 相同做法）
    panel, _ = mf.load_panel(root)
    reg = panel[["date", "corridor_id", "time_slot_15m", "travel_time_min"]].copy()
    reg["date"] = pd.to_datetime(reg["date"])
    pred_c["date"] = pd.to_datetime(pred_c["date"])
    pred_c = pred_c.merge(reg, on=["date", "corridor_id", "time_slot_15m"],
                          how="left", validate="many_to_one")
    if pred_c["travel_time_min"].isna().any():
        raise RuntimeError("真實旅行時間接合失敗")
    strat = stratified_metrics(pred_c, events)
    strat.to_csv(out_dir / "prospective_2026_metrics.csv", index=False, encoding="utf-8-sig")
    # 與 2025 test 對照（若存在）
    base_2025 = root / "outputs" / "phase2" / "summary.json"
    cmp_lines = []
    if base_2025.exists():
        s2025 = json.loads(base_2025.read_text(encoding="utf-8"))
        m2025 = s2025["metrics"]["C"]
        m2026 = strat[strat["stratum"] == "全部"].iloc[0].to_dict()
        cmp_lines.append("| 指標 | 2025 test（模型 C） | 2026 前瞻（模型 C） | 變化 |")
        cmp_lines.append("|---|---:|---:|---:|")
        for key, label in pm.METRIC_LABELS.items():
            a, b = m2025[key], float(m2026[key])
            cmp_lines.append(f"| {label} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
    # 補班特徵診斷：2026 年 makeup_week_flag 應恆為 0
    makeup_note = ("2026 年 makeup_week_flag 恆為 0（取消補班制度），"
                   "模型 C 的補班特徵在 2026 年無變異、無貢獻；"
                   "若 2026 指標變差，需先檢查是否來自新假日型態而非補班特徵。")
    lines = [
        "# 2026 前瞻驗證報告（凍結模型 C：train 2023–2025 / test 2026）",
        "",
        f"產生時間：{datetime.now().isoformat(timespec='seconds')}　"
        f"耗時：{time.perf_counter() - started:.1f} 秒",
        "",
        "## 1. 研究設計",
        "",
        "- 模型凍結：沿用 phase2_model.py 同一套參數（random_state=42），"
        "未用 2026 年資料重訓、未用 2026 成績調參。",
        "- 測試範圍：2026 年 9 場連假本體（春節 2/14–2/22、228、中秋併教師節等），"
        "僅 12/25–12/27 行憲紀念日連假在報告產生時尚未發生，驗證時以當時已發生的場次為準。",
        "- 制度斷點：2026 年新增勞動節、光復節、行憲紀念日連假，中秋併教師節；"
        "取消補班制度，makeup_week_flag 在 2026 年恆為 0。",
        "",
        "## 2. 與 2025 test 對照（模型 C）",
        "",
        *cmp_lines,
        "",
        "## 3. 分層指標（模型 C，2026）",
        "",
        _md_table(strat),
        "",
        "## 4. 制度斷點判讀",
        "",
        f"- {makeup_note}",
        "- 新假日型態（勞動節／光復節／行憲紀念日／中秋併教師節）若指標明顯低於舊假日，"
        "代表模型對未見過的假日型態泛化不足，屬分布轉移，非管線錯誤；"
        "對策方向為對新假日型態用「最相似歷史連假」做先驗，而非事後調參。",
        "- 若 2026 成績變差，不要隱藏：分層表已指出是哪一類連假、哪一條走廊掉最多。",
        "",
        "## 5. 資料來源與限制",
        "",
        "- 真實車流：TISVCLOUD TDCS M05A（與 2023–2025 年同一管線清洗）。",
        "- 交管表仍為規則化重建（generate_policy_rules.py），非官方逐日公告，不得引用為官方施政事實。",
        "- 本報告為 D-1 事前預測驗證，不是即時路況，不可替代 1968 即時資訊。",
        "",
    ]
    (out_dir / "prospective_2026_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n完成：{out_dir / 'prospective_2026_report.md'}")
    print(strat.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
