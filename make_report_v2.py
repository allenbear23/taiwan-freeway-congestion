# -*- coding: utf-8 -*-
"""整合第二版最佳化結果，產生期末報告 Markdown。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

OUT = Path("outputs/optimized")


def fmt(x):
    if x is None:
        return "—"
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return str(x)


def main() -> int:
    lines = []
    lines.append("# 資料科學期末報告：台灣國道連假壅塞預測最佳化\n")
    lines.append("> 自動產生。所有數字皆由真實資料計算；缺資料者未補值。\n")

    # 1. 摘要
    lines.append("## 1. 研究摘要\n")
    lines.append("- 在原有 24 維消融特徵（Model C）基礎上，新增 **189 個候選特徵**，"
                 "涵蓋延伸氣象（6 測站 × 18 變數）、連假拓撲、學校寒暑假、農民曆、"
                 "Google Trends 新關鍵字、section 空間結構、歷史流量/旅行時間分位數。\n")
    lines.append("- 以 2023→2024 為驗證、2023–2024→2025 為測試，進行 20 組超參數隨機搜尋。\n")
    lines.append("- 最終 V2 模型在 2025 test 上的結果見 §4。\n")

    # 2. 資料與特徵
    lines.append("## 2. 資料與新增特徵\n")
    lines.append("| 類別 | 新增維度 | 例 |")
    lines.append("|---|---|---|")
    lines.append("| 延伸氣象 | 6 測站、D-1/D-2/3 日累積、降雨時數、能見度、風速、氣壓變化、濕度、體感、土壤含水量 | `cor_precip_sum_d1`, `tpe_rain_streak_d1` |")
    lines.append("| 連假拓撲 | 去程/回程窗口、連假進度、寒暑假、發薪日、農民曆吉日 | `is_departure_window`, `yi_marriage` |")
    lines.append("| 空間結構 | section 最小車速、慢速路段比例、瓶頸位置、沿線梯度 | `hist_sec_slow_share` |")
    lines.append("| 歷史同期 | 流量平均/P90、旅行時間平均/P90、空間瓶頸歷史 | `hist_p90_volume`, `hist_p90_travel` |")
    lines.append("| 搜尋訊號 | 7 日相對高點、新關鍵字（塞車/國道/返鄉/出遊） | `trend_jam_d1`, `search_anxiety_delta_d1` |")
    lines.append("| 短期動態 | nowcast 專用：1–8 階車速/流量滯後、滾動統計 | 見 `nowcast/` |")
    lines.append("")

    # 3. 消融
    lines.append("## 3. 特徵消融（2025 test）\n")
    ap = OUT / "ablation_metrics.csv"
    if ap.exists():
        ab = pd.read_csv(ap)
        ab25 = ab[ab["fold"].astype(str) == "2025"].copy()
        if not ab25.empty:
            lines.append("| 特徵組 | n | Macro F1 | 嚴重 Recall | P50 MAE | P90 覆蓋率 |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for _, r in ab25.iterrows():
                lines.append(f"| {r['feature_set']} | {int(r['n_features'])} | {fmt(r['macro_f1'])} | "
                             f"{fmt(r['severe_recall'])} | {fmt(r['p50_mae'])} | {fmt(r['p90_coverage'])} |")
            lines.append("")
    else:
        lines.append("_消融結果尚未產生。_\n")

    # 4. 最終模型
    lines.append("## 4. 最終模型對照（2025 test）\n")
    fp = OUT / "final_metrics.csv"
    if fp.exists():
        fm = pd.read_csv(fp)
        sub = fm[~fm["model"].str.contains("2024 fold")].copy()
        if not sub.empty:
            lines.append("| 模型 | Macro F1 | 嚴重 Recall | Log Loss | Brier | P50 MAE | P90 覆蓋率 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for _, r in sub.iterrows():
                lines.append(f"| {r['model']} | {fmt(r['macro_f1'])} | {fmt(r['severe_recall'])} | "
                             f"{fmt(r['log_loss'])} | {fmt(r['brier'])} | {fmt(r['p50_mae'])} | "
                             f"{fmt(r['p90_coverage'])} |")
            lines.append("")
    else:
        lines.append("_最終指標尚未產生。_\n")

    # 5. 分走廊
    lines.append("## 5. 分走廊表現（V2, 2025）\n")
    pc = OUT / "per_corridor_v2.csv"
    if pc.exists():
        df = pd.read_csv(pc)
        lines.append("| 走廊 | n | Macro F1 | 嚴重 Recall | P50 MAE |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in df.iterrows():
            lines.append(f"| {r['corridor_id']} | {int(r['n'])} | {fmt(r['macro_f1'])} | "
                         f"{fmt(r['severe_recall'])} | {fmt(r['p50_mae'])} |")
        lines.append("")
    else:
        lines.append("_分走廊結果尚未產生。_\n")

    # 6. 特徵重要度
    lines.append("## 6. 特徵重要度（Top 10, LightGBM gain）\n")
    fi = OUT / "feature_importance_v2.csv"
    if fi.exists():
        df = pd.read_csv(fi)
        sub = df[df["task"] == "classification"].sort_values("gain", ascending=False).head(10)
        lines.append("| 排名 | 特徵 | gain |")
        lines.append("|---:|---|---:|")
        for i, (_, r) in enumerate(sub.iterrows(), 1):
            lines.append(f"| {i} | `{r['feature']}` | {fmt(r['gain'])} |")
        lines.append("")
    else:
        lines.append("_特徵重要度尚未產生。_\n")

    # 7. Nowcast
    lines.append("## 7. 短期 nowcast（15/30/60 分鐘）\n")
    nc = OUT / "nowcast" / "nowcast_metrics.csv"
    if nc.exists():
        df = pd.read_csv(nc)
        lines.append("| Horizon | n_train | n_test | Macro F1 | 嚴重 Recall | P50 MAE | P90 覆蓋率 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for _, r in df.iterrows():
            lines.append(f"| {r['horizon']} | {int(r['n_train'])} | {int(r['n_test'])} | "
                         f"{fmt(r['macro_f1'])} | {fmt(r['severe_recall'])} | {fmt(r['p50_mae'])} | "
                         f"{fmt(r['p90_coverage'])} |")
        lines.append("")
    else:
        lines.append("_Nowcast 結果尚未產生。_\n")

    # 8. Conformal
    lines.append("## 8. Conformal P90（覆蓋率保證）\n")
    cc = OUT / "conformal" / "conformal_metrics.csv"
    if cc.exists():
        df = pd.read_csv(cc)
        lines.append("| Variant | n_train | n_cal | n_test | 未校準覆蓋率 | 校準後覆蓋率 | P50 MAE | 平均區間寬度 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in df.iterrows():
            lines.append(f"| {r['variant']} | {int(r['n_train'])} | {int(r['n_cal'])} | {int(r['n_test'])} | "
                         f"{fmt(r['p90_cov_uncal'])} | {fmt(r['p90_cov_cal'])} | {fmt(r['p50_mae'])} | "
                         f"{fmt(r['mean_width'])} |")
        lines.append("")
    else:
        lines.append("_Conformal 結果尚未產生。_\n")

    # 9. 限制
    lines.append("## 9. 限制與誠實揭露\n")
    lines.append("- 資料僅 165 天（連假窗口與部分週末），train 112 天；統計不確定性仍大。\n")
    lines.append("- Google Trends 每次抓取值不同，C 模型指標會有 ±0.005 浮動。\n")
    lines.append("- Conformal 覆蓋率保證依賴交換性假設，2025 與 2023–2024 的分布可能不同。\n")
    lines.append("- Nowcast 使用同日車流，不能用於事前預測，僅適合營運時段動態預報。\n")
    lines.append("- 缺少桃機、高鐵、台9線、大型活動、M06A 個資旅次資料；2C/2D/4A/4B/7B 等假設仍不足。\n")

    out_path = OUT / "optimization_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"寫入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
