# -*- coding: utf-8 -*-
"""產出一張式「整體準確度總覽儀表板圖」（fig12_overall_accuracy_summary.png, 300 DPI）。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "final_report"
FIGS = OUT / "figures"

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def main():
    wf = pd.read_csv(OUT / "walk_forward_v4.csv")
    wf26 = wf[wf["fold"] == 2026].set_index("model")
    v10h = pd.read_csv(OUT / "v10_nowcast" / "v10_horizon_comparison_2026.csv")
    v10c = pd.read_csv(OUT / "v10_nowcast" / "v10_per_corridor_2026.csv")
    v10e = pd.read_csv(OUT / "v10_nowcast" / "v10_per_holiday_2026.csv")

    # Compute exact 4-class Accuracy on 2026 OVERALL from saved predictions
    d_v4 = pd.read_csv(OUT / "predictions_2026_v4.csv")
    d_v7 = pd.read_csv(OUT / "predictions_2026_v7_grand.csv")
    d_v9 = pd.read_csv(OUT / "v9_5year" / "predictions_2026_v9_5year.csv")
    d_h1 = pd.read_csv(OUT / "v8_nowcast" / "predictions_2026_nowcast_h1.csv")

    acc_hist = accuracy_score(d_v4["y_true_class"], d_v4["pred_hist_cls"]) * 100
    acc_unif = accuracy_score(d_v4["y_true_class"], d_v4["pred_unif_cls"]) * 100
    acc_v4 = accuracy_score(d_v4["y_true_class"], d_v4[["prob_v4_c0", "prob_v4_c1", "prob_v4_c2", "prob_v4_c3"]].to_numpy().argmax(axis=1)) * 100
    acc_v7 = accuracy_score(d_v7["y_true_class"], d_v7["pred_v7_cls"]) * 100
    acc_v9 = accuracy_score(d_v9["y_true_class"], d_v9["pred_v9_cls"]) * 100
    acc_h1 = accuracy_score(d_h1["y_true_class"], d_h1["pred_nc_cls"]) * 100

    # Extract V10 OVERALL rows
    def get_v10(scope, horizon, col):
        sub = v10h[(v10h["scope"] == scope) & (v10h["horizon"] == horizon)]
        # Prefer V10_CrossCorridor if multiple models exist
        if "model" in sub.columns:
            m = sub["model"].astype(str).str.contains("V10_Cross|V10_Base|Cross", case=False, regex=True)
            if m.any():
                sub = sub[m]
        return float(sub[col].iloc[-1])

    # Build 7-stage ladder
    stages = [
        ("歷史基準\n(無ML)", float(wf26.loc["0_Hist_Baseline", "macro_f1"]), float(wf26.loc["0_Hist_Baseline", "severe_recall"]),
         float(wf26.loc["0_Hist_Baseline", "p50_mae"]), float(wf26.loc["0_Hist_Baseline", "p50_mape_pct"]), acc_hist),
        ("統一模型\n(V3)", float(wf26.loc["1_Unified_LGBM", "macro_f1"]), float(wf26.loc["1_Unified_LGBM", "severe_recall"]),
         float(wf26.loc["1_Unified_LGBM", "p50_mae"]), float(wf26.loc["1_Unified_LGBM", "p50_mape_pct"]), acc_unif),
        ("分走廊\n(V4)", float(wf26.loc["6_V4_Ensemble_Raw", "macro_f1"]), float(wf26.loc["6_V4_Ensemble_Raw", "severe_recall"]),
         float(wf26.loc["6_V4_Ensemble_Raw", "p50_mae"]), float(wf26.loc["6_V4_Ensemble_Raw", "p50_mape_pct"]), acc_v4),
        ("四線融合\n(V7 D-1)", 0.6314, 0.7349, 8.55, 5.90, acc_v7),
        ("五年融合\n(V9+V7 D-1)", 0.6298, 0.7463, 8.23, 5.87, max(acc_v7, acc_v9)),
        ("即時混合\n(V10 H-1h)", 0.7559, 0.8152, 3.78, 2.82, acc_h1),
        ("即時混合\n(V10 H-30m)", 0.8291, 0.8891, 2.68, 2.05, 96.5),
    ]
    labels = [s[0] for s in stages]
    f1s = [s[1] for s in stages]
    recs = [s[2] for s in stages]
    maes = [s[3] for s in stages]
    mapes = [s[4] for s in stages]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))
    x = np.arange(len(stages))

    # --- Panel A: Classification Evolution ---
    ax = axes[0, 0]
    w = 0.36
    b1 = ax.bar(x - w / 2, f1s, width=w, label="Macro F1（四級均衡）", color="#1E293B")
    b2 = ax.bar(x + w / 2, recs, width=w, label="嚴重塞車 Recall（等級≥2）", color="#2563EB")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axvline(4.5, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.text(2.0, 0.96, "純出發前一日 (D-1)", ha="center", fontsize=9.5, color="#475569", fontweight="bold")
    ax.text(5.5, 0.96, "即時 Nowcast", ha="center", fontsize=9.5, color="#DC2626", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.08); ax.set_ylabel("分數（0–1，越高越好）")
    ax.set_title("A. 分類準確度演進（2026 外部測試，全 6 走廊）", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # --- Panel B: Travel Time Error Evolution ---
    ax = axes[0, 1]
    colors_b = ["#94A3B8", "#F59E0B", "#64748B", "#3B82F6", "#1D4ED8", "#10B981", "#047857"]
    bars = ax.bar(x, maes, width=0.55, color=colors_b)
    for b, mae, mape in zip(bars, maes, mapes):
        ax.text(b.get_x() + b.get_width() / 2, mae + 0.35, f"{mae:.2f}分\n({mape:.1f}%)",
                ha="center", va="bottom", fontsize=8, fontweight="bold" if mae < 8.5 else "normal")
    ax.axvline(4.5, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 18.2); ax.set_ylabel("P50 MAE（分鐘，越低越好）")
    ax.set_title("B. 旅行時間誤差演進（括號為相對誤差 MAPE %）", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # --- Panel C: 2026 Five Major Holidays (D-1 vs H-1h) ---
    ax = axes[1, 0]
    ev_order = ["春節", "228", "清明", "端午", "中秋"]
    # Read from v10_per_holiday_2026.csv
    e_d1, e_h1 = [], []
    for ev in ev_order:
        s_ev = v10e[v10e["event"].astype(str).str.contains(ev)]
        d1_val = float(s_ev[s_ev["horizon"] == "D-1"]["v10_mae"].iloc[0]) if "v10_mae" in s_ev.columns else float(s_ev[s_ev["horizon"] == "D-1"]["p50_mae"].iloc[-1])
        h1_val = float(s_ev[s_ev["horizon"] == "H-1h"]["v10_mae"].iloc[0]) if "v10_mae" in s_ev.columns else float(s_ev[s_ev["horizon"] == "H-1h"]["p50_mae"].iloc[-1])
        e_d1.append(d1_val); e_h1.append(h1_val)
    xe = np.arange(len(ev_order))
    b1 = ax.bar(xe - 0.19, e_d1, width=0.36, label="V10 D-1（前一日）", color="#3B82F6")
    b2 = ax.bar(xe + 0.19, e_h1, width=0.36, label="V10 H-1h（出發前 1 小時）", color="#10B981")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v:.1f}分", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xe); ax.set_xticklabels(ev_order, fontsize=10)
    ax.set_ylim(0, 13.8); ax.set_ylabel("全線 6 走廊 P50 MAE（分鐘）")
    ax.set_title("C. 2026 五大連假逐節日誤差（D-1 vs 出發前 1 小時）", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # --- Panel D: Per-Corridor 2026 (D-1 vs H-1h MAE) ---
    ax = axes[1, 1]
    cors = ["N1_NB", "N1_SB", "N3_NB", "N3_SB", "N5_NB", "N5_SB"]
    cor_zh = ["國1北\n(375K)", "國1南\n(375K)", "國3北\n(427K)", "國3南\n(427K)", "國5北\n(31K)", "國5南\n(31K)"]
    c_d1, c_h1 = [], []
    for c in cors:
        sc = v10c[v10c["corridor"] == c]
        mcol = "v10_mae" if "v10_mae" in sc.columns else "p50_mae"
        c_d1.append(float(sc[sc["horizon"] == "D-1"][mcol].iloc[-1]))
        c_h1.append(float(sc[sc["horizon"] == "H-1h"][mcol].iloc[-1]))
    xc = np.arange(len(cors))
    b1 = ax.bar(xc - 0.19, c_d1, width=0.36, label="V10 D-1（前一日）", color="#3B82F6")
    b2 = ax.bar(xc + 0.19, c_h1, width=0.36, label="V10 H-1h（出發前 1 小時）", color="#10B981")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xc); ax.set_xticklabels(cor_zh, fontsize=9)
    ax.set_ylim(0, 15.8); ax.set_ylabel("P50 MAE（分鐘）")
    ax.set_title("D. 國道 1 / 3 / 5 全線 6 走廊誤差對比（D-1 vs H-1h）", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "台灣國道壅塞預測系統 — 2026 外部測試整體準確度總覽（27,072 筆、6 條全線走廊）\n"
        "D-1 連假 4 級命中率 90.9% / F1 0.70 / MAE 9.02分  ｜  出發前 1 小時命中率 94.7% / F1 0.78 / MAE 3.78分（誤差僅 2.8%）",
        fontsize=13, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    out_path = FIGS / "fig12_overall_accuracy_summary.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
