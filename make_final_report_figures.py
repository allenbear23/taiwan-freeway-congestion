# -*- coding: utf-8 -*-
"""產出高中資料科學期末報告所需之 7 張高解析度（300 DPI）繁體中文圖表。

輸出目錄：outputs/final_report/figures/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "final_report"
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Font setup for Traditional Chinese on macOS
plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

PALETTE = {
    "hist": "#94A3B8",
    "unif": "#F59E0B",
    "lgb": "#3B82F6",
    "cb": "#10B981",
    "xgb": "#8B5CF6",
    "ord": "#EC4899",
    "v4": "#0F172A",
    "accent": "#DC2626",
    "band": "#93C5FD",
}

FEAT_ZH = {
    "hour_sin": "小時正弦 (hour_sin)",
    "slot_sin": "15分時段正弦 (slot_sin)",
    "slot_cos": "15分時段餘弦 (slot_cos)",
    "hour_cos": "小時餘弦 (hour_cos)",
    "hist_mean_level": "歷史同期平均壅塞等級",
    "hist_mean_speed": "歷史同期平均車速",
    "hist_severe_rate": "歷史同期嚴重壅塞率",
    "holiday_progress": "連假進度比例",
    "weekday": "星期幾",
    "leave_leverage": "請假槓桿（連假擴張力）",
    "days_to_event_end": "距連假結束天數",
    "days_to_event_start": "距連假開始天數",
    "day_of_year_cos": "年內週期餘弦",
    "day_of_year_sin": "年內週期正弦",
    "event_day_index": "連假第幾天",
    "is_holiday_period": "是否為連假期間",
    "tpe_precip_d1": "台北前一日雨量",
    "ylp_precip_d1": "宜蘭前一日雨量",
    "precip_scissors_d1": "北宜雨量剪刀差 (D-1)",
    "temp_diff_d1": "北宜溫差 (D-1)",
    "hist_mean_heavy_share": "歷史重車佔比",
    "week_of_year": "年度第幾週",
    "is_weekend": "是否為週末",
    "is_day_off_det": "是否為放假日（確定性）",
    "event_total_days": "連假總天數",
    "is_return_window": "是否為收假視窗",
    "is_departure_window": "是否為出遊視窗",
}


def zh_feat(f: str) -> str:
    return FEAT_ZH.get(f, f)


def fig1_walk_forward():
    df = pd.read_csv(OUT / "walk_forward_v4.csv")
    models = [
        ("0_Hist_Baseline", "歷史基準", PALETTE["hist"]),
        ("1_Unified_LGBM", "統一 LGBM", PALETTE["unif"]),
        ("2_PerCorr_LGBM", "分走廊 LGBM", PALETTE["lgb"]),
        ("3_PerCorr_CatBoost", "分走廊 CatBoost", PALETTE["cb"]),
        ("4_PerCorr_XGBoost", "分走廊 XGBoost", PALETTE["xgb"]),
        ("5_PerCorr_Ordinal", "分走廊 序數分類", PALETTE["ord"]),
        ("6_V4_Ensemble_Raw", "V4 多家族整合", PALETTE["v4"]),
    ]
    folds = [2024, 2025, 2026]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(folds))
    w = 0.11

    for ax, col, title, ylabel in (
        (axes[0], "macro_f1", "三年時序驗證：分類 Macro F1（越高越好）", "Macro F1"),
        (axes[1], "p50_mae", "三年時序驗證：旅行時間 P50 MAE（越低越好）", "P50 MAE（分鐘）"),
    ):
        for i, (mkey, mlabel, color) in enumerate(models):
            vals = [float(df[(df["fold"] == fd) & (df["model"] == mkey)][col].iloc[0]) for fd in folds]
            offset = (i - (len(models) - 1) / 2) * w
            bars = ax.bar(x + offset, vals, width=w * 0.92, label=mlabel, color=color, edgecolor="white", linewidth=0.5)
            if mkey in ("0_Hist_Baseline", "1_Unified_LGBM", "6_V4_Ensemble_Raw"):
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + (0.008 if col == "macro_f1" else 0.2),
                            f"{v:.3f}" if col == "macro_f1" else f"{v:.1f}",
                            ha="center", va="bottom", fontsize=7.5, fontweight="bold" if mkey == "6_V4_Ensemble_Raw" else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Fold {fd}\n({'歷史' if fd==2024 else ('驗證' if fd==2025 else '前瞻測試')})" for fd in folds], fontsize=10)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylim(0.35, 0.68)
    axes[1].set_ylim(0, 18.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("圖 1：三年 Walk-Forward 時序驗證之模型演進比較（6 條全線走廊）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.05, 1, 0.98])
    fig.savefig(FIGS / "fig1_walk_forward_progression.png", bbox_inches="tight")
    plt.close(fig)


def fig2_bootstrap_ci():
    ci = pd.read_csv(OUT / "bootstrap_ci_v4.csv")
    win = pd.read_csv(OUT / "bootstrap_winrates_v4.csv")
    ci26 = ci[ci["fold"] == 2026]
    win26 = win[(win["fold"] == 2026) & (win["comparison"] == "v4_vs_unif")].set_index("metric")

    metrics = [
        ("macro_f1", "Macro F1"),
        ("severe_recall", "嚴重壅塞 Recall"),
        ("severe_precision", "嚴重壅塞 Precision"),
        ("p50_mae", "P50 MAE（分鐘）"),
        ("p50_mape", "P50 MAPE（%）"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(15, 4.3))
    m_order = [("hist", "歷史基準", PALETTE["hist"]), ("unif", "統一 LGBM", PALETTE["unif"]), ("v4", "V4 整合", PALETTE["v4"])]

    for ax, (mcol, mtitle) in zip(axes, metrics):
        for idx, (mkey, mlabel, col) in enumerate(m_order):
            row = ci26[(ci26["model"] == mkey) & (ci26["metric"] == mcol)].iloc[0]
            mean, lo, hi = row["mean"], row["ci_low"], row["ci_high"]
            ax.errorbar(idx, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=col,
                        capsize=5, markersize=7, linewidth=2)
            ax.text(idx, hi + (hi - lo) * 0.18 + (0.01 if mean < 1 else 0.35),
                    f"{mean:.3f}" if mean < 1 else f"{mean:.2f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold" if mkey == "v4" else "normal")
        wr = win26.loc[mcol, "win_rate_pct"]
        ax.set_title(f"{mtitle}\n(V4 勝統一率 {wr:.1f}%)", fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["歷史", "統一", "V4"], fontsize=9)
        ax.set_xlim(-0.5, 2.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("圖 2：2026 外部測試集 2,000 次日區塊 Bootstrap 95% 信賴區間與勝率檢定", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_bootstrap_ci_2026.png", bbox_inches="tight")
    plt.close(fig)


def fig3_ablation():
    df = pd.read_csv(OUT / "v4_ablation_fe_reg.csv")
    fe = df.iloc[:3].copy()
    rg = df.iloc[2:].copy()  # log1p, raw, residual, log_ratio

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    # Left: Feature Set Ablation
    labels_fe = ["F1: 精簡有效特徵\n(57 欄)", "F2: +SPATIAL\n(67 欄)", "F3: +SPATIAL+交互\n(82 欄)"]
    x = np.arange(len(fe))
    b1 = axes[0].bar(x - 0.18, fe["macro_f1"], width=0.34, label="Macro F1", color=PALETTE["lgb"])
    b2 = axes[0].bar(x + 0.18, fe["severe_recall"], width=0.34, label="Severe Recall", color=PALETTE["cb"])
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_fe, fontsize=9.5)
    axes[0].set_ylim(0.50, 0.72)
    axes[0].set_title("特徵工程消融（2025 驗證集）\n過多共線歷史特徵反致 F1 下降", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Regression Target Transform
    rg_names = {"log1p": "log1p(y)\n對數轉換", "log_ratio": "log(y/hist)\n對數比值",
                "residual": "y - hist\n殘差目標", "raw": "raw y\n原始分鐘"}
    rg = rg.sort_values("p50_mape_pct")
    x2 = np.arange(len(rg))
    colors = [PALETTE["v4"] if r == "log1p" else PALETTE["hist"] for r in rg["reg_mode"]]
    bars = axes[1].bar(x2, rg["p50_mape_pct"], width=0.52, color=colors)
    for b, (_, row) in zip(bars, rg.iterrows()):
        axes[1].text(b.get_x() + b.get_width() / 2, row["p50_mape_pct"] + 0.08,
                     f"{row['p50_mape_pct']:.2f}%\n(MAE {row['p50_mae']:.2f}分)",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold" if row["reg_mode"] == "log1p" else "normal")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([rg_names[m] for m in rg["reg_mode"]], fontsize=9.5)
    axes[1].set_ylim(6.0, 7.8)
    axes[1].set_ylabel("P50 MAPE（%）")
    axes[1].set_title("旅行時間迴歸目標轉換比較（2025 驗證集）\nlog1p 穩定右偏尖峰，MAPE 最低", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("圖 3：V4 特徵消融與迴歸目標函數轉換實驗結果", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_ablation_fe_reg.png", bbox_inches="tight")
    plt.close(fig)


def fig4_shap():
    df = pd.read_csv(OUT / "shap_importance_v4.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    for ax, cor, title, color in (
        (axes[0], "N5_NB", "國5 北向 (N5_NB) — 雪隧收假瓶頸\n時段節律 + 連假進度主導", PALETTE["accent"]),
        (axes[1], "N1_SB", "國1 南向 (N1_SB) — 西部長途幹道\n歷史車速 + 請假槓桿主導", PALETTE["lgb"]),
    ):
        sub = df[df["corridor"] == cor].sort_values("shap_clf_mean_abs", ascending=False).head(10).iloc[::-1]
        y = np.arange(len(sub))
        bars = ax.barh(y, sub["shap_clf_mean_abs"], color=color, alpha=0.88)
        ax.set_yticks(y)
        ax.set_yticklabels([zh_feat(f) for f in sub["feature"]], fontsize=9.5)
        ax.set_xlabel("平均絕對 SHAP 值（對分類 Log-Odds 影響）", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for b, v in zip(bars, sub["shap_clf_mean_abs"]):
            ax.text(v + sub["shap_clf_mean_abs"].max() * 0.015, b.get_y() + b.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=8.5)
        ax.set_xlim(0, sub["shap_clf_mean_abs"].max() * 1.18)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("圖 4：TreeSHAP 特徵歸因對比 — 不同走廊壅塞機制截然不同（分走廊建模的物理依據）", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_shap_corridors.png", bbox_inches="tight")
    plt.close(fig)


def fig5_confusion_and_calib():
    df26 = pd.read_csv(OUT / "predictions_2026_v4.csv")
    cm = pd.read_csv(OUT / "confusion_matrix_2026_n5.csv", index_col=0).to_numpy()
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    # 1. Confusion Matrix (N5 2026)
    im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    lbls = ["0:順暢", "1:略塞", "2:中重", "3:嚴重"]
    axes[0].set_xticks(range(4)); axes[0].set_yticks(range(4))
    axes[0].set_xticklabels(lbls, fontsize=9); axes[0].set_yticklabels(lbls, fontsize=9)
    axes[0].set_xlabel("預測等級"); axes[0].set_ylabel("實際等級")
    axes[0].set_title("國5 2026 混淆矩陣（列歸一化）", fontsize=11, fontweight="bold")
    for i in range(4):
        for j in range(4):
            txt_col = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
            axes[0].text(j, i, f"{cm_norm[i,j]*100:.1f}%\n({cm[i,j]})", ha="center", va="center", fontsize=8, color=txt_col)

    # 2. Reliability Diagram (2026 overall)
    probs = df26[["prob_v4_c0", "prob_v4_c1", "prob_v4_c2", "prob_v4_c3"]].to_numpy()
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == df26["y_true_class"].to_numpy()).astype(float)
    bins = np.linspace(0.25, 1.0, 9)
    bx, by = [], []
    for i in range(len(bins) - 1):
        m = (conf >= bins[i]) & (conf < bins[i + 1] if i < len(bins) - 2 else conf <= bins[i + 1])
        if m.sum() >= 20:
            bx.append(conf[m].mean())
            by.append(correct[m].mean())
    axes[1].plot([0.25, 1.0], [0.25, 1.0], "--", color="#94A3B8", label="完美校準線")
    axes[1].plot(bx, by, "-o", color=PALETTE["v4"], linewidth=2, markersize=6, label="V4 溫度校準 (ECE=0.016)")
    axes[1].set_xlabel("模型最高預測信心度")
    axes[1].set_ylabel("實測命中率")
    axes[1].set_title("2026 機率校準可靠性圖", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].grid(linestyle="--", alpha=0.35)

    # 3. CQR P90 Coverage by Corridor (2026)
    cors = sorted(df26["corridor_id"].unique())
    covs = [float((df26.loc[df26["corridor_id"] == c, "y_true_tt"] <= df26.loc[df26["corridor_id"] == c, "p90_v4"]).mean()) for c in cors]
    bars = axes[2].bar(cors, covs, color=PALETTE["cb"], alpha=0.85, width=0.55)
    axes[2].axhline(0.90, color=PALETTE["accent"], linestyle="--", linewidth=1.6, label="目標覆蓋率 90%")
    for b, v in zip(bars, covs):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[2].set_ylim(0.75, 1.02)
    axes[2].set_ylabel("實測 P90 覆蓋率")
    axes[2].set_title("2026 各走廊 CQR P90 覆蓋率", fontsize=11, fontweight="bold")
    axes[2].legend(frameon=False, loc="lower right")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("圖 5：2026 外部驗證之混淆矩陣、機率校準與 Conformal P90 區間覆蓋率", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_confusion_and_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig6_2026_holidays():
    df = pd.read_csv(OUT / "holiday_cases_2026_v4.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    x = np.arange(len(df))
    w = 0.25

    b1 = axes[0].bar(x - w, df["macro_f1_all"], width=w, label="Macro F1", color=PALETTE["v4"])
    b2 = axes[0].bar(x, df["severe_recall"], width=w, label="Severe Recall", color=PALETTE["lgb"])
    b3 = axes[0].bar(x + w, df["severe_precision"], width=w, label="Severe Precision", color=PALETTE["cb"])
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{r['event']}\n({r['days']}天)" for _, r in df.iterrows()], fontsize=9.5)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title("2026 五大連假：分類指標拆解", fontsize=11.5, fontweight="bold")
    axes[0].legend(frameon=False, loc="upper left", ncol=3, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right: N5 MAE + P90 coverage
    ax2 = axes[1]
    bars = ax2.bar(x - 0.16, df["n5_p50_mae"], width=0.32, label="國5 P50 MAE（分鐘）", color=PALETTE["unif"])
    for b, v in zip(bars, df["n5_p50_mae"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}分", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylabel("國5 P50 MAE（分鐘）", color="#B45309")
    ax2.set_ylim(0, 6.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r['event']}\n({r['days']}天)" for _, r in df.iterrows()], fontsize=9.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x + 0.16, df["p90_cov_all"] * 100, "-o", color=PALETTE["accent"], linewidth=2, markersize=6, label="全走廊 P90 覆蓋率 (%)")
    ax2_r.axhline(90, color=PALETTE["accent"], linestyle="--", alpha=0.5)
    for xi, v in zip(x + 0.16, df["p90_cov_all"] * 100):
        ax2_r.text(xi, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, color=PALETTE["accent"])
    ax2_r.set_ylabel("P90 覆蓋率（%）", color=PALETTE["accent"])
    ax2_r.set_ylim(70, 106)
    ax2.set_title("2026 五大連假：國5 旅行時間誤差與 P90 覆蓋率", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("圖 6：2026 外部測試集五大連假逐節日實證表現", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_2026_holidays_overview.png", bbox_inches="tight")
    plt.close(fig)


def fig7_cny_case_study():
    df26 = pd.read_csv(OUT / "predictions_2026_v4.csv")
    cny = df26[(df26["corridor_id"] == "N5_NB") & (df26["ev_春節"] == 1)].copy()
    cny = cny.sort_values(["date", "time_slot_15m"]).reset_index(drop=True)
    # Focus on peak return days (days 5..10 of CNY window) for crisp visibility
    dates = sorted(cny["date"].unique())
    focus_dates = dates[4:10] if len(dates) >= 10 else dates
    sub = cny[cny["date"].isin(focus_dates)].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    t = np.arange(len(sub))
    ax.fill_between(t, sub["p50_v4"], sub["p90_v4"], color=PALETTE["band"], alpha=0.45, label="V4 P50–P90 Conformal 風險區間")
    ax.plot(t, sub["p50_v4"], color=PALETTE["lgb"], linewidth=1.6, label="V4 P50 事前預測（出發前一日）")
    ax.plot(t, sub["y_true_tt"], color=PALETTE["v4"], linewidth=1.4, alpha=0.9, label="高公局實際旅行時間")

    # Day boundaries
    tick_pos, tick_lbl = [], []
    for d in focus_dates:
        idx0 = sub.index[sub["date"] == d][0]
        ax.axvline(idx0, color="#CBD5E1", linestyle=":", linewidth=1)
        tick_pos.append(idx0 + 48)
        tick_lbl.append(d[5:])

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, fontsize=9.5)
    ax.set_ylabel("國5 北向旅行時間（分鐘）", fontsize=10)
    ax.set_xlabel("2026 春節連假收假尖峰日期（每格 15 分鐘）", fontsize=10)
    ax.set_title("圖 7：2026 春節國5北向 (N5_NB) 收假尖峰個案 — 實際值 vs V4 事前預測與 P90 區間", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGS / "fig7_2026_cny_case_study.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig1_walk_forward()
    fig2_bootstrap_ci()
    fig3_ablation()
    fig4_shap()
    fig5_confusion_and_calib()
    fig6_2026_holidays()
    fig7_cny_case_study()
    print("Generated 7 figures in", FIGS)
    for p in sorted(FIGS.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
