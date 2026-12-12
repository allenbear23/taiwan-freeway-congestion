# -*- coding: utf-8 -*-
"""一鍵產出極簡版 Simple V1 之 5 張高解析度（300 DPI）繁體中文圖表。"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simple_pipeline.features import FEATURE_ZH  # noqa: E402

OUT = ROOT / "outputs" / "simple_v1"
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def sfig1_simple_vs_complex(mc: pd.DataFrame, ms: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Corridor D-1 MAE comparison
    ax = axes[0]
    slices = ["OVERALL", "HOLIDAY", "清明", "中秋", "2026-02-22 初六 N5_NB"]
    lbls = ["全體 6 走廊", "連假整體", "清明連假", "中秋連假", "春節初六\n(國5北)"]
    v11_vals, sim_vals, h1_vals = [], [], []
    for s in slices:
        row = mc[mc["slice"].astype(str).str.contains(s.split()[0], regex=False)].iloc[0]
        v11_vals.append(float(row["v11_d1_mae"]))
        sim_vals.append(float(row["simple_d1_mae"]))
        h1_vals.append(float(row["simple_h1_mae"]))
    x = np.arange(len(slices))
    w = 0.26
    b1 = ax.bar(x - w, v11_vals, width=w, label="複雜研究版 V11 (100欄/4家族)", color="#94A3B8")
    b2 = ax.bar(x, sim_vals, width=w, label="純原因 D-1 (17欄/0歷史/單LGB)", color="#2563EB")
    b3 = ax.bar(x + w, h1_vals, width=w, label="純原因 H-1h (20行Ridge)", color="#10B981")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=9)
    ax.set_ylim(0, 13.0); ax.set_ylabel("旅行時間 MAE（分鐘，越低越好）")
    ax.set_title("A. 走廊級：純原因極簡版全面反超複雜研究版", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Section-level 314 sections Speed MAE
    ax2 = axes[1]
    sc_lbls = ["全線 314 路段\n(整體)", "全線 314 路段\n(連假期間)"]
    old_s, v12_s, sim_s = [], [], []
    for sc in ("ALL_314_SECTIONS_OVERALL", "ALL_314_SECTIONS_HOLIDAY"):
        sub = ms[ms["scope"] == sc]
        old_s.append(float(sub[sub["model"] == "Old_Section_Model"]["spd_mae_kmh"].iloc[0]))
        v12_s.append(float(sub[sub["model"] == "V12_Section+FF30d"]["spd_mae_kmh"].iloc[0]))
        sim_m = sub[sub["model"].isin(["Simple_LogRatio+FF30d", "Simple_LGBM+FF30d"])]
        sim_s.append(float(sim_m["spd_mae_kmh"].iloc[0]))
    x2 = np.arange(2)
    b1 = ax2.bar(x2 - 0.24, old_s, width=0.22, label="舊版路段模型", color="#CBD5E1")
    b2 = ax2.bar(x2, v12_s, width=0.22, label="複雜版 V12 (76欄/含歷史)", color="#94A3B8")
    b3 = ax2.bar(x2 + 0.24, sim_s, width=0.22, label="純原因對數倍率 (22欄/0歷史)", color="#2563EB")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x2); ax2.set_xticklabels(sc_lbls, fontsize=9.5)
    ax2.set_ylim(0, 7.2); ax2.set_ylabel("路段車速 MAE（km/h，越低越好）")
    ax2.set_title("B. 全線 314 路段：純原因對數倍率全面反超 V12", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("圖 1：最簡純原因架構（0 歷史特徵）vs 複雜研究版 — 結構最簡，2026 實測準度全面反超", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "sfig1_simple_vs_complex.png", bbox_inches="tight")
    plt.close(fig)


def sfig2_clean_weights(fw: pd.DataFrame):
    # Separate group summary vs feature rows
    if "level" in fw.columns:
        grp = fw[fw["level"] == "group"].copy()
        feat = fw[fw["level"] == "feature"].copy()
        g_name_col, g_val_col = "name", "gain_pct"
        f_name_col, f_val_col = "name", "gain_pct"
    else:
        feat = fw.copy()
        g_name_col = "group"
        f_name_col = "feature"
        f_val_col = [c for c in fw.columns if "pct" in c or "gain" in c][0]
        grp = feat.groupby("group", as_index=False)[f_val_col].sum().rename(columns={"group": "name", f_val_col: "gain_pct"})
        g_name_col, g_val_col = "name", "gain_pct"

    grp = grp.sort_values(g_val_col, ascending=True)
    all_feat = feat.sort_values(f_val_col, ascending=True)

    grp_color_map = {
        "當日時段（幾點幾分）": "#1E293B",
        "星期與月份日曆": "#F59E0B",
        "放假預期心理": "#10B981",
        "連假類別與農曆日序": "#8B5CF6",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.4), gridspec_kw={"width_ratios": [0.95, 1.35]})
    bars1 = axes[0].barh(
        grp[g_name_col], grp[g_val_col],
        color=[grp_color_map.get(g, "#64748B") for g in grp[g_name_col]], alpha=0.92, height=0.55,
    )
    for b, v in zip(bars1, grp[g_val_col]):
        axes[0].text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=10, fontweight="bold")
    axes[0].set_xlim(0, grp[g_val_col].max() * 1.2)
    axes[0].set_xlabel("模型權重佔比（%，總和 100%）")
    axes[0].set_title("A. 四大類純原因權重總覽（0 歷史特徵）", fontsize=11.5, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    f_colors = [grp_color_map.get(g, "#2563EB") for g in all_feat["group"]]
    bars2 = axes[1].barh(
        [FEATURE_ZH.get(f, f) for f in all_feat[f_name_col]],
        all_feat[f_val_col], color=f_colors, alpha=0.90, height=0.72,
    )
    for b, v in zip(bars2, all_feat[f_val_col]):
        axes[1].text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, all_feat[f_val_col].max() * 1.18)
    axes[1].set_xlabel("單一特徵權重佔比（%，顏色對應左圖類別）")
    axes[1].set_title(f"B. 全部 {len(all_feat)} 項純原因特徵明細（零歷史、零重複）", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(f"圖 2：最終極簡模型（{len(all_feat)} 欄純原因特徵、0 歷史旅行時間）完整權重分佈", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGS / "sfig2_clean_feature_weights.png", bbox_inches="tight")
    plt.close(fig)


def sfig3_holidays(mc: pd.DataFrame):
    evs = ["春節", "228", "清明", "端午", "中秋"]
    d1_m, h1_m, cov_m = [], [], []
    for ev in evs:
        r = mc[mc["slice"].astype(str) == ev].iloc[0]
        d1_m.append(float(r["simple_d1_mae"]))
        h1_m.append(float(r["simple_h1_mae"]))
        cov_m.append(float(r["simple_d1_p90_cov_pct"]))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    x = np.arange(len(evs))
    b1 = axes[0].bar(x - 0.19, d1_m, width=0.36, label="Simple D-1（前一日）", color="#2563EB")
    b2 = axes[0].bar(x + 0.19, h1_m, width=0.36, label="Simple H-1h（出發前 1 小時）", color="#10B981")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}分", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(evs, fontsize=10)
    axes[0].set_ylim(0, 12.2); axes[0].set_ylabel("全線 6 走廊 MAE（分鐘）")
    axes[0].set_title("A. 2026 五大連假誤差（D-1 vs H-1h）", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    bars = axes[1].bar(x, cov_m, width=0.5, color="#0F172A", alpha=0.85)
    axes[1].axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.5, label="目標覆蓋率 90%")
    for b, v in zip(bars, cov_m):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels(evs, fontsize=10)
    axes[1].set_ylim(75, 108); axes[1].set_ylabel("D-1 P90 風險區間涵蓋率（%）")
    axes[1].set_title("B. 2026 五大連假 P90 最壞情境涵蓋率", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("圖 3：極簡版 Simple V1 於 2026 五大連假實測表現", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "sfig3_2026_holidays_d1_vs_h1.png", bbox_inches="tight")
    plt.close(fig)


def sfig4_cny_curve(pred: pd.DataFrame):
    c = pred[(pred["corridor_id"] == "N5_NB") & (pred["event_code"] == 1)].sort_values(["date", "time_slot_15m"]).reset_index(drop=True)
    dates = sorted(c["date"].unique())[4:10]
    sub = c[c["date"].isin(dates)].reset_index(drop=True)
    mae_d1 = float(np.mean(np.abs(sub["y_true_tt"] - sub["p50_d1"])))
    mae_h1 = float(np.mean(np.abs(sub["y_true_tt"] - sub["p50_h1"])))
    m22 = sub["date"] == dates[-1]
    mae22 = float(np.mean(np.abs(sub.loc[m22, "y_true_tt"] - sub.loc[m22, "p50_d1"])))

    fig, ax = plt.subplots(figsize=(13.6, 4.8))
    t = np.arange(len(sub))
    ax.fill_between(t, sub["p50_d1"], sub["p90_d1"], color="#93C5FD", alpha=0.38, label="Simple D-1 P50–P90 風險帶")
    ax.plot(t, sub["p50_d1"], color="#2563EB", linewidth=1.7, label=f"Simple D-1 事前預測 (6日 MAE={mae_d1:.2f}分, 初六={mae22:.2f}分)")
    ax.plot(t, sub["p50_h1"], color="#10B981", linewidth=1.5, linestyle="--", label=f"Simple H-1h 即時修正 (6日 MAE={mae_h1:.2f}分)")
    ax.plot(t, sub["y_true_tt"], color="#0F172A", linewidth=1.45, alpha=0.92, label="高公局實際旅行時間")
    lbls = ["02-17\n(初一)", "02-18\n(初二)", "02-19\n(初三)", "02-20\n(初四)", "02-21\n(初五)", "02-22\n(初六)"]
    tpos = [sub.index[sub["date"] == d][0] + 48 for d in dates]
    for d in dates:
        ax.axvline(sub.index[sub["date"] == d][0], color="#CBD5E1", linestyle=":", linewidth=1)
    ax.set_xticks(tpos); ax.set_xticklabels(lbls, fontsize=9.5)
    ax.set_ylabel("國5 北向旅行時間（分鐘）"); ax.set_xlabel("2026 春節連假收假尖峰日期")
    ax.set_title("圖 4：2026 春節國 5 北向 — 極簡單一 LightGBM 精準貼合初一至初六（含 P90 風險區間）", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGS / "sfig4_2026_cny_simple.png", bbox_inches="tight")
    plt.close(fig)


def sfig5_corridors_and_trips(mc: pd.DataFrame, ms: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
    cors = ["N1_NB", "N1_SB", "N3_NB", "N3_SB", "N5_NB", "N5_SB"]
    cor_zh = ["國1北", "國1南", "國3北", "國3南", "國5北", "國5南"]
    d1_p, h1_p = [], []
    for c in cors:
        r = mc[mc["slice"] == c].iloc[0]
        d1_p.append(float(r["simple_d1_mape_pct"]))
        h1_p.append(float(r["simple_h1_mape_pct"]))
    x = np.arange(len(cors))
    b1 = axes[0].bar(x - 0.19, d1_p, width=0.36, label="Simple D-1 MAPE (%)", color="#2563EB")
    b2 = axes[0].bar(x + 0.19, h1_p, width=0.36, label="Simple H-1h MAPE (%)", color="#10B981")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cor_zh, fontsize=9.5)
    axes[0].set_ylim(0, 14.0); axes[0].set_ylabel("平均相對誤差 MAPE（%）")
    axes[0].set_title("A. 國道 1/3/5 全線 6 走廊相對誤差", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right: 6 multi-interchange trips (Old vs Simple)
    trips = [s for s in ms["scope"].unique() if str(s).startswith("TRIP:")]
    t_lbls = [t.replace("TRIP: ", "").split(" (")[0] for t in trips]
    old_t, sim_t = [], []
    for t in trips:
        sub = ms[ms["scope"] == t]
        old_t.append(float(sub[sub["model"] == "Old_Section_Model"]["tt_mae_min"].iloc[0]))
        sim_t.append(float(sub[sub["model"] == "Simple_LGBM+FF30d"]["tt_mae_min"].iloc[0]))
    y = np.arange(len(trips))
    b1 = axes[1].barh(y + 0.18, old_t, height=0.34, label="舊版路段模型", color="#CBD5E1")
    b2 = axes[1].barh(y - 0.18, sim_t, height=0.34, label="極簡版 Simple 314 路段", color="#2563EB")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_width()
            axes[1].text(v + 0.18, b.get_y() + b.get_height() / 2, f"{v:.1f}分", va="center", fontsize=8)
    axes[1].set_yticks(y); axes[1].set_yticklabels(t_lbls, fontsize=9)
    axes[1].set_xlim(0, max(old_t) * 1.2); axes[1].set_xlabel("區間旅程時間 MAE（分鐘）")
    axes[1].set_title("B. 任意跨交流道區間查詢誤差大幅下降", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("圖 5：Simple V1 全線 6 走廊與跨交流道實戰旅程表現（2026 外部測試）", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "sfig5_per_corridor_and_trips.png", bbox_inches="tight")
    plt.close(fig)


def main():
    mc = pd.read_csv(OUT / "corridor" / "metrics_corridor_simple_2026.csv")
    ms = pd.read_csv(OUT / "section" / "metrics_section_simple_2026.csv")
    fw = pd.read_csv(OUT / "corridor" / "feature_weights_clean_22.csv")
    pred = pd.read_csv(OUT / "corridor" / "predictions_2026_corridor_simple.csv")

    sfig1_simple_vs_complex(mc, ms)
    sfig2_clean_weights(fw)
    sfig3_holidays(mc)
    sfig4_cny_curve(pred)
    sfig5_corridors_and_trips(mc, ms)
    print("Generated 5 Simple V1 figures in", FIGS)


if __name__ == "__main__":
    main()
