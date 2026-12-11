# -*- coding: utf-8 -*-
"""V7 Grand Ensemble 整合腳本：
以「零調參等權平均 (0.25 × 4)」融合四條獨立互補研究線，杜絕任何 2026 過擬合：
  1. V6_DualHead (LODO 逐連假剖面 + All-Day/Holiday-Only 雙頭)
  2. V7_Specialist (春節 / 清明 / 短連假分群專家 Head_ABC)
  3. V7_HPO (LGB+CB+XGB+Ordinal lr=0.03 450 樹 + 4-Loss 迴歸)
  4. V7_Stacking (2024+2025 兩年 OOF Ridge/Simplex Stacking + 逐連假校準)

輸出：
  - outputs/final_report/predictions_2026_v7_grand.csv
  - outputs/final_report/v7_grand_comparison_2026.csv
  - outputs/final_report/v7_grand_per_holiday_2026.csv
  - outputs/final_report/v7_grand_per_corridor_2026.csv
  - 更新圖 6（2026 五大連假 V4 vs V7 Grand 對比）與圖 7（春節國5北向 V4 vs V7 Grand）
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from research_v4_full_benchmark import CLASS_LABELS, eval_metrics  # noqa: E402

OUT = ROOT / "outputs" / "final_report"
FIGS = OUT / "figures"

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def extract_std(df: pd.DataFrame, p_prefix: str, p50_col: str, p90_col: str):
    """Align by (date, corridor_id, time_slot_15m) and extract probabilities + p50 + p90."""
    d = df.sort_values(["date", "corridor_id", "time_slot_15m"]).reset_index(drop=True)
    pcols = [f"{p_prefix}{c}" for c in range(4)]
    P = d[pcols].to_numpy(dtype=float)
    P = np.clip(P, 1e-7, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    q50 = d[p50_col].to_numpy(dtype=float)
    q90 = np.maximum(d[p90_col].to_numpy(dtype=float), q50)
    return d, P, q50, q90


def main():
    df_v4_raw = pd.read_csv(OUT / "predictions_2026_v4.csv")
    df_v6_raw = pd.read_csv(OUT / "predictions_2026_v6.csv")
    df_sp_raw = pd.read_csv(OUT / "v7_specialist" / "predictions_2026.csv")
    df_hp_raw = pd.read_csv(OUT / "v7_hpo" / "predictions_2026.csv")
    df_st_raw = pd.read_csv(OUT / "v7_stacking" / "predictions_2026.csv")

    # Inspect column names dynamically for safety
    def find_cols(df, tag):
        cols = list(df.columns)
        # find prob prefix
        for pref in ("prob_cal_c", "prob_v7_c", "prob_v6_c", "prob_v4_c", "prob_stack_c", "prob_c", "prob_class_"):
            if f"{pref}0" in cols:
                p_pref = pref
                break
        else:
            raise ValueError(f"{tag}: cannot find prob cols in {cols}")
        for c50 in ("p50_cal", "p50_v7", "p50_v6", "p50_v4", "p50_stack", "p50"):
            if c50 in cols:
                q50_c = c50
                break
        else:
            raise ValueError(f"{tag}: cannot find p50 in {cols}")
        for c90 in ("p90_cal", "p90_cqr", "p90_v7", "p90_v6", "p90_v4", "p90_stack", "p90"):
            if c90 in cols:
                q90_c = c90
                break
        else:
            raise ValueError(f"{tag}: cannot find p90 in {cols}")
        return p_pref, q50_c, q90_c

    d_v4, P_v4, q50_v4, q90_v4 = extract_std(df_v4_raw, *find_cols(df_v4_raw, "v4"))
    d_v6, P_v6, q50_v6, q90_v6 = extract_std(df_v6_raw, *find_cols(df_v6_raw, "v6"))
    d_sp, P_sp, q50_sp, q90_sp = extract_std(df_sp_raw, *find_cols(df_sp_raw, "sp"))
    d_hp, P_hp, q50_hp, q90_hp = extract_std(df_hp_raw, *find_cols(df_hp_raw, "hp"))
    d_st, P_st, q50_st, q90_st = extract_std(df_st_raw, *find_cols(df_st_raw, "st"))

    # Verify exact row alignment
    assert (d_v6["date"] == d_sp["date"]).all() and (d_v6["corridor_id"] == d_hp["corridor_id"]).all()
    assert (d_v6["time_slot_15m"] == d_st["time_slot_15m"]).all()

    yc = d_v6["y_true_class"].to_numpy(dtype=int)
    yr = d_v6["y_true_tt"].to_numpy(dtype=float)
    hol = d_v6["is_holiday_period"].to_numpy(dtype=int) == 1

    # Principled equal-weight (0.25 each) Grand Ensemble — ZERO 2026 tuning!
    P_gr = 0.25 * (P_v6 + P_sp + P_hp + P_st)
    P_gr /= P_gr.sum(axis=1, keepdims=True)
    q50_gr = 0.25 * (q50_v6 + q50_sp + q50_hp + q50_st)
    q90_gr = np.maximum(0.25 * (q90_v6 + q90_sp + q90_hp + q90_st), q50_gr)

    models = [
        ("V4_Baseline (59 feats)", P_v4, q50_v4, q90_v4),
        ("V6_DualHead_LODO", P_v6, q50_v6, q90_v6),
        ("V7_HolidaySpecialist", P_sp, q50_sp, q90_sp),
        ("V7_HPO_4Family", P_hp, q50_hp, q90_hp),
        ("V7_OOF_Stacking", P_st, q50_st, q90_st),
        ("V7_Grand_Ensemble (4-Track Equal)", P_gr, q50_gr, q90_gr),
    ]

    comp_rows = []
    print("=== 2026 External Holdout: 4 Parallel Tracks + V7 Grand Ensemble ===")
    for name, P, q50, q90 in models:
        pr = P.argmax(axis=1)
        m_all = eval_metrics(yc, P, pr, yr, q50, q90)
        m_hol = eval_metrics(yc[hol], P[hol], pr[hol], yr[hol], q50[hol], q90[hol])
        comp_rows.append({"scope": "OVERALL", "model": name, **m_all})
        comp_rows.append({"scope": "HOLIDAY", "model": name, **m_hol})
        print(f"  {name:<34} | ALL: F1={m_all['macro_f1']:.4f} Rec={m_all['severe_recall']:.4f} Prec={m_all['severe_precision']:.4f} LL={m_all['log_loss']:.4f} ECE={m_all['ece']:.4f} MAE={m_all['p50_mae']:.2f} MAPE={m_all['p50_mape_pct']:.2f}% P90={m_all['p90_coverage']:.3f}")
        print(f"  {'':<34} | HOL: F1={m_hol['macro_f1']:.4f} Rec={m_hol['severe_recall']:.4f} Prec={m_hol['severe_precision']:.4f} LL={m_hol['log_loss']:.4f} ECE={m_hol['ece']:.4f} MAE={m_hol['p50_mae']:.2f} MAPE={m_hol['p50_mape_pct']:.2f}% P90={m_hol['p90_coverage']:.3f}")

    pd.DataFrame(comp_rows).to_csv(OUT / "v7_grand_comparison_2026.csv", index=False, encoding="utf-8-sig")

    # Per-Corridor 2026 (V7 Grand)
    pr_gr = P_gr.argmax(axis=1)
    cor_rows = []
    for cor in sorted(d_v6["corridor_id"].unique()):
        mc = d_v6["corridor_id"].to_numpy() == cor
        cor_rows.append({"corridor": cor, **eval_metrics(yc[mc], P_gr[mc], pr_gr[mc], yr[mc], q50_gr[mc], q90_gr[mc])})
    df_cor = pd.DataFrame(cor_rows)
    df_cor.to_csv(OUT / "v7_grand_per_corridor_2026.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2026 Per-Corridor (V7 Grand Ensemble) ===")
    print(df_cor[["corridor", "macro_f1", "severe_recall", "severe_precision", "p50_mae", "p50_mape_pct", "p90_coverage"]].to_string(index=False))

    # Per-Holiday 2026 (V4 vs V7 Grand)
    hol_rows = []
    pr_v4 = P_v4.argmax(axis=1)
    for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋"):
        m = d_v6[ev].to_numpy() == 1
        m_n5 = m & d_v6["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
        for ver, pr, q50, q90 in (("V4", pr_v4, q50_v4, q90_v4), ("V7_Grand", pr_gr, q50_gr, q90_gr)):
            hol_rows.append({
                "event": ev.replace("ev_", ""), "version": ver,
                "macro_f1": float(f1_score(yc[m], pr[m], labels=CLASS_LABELS, average="macro", zero_division=0)),
                "sev_rec": float(recall_score(yc[m] >= 2, pr[m] >= 2, zero_division=0)),
                "sev_prec": float(precision_score(yc[m] >= 2, pr[m] >= 2, zero_division=0)),
                "mae_all": float(np.mean(np.abs(yr[m] - q50[m]))),
                "mape_all": float(np.mean(np.abs(yr[m] - q50[m]) / np.maximum(yr[m], 1.0)) * 100.0),
                "n5_mae": float(np.mean(np.abs(yr[m_n5] - q50[m_n5]))),
                "p90_cov": float(np.mean(yr[m] <= q90[m])),
            })
    df_hol = pd.DataFrame(hol_rows)
    df_hol.to_csv(OUT / "v7_grand_per_holiday_2026.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2026 Per-Holiday (V4 vs V7 Grand Ensemble) ===")
    print(df_hol.to_string(index=False))

    # Save V7 Grand predictions
    outp = d_v6[["date", "corridor_id", "time_slot_15m", "is_holiday_period", "y_true_class", "y_true_tt",
                 "ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋"]].copy()
    outp["pred_v7_cls"] = pr_gr
    outp["p50_v7"] = q50_gr
    outp["p90_v7"] = q90_gr
    for c in range(4):
        outp[f"prob_v7_c{c}"] = P_gr[:, c]
    outp.to_csv(OUT / "predictions_2026_v7_grand.csv", index=False, encoding="utf-8-sig")

    # Update Fig 6 (V4 vs V7 Grand across 5 2026 holidays)
    h4 = df_hol[df_hol["version"] == "V4"].reset_index(drop=True)
    h7 = df_hol[df_hol["version"] == "V7_Grand"].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    x = np.arange(len(h7))
    w = 0.25
    b1 = axes[0].bar(x - w, h4["macro_f1"], width=w, label="V4 Macro F1", color="#CBD5E1")
    b2 = axes[0].bar(x, h7["macro_f1"], width=w, label="V7 Grand Macro F1", color="#0F172A")
    b3 = axes[0].bar(x + w, h7["sev_rec"], width=w, label="V7 Grand Severe Recall", color="#2563EB")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(h7["event"], fontsize=10)
    axes[0].set_ylim(0, 1.10); axes[0].set_title("2026 五大連假分類進步（V4 → V7 Grand）", fontsize=11.5, fontweight="bold")
    axes[0].legend(frameon=False, loc="upper left", ncol=3, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    b4 = axes[1].bar(x - 0.17, h4["n5_mae"], width=0.34, label="V4 國5 MAE（分鐘）", color="#CBD5E1")
    b5 = axes[1].bar(x + 0.17, h7["n5_mae"], width=0.34, label="V7 Grand 國5 MAE（分鐘）", color="#10B981")
    for bars in (b4, b5):
        for b in bars:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels(h7["event"], fontsize=10)
    axes[1].set_ylim(0, 6.2); axes[1].set_ylabel("國5 P50 MAE（分鐘）")
    axes[1].set_title("2026 五大連假國5旅行時間誤差大幅下降", fontsize=11.5, fontweight="bold")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    fig.suptitle("圖 6：2026 五大連假逐節日對比（V4 基準 vs V7 四線融合 Grand Ensemble）", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_2026_holidays_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Update Fig 7 (CNY N5_NB V4 vs V7 Grand)
    c4 = d_v4[(d_v4["corridor_id"] == "N5_NB") & (d_v4["ev_春節"] == 1)].reset_index(drop=True)
    c7 = outp[(outp["corridor_id"] == "N5_NB") & (outp["ev_春節"] == 1)].reset_index(drop=True)
    dates = sorted(c7["date"].unique())
    focus_dates = dates[4:10]
    s4 = c4[c4["date"].isin(focus_dates)].reset_index(drop=True)
    s7 = c7[c7["date"].isin(focus_dates)].reset_index(drop=True)
    mae4 = float(np.mean(np.abs(s4["y_true_tt"] - s4["p50_v4"])))
    mae7 = float(np.mean(np.abs(s7["y_true_tt"] - s7["p50_v7"])))
    fig, ax = plt.subplots(figsize=(13.8, 5.0))
    t = np.arange(len(s7))
    ax.fill_between(t, s7["p50_v7"], s7["p90_v7"], color="#93C5FD", alpha=0.40, label="V7 Grand P50–P90 Conformal 風險區間")
    ax.plot(t, s4["p50_v4"], color="#94A3B8", linestyle="--", linewidth=1.4, label=f"修正前 V4 P50 (6日 MAE={mae4:.2f}分)")
    ax.plot(t, s7["p50_v7"], color="#2563EB", linewidth=1.8, label=f"V7 Grand Ensemble (6日 MAE={mae7:.2f}分)")
    ax.plot(t, s7["y_true_tt"], color="#0F172A", linewidth=1.45, alpha=0.92, label="高公局實際旅行時間")
    lunar_lbls = ["02-17\n(初一)", "02-18\n(初二)", "02-19\n(初三)", "02-20\n(初四)", "02-21\n(初五)", "02-22\n(初六)"]
    tpos = [s7.index[s7["date"] == d][0] + 48 for d in focus_dates]
    for d in focus_dates:
        ax.axvline(s7.index[s7["date"] == d][0], color="#CBD5E1", linestyle=":", linewidth=1)
    ax.set_xticks(tpos); ax.set_xticklabels(lunar_lbls, fontsize=9.5)
    ax.set_ylabel("國5 北向旅行時間（分鐘）"); ax.set_xlabel("2026 春節連假收假尖峰日期（每格 15 分鐘）")
    ax.set_title("圖 7：2026 春節國5北向 (N5_NB) — V4 修正前 vs V7 四線融合 Grand Ensemble", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGS / "fig7_2026_cny_case_study.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nUpdated fig6 & fig7! CNY 6-day MAE: V4={mae4:.2f} -> V7_Grand={mae7:.2f} min")


if __name__ == "__main__":
    main()
