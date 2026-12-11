# -*- coding: utf-8 -*-
"""第二版最佳化圖表：消融對照、特徵重要度、分走廊結果、P90 區間。"""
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
except Exception:  # noqa: BLE001
    pass

OUT = Path("outputs/optimized")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def setup_font():
    from matplotlib import font_manager
    for name in ("Noto Sans TC", "PingFang TC", "Microsoft JhengHei"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def fig_ablation():
    p = OUT / "ablation_metrics.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    for tag in ("2025", "2024"):
        sub = df[df["fold"].astype(str) == tag].copy()
        if sub.empty:
            continue
        sets = list(sub["feature_set"])
        x = np.arange(len(sets))
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, metric, title, higher in zip(
            axes,
            ["macro_f1", "severe_recall", "p50_mae"],
            ["Macro F1（越高越好）", "嚴重壅塞 Recall（越高越好）", "P50 MAE 分鐘（越低越好）"],
            [True, True, False],
        ):
            vals = sub[metric].to_numpy(dtype=float)
            ax.bar(x, vals, color="#4C72B0")
            ax.set_xticks(x)
            ax.set_xticklabels(sets, rotation=25, ha="right", fontsize=8)
            ax.set_title(f"{title}（{tag}）")
            ax.grid(axis="y", alpha=0.3)
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / f"fig_ablation_{tag}.png", dpi=200)
        plt.close(fig)
        print(f"saved fig_ablation_{tag}.png")


def fig_importance():
    p = OUT / "feature_importance_v2.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    sub = df[df["task"] == "classification"].copy()
    if sub.empty:
        return
    sub = sub.sort_values("gain", ascending=True).tail(20)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(sub["feature"], sub["gain"], color="#55A868")
    ax.set_title("V2 模型特徵重要度（LightGBM gain, Top 20）")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_feature_importance_v2.png", dpi=200)
    plt.close(fig)
    print("saved fig_feature_importance_v2.png")


def fig_per_corridor():
    p = OUT / "per_corridor_v2.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, title in zip(axes,
                                 ["macro_f1", "severe_recall", "p50_mae"],
                                 ["Macro F1", "嚴重 Recall", "P50 MAE"]):
        ax.bar(df["corridor_id"], df[metric], color="#C44E52")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(df[metric]):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("V2 模型分走廊表現（2025）")
    fig.tight_layout()
    fig.savefig(FIG / "fig_per_corridor_v2.png", dpi=200)
    plt.close(fig)
    print("saved fig_per_corridor_v2.png")


def fig_final_compare():
    p = OUT / "final_metrics.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    # only 2025 rows (model names without '2024 fold')
    sub = df[~df["model"].str.contains("2024 fold")].copy()
    if sub.empty:
        return
    metrics = ["macro_f1", "severe_recall", "p50_mae", "p90_coverage"]
    titles = ["Macro F1", "嚴重 Recall", "P50 MAE", "P90 覆蓋率"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, m, t in zip(axes, metrics, titles):
        ax.bar(sub["model"], sub[m], color="#4C72B0")
        ax.set_title(t)
        ax.set_xticklabels(sub["model"], rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(sub[m]):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("最終模型對照（2025 test）")
    fig.tight_layout()
    fig.savefig(FIG / "fig_final_compare_v2.png", dpi=200)
    plt.close(fig)
    print("saved fig_final_compare_v2.png")


def main():
    setup_font()
    fig_ablation()
    fig_importance()
    fig_per_corridor()
    fig_final_compare()
    print("done")


if __name__ == "__main__":
    main()
