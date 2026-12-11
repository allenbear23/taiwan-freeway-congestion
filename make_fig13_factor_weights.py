# -*- coding: utf-8 -*-
"""計算目前最新模型（V9/V11）所有因素之權重佔比（%），產出圖 13（fig13_factor_weights.png, 300 DPI）。"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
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
sys.path.insert(0, str(ROOT))
import optimize_v2 as o2  # noqa: E402
from research_v4_full_benchmark import COR_DUMMIES, get_schema_safe_features  # noqa: E402
from research_v5_factors import FACTOR_GROUPS, _build_date_lookup, enrich_v5_factors  # noqa: E402

OUT = ROOT / "outputs" / "final_report"
FIGS = OUT / "figures"

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# Map each feature to a clean human-readable category
GROUP_MAP = {
    "歷史同期車速／壅塞統計": {
        "hist_mean_speed", "hist_mean_level", "hist_severe_rate", "hist_mean_heavy_share",
    },
    "時段節律與太陽日照": {
        "slot_sin", "slot_cos", "hour_sin", "hour_cos",
        "daylight_hours", "is_daylight", "min_to_sunset", "min_since_sunrise", "is_pre_sunset_2h",
    },
    "農曆精確日序與節氣": set(FACTOR_GROUPS["G1_LUNAR"]) | {"yi_marriage", "yi_ritual", "yi_travel"},
    "連假結構與長連假物理": {
        "event_code", "event_day_index", "is_holiday_period", "event_total_days",
        "days_to_event_end", "days_to_event_start", "days_since_event_end",
        "is_window_start", "is_window_end", "is_departure_window", "is_return_window",
        "holiday_progress", "is_long_weekend", "leave_leverage", "makeup_week_flag",
        "departure_x_south", "return_x_north",
        "ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋", "ev_國慶",
        "is_long_hol", "is_long_hol_last_day", "is_long_hol_penult", "days_to_end_x_total",
    },
    "雙向放假預期心理與一般日曆": set(FACTOR_GROUPS["G3_ANTICIP"]) | {
        "weekday", "is_weekend", "is_friday", "is_sunday", "is_monday",
        "is_day_off_det", "month", "week_of_year", "day_of_year_sin", "day_of_year_cos",
        "is_month_start", "is_month_end", "is_payday", "is_school_break",
        "is_summer_break", "is_winter_break",
    },
    "出發前一日氣象 (D-1)": {
        "ylp_precip_d1", "tpe_precip_d1", "precip_scissors_d1", "temp_diff_d1", "ylp_precip_prev_weekend",
    },
}

FEAT_ZH = {
    "hist_mean_speed": "歷史同期平均車速",
    "hist_mean_level": "歷史同期壅塞等級",
    "hist_severe_rate": "歷史同期嚴重塞車率",
    "hist_mean_heavy_share": "歷史重車佔比",
    "min_to_sunset": "距離日落分鐘數（太陽幾何）",
    "min_since_sunrise": "日出後經過分鐘數",
    "daylight_hours": "當日日照總時長",
    "slot_sin": "15分時段正弦",
    "slot_cos": "15分時段餘弦",
    "hour_sin": "小時正弦",
    "hour_cos": "小時餘弦",
    "days_from_cny_eve": "距除夕天數（初一～初六）",
    "lunar_day": "農曆日期",
    "lunar_day_sin": "農曆日週期正弦",
    "lunar_day_cos": "農曆日週期餘弦",
    "lunar_month": "農曆月份",
    "days_from_qingming": "距清明正日天數",
    "holiday_progress": "連假進度比例",
    "days_to_event_end": "距連假結束天數",
    "days_to_event_start": "距連假開始天數",
    "event_day_index": "連假第幾天",
    "leave_leverage": "請假槓桿（連假擴張力）",
    "consec_off_remaining": "剩餘連放天數（預期心理）",
    "consec_off_so_far": "已連放天數（預期心理）",
    "weekday": "星期幾",
    "day_of_year_cos": "年內季節餘弦",
    "day_of_year_sin": "年內季節正弦",
    "week_of_year": "年度第幾週",
    "temp_diff_d1": "北宜前一日溫差 (D-1)",
    "precip_scissors_d1": "北宜前一日雨量差 (D-1)",
    "tpe_precip_d1": "台北前一日雨量 (D-1)",
    "ylp_precip_d1": "宜蘭前一日雨量 (D-1)",
    "ylp_precip_prev_weekend": "宜蘭前週末雨量",
    "is_long_hol_last_day": "長連假末日旗標（初六修正）",
    "days_to_end_x_total": "剩餘天數×連假總長",
}


def get_group(f: str) -> str:
    for g, s in GROUP_MAP.items():
        if f in s:
            return g
    return "其他結構特徵"


def main():
    tr26_raw, te26_raw = o2.load_split("2026")
    tr25_raw, te25_raw = o2.load_split("2025")
    all_dates = pd.concat([tr26_raw["date"], te26_raw["date"]], ignore_index=True)
    lkp = _build_date_lookup(all_dates)
    tr = enrich_v5_factors(tr26_raw, lkp)
    te = enrich_v5_factors(te26_raw, lkp)
    tr25 = enrich_v5_factors(tr25_raw, lkp)
    te25 = enrich_v5_factors(te25_raw, lkp)

    for d in (tr, te, tr25, te25):
        tot = pd.to_numeric(d["event_total_days"], errors="coerce").fillna(0)
        dend = pd.to_numeric(d["days_to_event_end"], errors="coerce").fillna(-1)
        ih = pd.to_numeric(d["is_holiday_period"], errors="coerce").fillna(0)
        d["is_long_hol"] = ((ih == 1) & (tot >= 8)).astype(float)
        d["is_long_hol_last_day"] = ((ih == 1) & (tot >= 8) & (dend == 0)).astype(float)
        d["is_long_hol_penult"] = ((ih == 1) & (tot >= 8) & (dend == 1)).astype(float)
        d["days_to_end_x_total"] = np.where(ih == 1, dend * tot, -1.0)

    base = get_schema_safe_features([(tr25, te25), (tr, te)])
    feats = [f for f in (base + FACTOR_GROUPS["G1_LUNAR"] + FACTOR_GROUPS["G2_SOLAR"] +
                         FACTOR_GROUPS["G3_ANTICIP"] + ["is_long_hol", "is_long_hol_last_day", "is_long_hol_penult", "days_to_end_x_total"])
             if f not in COR_DUMMIES and f != "n_sections"]

    # Compute normalized gain importance across all 6 corridors (for travel time log1p & classification)
    imp_reg = pd.Series(0.0, index=feats)
    imp_clf = pd.Series(0.0, index=feats)

    for cor in sorted(tr["corridor_id"].unique()):
        sub = tr[tr["corridor_id"] == cor]
        X = sub[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
        y_log = np.log1p(np.maximum(sub["travel_time_min"].to_numpy(float), 0.0))
        y_cls = sub["congestion_level"].to_numpy(int)

        r = lgb.LGBMRegressor(objective="regression_l1", n_estimators=220, learning_rate=0.05,
                              num_leaves=31, min_child_samples=20, subsample=0.85, subsample_freq=1,
                              colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1).fit(X, y_log)
        g_r = r.booster_.feature_importance(importance_type="gain")
        imp_reg += g_r / max(g_r.sum(), 1e-9)

        n_cls = len(np.unique(y_cls))
        cp = dict(objective="binary" if n_cls == 2 else "multiclass", n_estimators=220, learning_rate=0.05,
                  num_leaves=31, min_child_samples=20, subsample=0.85, subsample_freq=1,
                  colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1, class_weight="balanced")
        if n_cls > 2:
            cp["num_class"] = n_cls
        c = lgb.LGBMClassifier(**cp).fit(X, y_cls)
        g_c = c.booster_.feature_importance(importance_type="gain")
        imp_clf += g_c / max(g_c.sum(), 1e-9)

    df_imp = pd.DataFrame({
        "feature": feats,
        "group": [get_group(f) for f in feats],
        "reg_pct": (imp_reg / imp_reg.sum() * 100.0).to_numpy(),
        "clf_pct": (imp_clf / imp_clf.sum() * 100.0).to_numpy(),
    })
    df_imp["avg_pct"] = 0.5 * (df_imp["reg_pct"] + df_imp["clf_pct"])
    df_imp = df_imp.sort_values("avg_pct", ascending=False).reset_index(drop=True)
    df_imp.to_csv(OUT / "v9_factor_weights.csv", index=False, encoding="utf-8-sig")

    grp_sum = df_imp.groupby("group", as_index=False)[["reg_pct", "clf_pct", "avg_pct"]].sum().sort_values("avg_pct", ascending=False)
    print("=== Factor Group Weights (%) ===")
    print(grp_sum.to_string(index=False))
    print("\n=== Top 15 Features (%) ===")
    print(df_imp.head(15)[["feature", "group", "reg_pct", "clf_pct", "avg_pct"]].to_string(index=False))

    # Plot 2-panel chart: Left = 6 Factor Group Weights (Reg vs Clf), Right = Top 15 Individual Factors
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: Group weights
    ax = axes[0]
    gs = grp_sum.iloc[::-1]
    y = np.arange(len(gs))
    h = 0.36
    b1 = ax.barh(y + h / 2, gs["reg_pct"], height=h, label="旅行時間預測權重 (%)", color="#2563EB")
    b2 = ax.barh(y - h / 2, gs["clf_pct"], height=h, label="壅塞等級分類權重 (%)", color="#10B981")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_width()
            ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(gs["group"], fontsize=10)
    ax.set_xlim(0, max(gs["reg_pct"].max(), gs["clf_pct"].max()) * 1.22)
    ax.set_xlabel("模型分裂增益權重佔比（%）")
    ax.set_title("A. 六大類因素總權重佔比（全 6 走廊平均）", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Right: Top 15 single features
    ax2 = axes[1]
    top15 = df_imp.head(15).iloc[::-1]
    y2 = np.arange(len(top15))
    g_colors = {
        "歷史同期車速／壅塞統計": "#1E293B",
        "時段節律與太陽日照": "#F59E0B",
        "農曆精確日序與節氣": "#DC2626",
        "連假結構與長連假物理": "#2563EB",
        "雙向放假預期心理與一般日曆": "#10B981",
        "出發前一日氣象 (D-1)": "#8B5CF6",
    }
    cols2 = [g_colors.get(g, "#64748B") for g in top15["group"]]
    bars2 = ax2.barh(y2, top15["avg_pct"], color=cols2, alpha=0.9)
    for b, v in zip(bars2, top15["avg_pct"]):
        ax2.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
    ax2.set_yticks(y2); ax2.set_yticklabels([FEAT_ZH.get(f, f) for f in top15["feature"]], fontsize=9.5)
    ax2.set_xlim(0, top15["avg_pct"].max() * 1.18)
    ax2.set_xlabel("綜合權重佔比（%，分類與迴歸平均）")
    ax2.set_title("B. 單一因素權重前 15 名（顏色對應左圖類別）", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("圖 13：最新模型採用之六大因素類別與前 15 項關鍵特徵權重分佈（全線 6 走廊）", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_p = FIGS / "fig13_factor_weights.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_p} ({out_p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
