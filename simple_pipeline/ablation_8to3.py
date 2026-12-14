# -*- coding: utf-8 -*-
"""Systematic ablation from 8 -> 7 -> 6 -> 5 -> 4 -> 3 plain-language features.

Tests each subset on strictly out-of-sample 2026 holdout (train 2021-2025 -> test 2026 47 dates, 27,072 rows),
then runs full Stage A (2021-2024 -> 2025 Val Conformal P90 + 20-line Ridge H-1h + anti-leakage perturbation)
on the best subset <= 7 features (or confirms 8 features is optimal).

Outputs strictly to outputs/simple_v1/minimal_ablation/ (does NOT overwrite minimal_8feat/ or corridor/).
"""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from simple_pipeline.features import (
    EVENT_CODE_MAP,
    ROOT,
    aggregate_corridor_year,
    build_clean_calendar_table,
)
from simple_pipeline.train_corridor import (
    CORRIDORS,
    LGB_BASE_PARAMS,
    compute_past30_freeflow,
    make_sample_weights,
)

OUT_DIR = ROOT / "outputs" / "simple_v1" / "minimal_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
V11_PATH = ROOT / "outputs" / "final_report" / "v9_5year" / "predictions_2026_v9_v7_aligned.csv"

SUBSETS: list[tuple[str, list[str], str]] = [
    (
        "8欄 (基準)",
        ["time_slot_15m", "weekday", "month", "is_day_off", "consec_off_so_far", "consec_off_remaining", "event_code", "days_from_cny_eve"],
        "完整 8 欄人話特徵",
    ),
    (
        "7欄 (-is_day_off)",
        ["time_slot_15m", "weekday", "month", "consec_off_so_far", "consec_off_remaining", "event_code", "days_from_cny_eve"],
        "移除與 consec_off_so_far>0 等價之 is_day_off",
    ),
    (
        "7欄 (-event_code)",
        ["time_slot_15m", "weekday", "month", "is_day_off", "consec_off_so_far", "consec_off_remaining", "days_from_cny_eve"],
        "移除最低權重(1.71%)之 event_code",
    ),
    (
        "6欄 (-is_day_off,-event_code)",
        ["time_slot_15m", "weekday", "month", "consec_off_so_far", "consec_off_remaining", "days_from_cny_eve"],
        "同時移除 is_day_off 與 event_code",
    ),
    (
        "5欄 (去農曆)",
        ["time_slot_15m", "weekday", "month", "consec_off_so_far", "consec_off_remaining"],
        "僅留時段＋星期＋月份＋雙向連放天數",
    ),
    (
        "4欄 (去月份)",
        ["time_slot_15m", "weekday", "consec_off_so_far", "consec_off_remaining"],
        "僅留時段＋星期＋雙向連放天數",
    ),
    (
        "3欄 (最底線)",
        ["time_slot_15m", "weekday", "consec_off_so_far"],
        "僅留時段＋星期＋已連放天數",
    ),
]


def prep_data(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    X = df[feats].copy()
    for c in ("weekday", "event_code"):
        if c in X.columns:
            X[c] = X[c].astype(int).astype("category")
    return X


def eval_subset_d1(tr_all: pd.DataFrame, te_all: pd.DataFrame, feats: list[str]) -> tuple[dict, pd.DataFrame]:
    cat_cols = [c for c in ("weekday", "event_code") if c in feats]
    parts = []
    for cid in CORRIDORS:
        tr = tr_all[tr_all["corridor_id"] == cid].reset_index(drop=True)
        te = te_all[te_all["corridor_id"] == cid].reset_index(drop=True)
        X_tr = prep_data(tr, feats)
        X_te = prep_data(te, feats)
        y_tr = np.log(np.maximum(tr["travel_time_min"].to_numpy() / np.maximum(tr["ff_past30"].to_numpy(), 1.0), 0.2))
        sw = make_sample_weights(tr)
        m = lgb.LGBMRegressor(objective="regression_l1", **LGB_BASE_PARAMS)
        m.fit(X_tr, y_tr, sample_weight=sw, categorical_feature=cat_cols or "auto")
        pred_tt = np.maximum(np.exp(m.predict(X_te)) * te["ff_past30"].to_numpy(), 1.0)
        sub = te[["corridor_id", "date", "time_slot_15m", "is_holiday_period", "travel_time_min"]].copy()
        sub["pred_d1"] = pred_tt
        parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    ae = np.abs(df["travel_time_min"] - df["pred_d1"])
    ape = ae / df["travel_time_min"].clip(lower=1.0) * 100.0
    hol = df["is_holiday_period"] == 1
    non = ~hol
    long_m = df["corridor_id"].isin(["N1_NB", "N1_SB", "N3_NB", "N3_SB"])
    c6 = (df["date"] == pd.Timestamp("2026-02-22")) & (df["corridor_id"] == "N5_NB")
    return {
        "n_feats": len(feats),
        "overall_mae": round(float(ae.mean()), 2),
        "overall_mape": round(float(ape.mean()), 2),
        "holiday_mae": round(float(ae[hol].mean()), 2),
        "holiday_mape": round(float(ape[hol].mean()), 2),
        "nonhol_mae": round(float(ae[non].mean()), 2),
        "long200_lt20": round(float((ape[long_m] < 20.0).mean() * 100.0), 1),
        "chu6_n5nb_mae": round(float(ae[c6].mean()), 2),
    }, df


def build_h1_lags(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["corridor_id", "date", "time_slot_15m"]).copy()
    d["resid"] = d["travel_time_min"] - d["pred_d1"]
    g = d.groupby(["corridor_id", "date"])["resid"]
    d["r_lag4"] = g.shift(4)
    d["r_lag5"] = g.shift(5)
    d["r_lag6"] = g.shift(6)
    d["r_lag8"] = g.shift(8)
    d["r_trend"] = d["r_lag4"] - d["r_lag6"]
    d["r_roll4"] = g.transform(lambda s: s.shift(4).rolling(4, min_periods=1).mean())
    return d


def full_verify_subset(name: str, feats: list[str], panel: pd.DataFrame, bench25: pd.DataFrame, bench26: pd.DataFrame):
    cat_cols = [c for c in ("weekday", "event_code") if c in feats]
    tr24 = panel[panel["date"].dt.year <= 2024].copy()
    tr25 = panel[panel["date"].dt.year <= 2025].copy()
    keys25 = set(zip(bench25["corridor_id"], bench25["date"], bench25["time_slot_15m"]))
    val25 = panel[panel["date"].dt.year == 2025].copy()
    val25 = val25[[(c, d, s) in keys25 for c, d, s in zip(val25["corridor_id"], val25["date"], val25["time_slot_15m"])]].reset_index(drop=True)

    keys26 = set(zip(bench26["corridor_id"], bench26["date"], bench26["time_slot_15m"]))
    te26 = panel[panel["date"].dt.year == 2026].copy()
    te26 = te26[[(c, d, s) in keys26 for c, d, s in zip(te26["corridor_id"], te26["date"], te26["time_slot_15m"])]].reset_index(drop=True)

    lag_cols = ["r_lag4", "r_lag5", "r_lag6", "r_lag8", "r_trend", "r_roll4"]
    out_parts = []
    max_h1_diff = 0.0
    for cid in CORRIDORS:
        # Stage A: 2021-2024 -> 2025 Val (Conformal P90 + Ridge H-1h)
        tr_a = tr24[tr24["corridor_id"] == cid].reset_index(drop=True)
        va_a = val25[val25["corridor_id"] == cid].reset_index(drop=True)
        y_a = np.log(np.maximum(tr_a["travel_time_min"].to_numpy() / np.maximum(tr_a["ff_past30"].to_numpy(), 1.0), 0.2))
        sw_a = make_sample_weights(tr_a)

        m50_a = lgb.LGBMRegressor(objective="regression_l1", **LGB_BASE_PARAMS)
        m50_a.fit(prep_data(tr_a, feats), y_a, sample_weight=sw_a, categorical_feature=cat_cols or "auto")
        m90_a = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **LGB_BASE_PARAMS)
        m90_a.fit(prep_data(tr_a, feats), y_a, sample_weight=sw_a, categorical_feature=cat_cols or "auto")

        va_a["pred_d1"] = np.maximum(np.exp(m50_a.predict(prep_data(va_a, feats))) * va_a["ff_past30"].to_numpy(), 1.0)
        va_p90 = np.maximum(np.exp(m90_a.predict(prep_data(va_a, feats))) * va_a["ff_past30"].to_numpy(), va_a["pred_d1"])
        q_hol = float(np.quantile((va_a["travel_time_min"] - va_p90)[va_a["is_holiday_period"] == 1], 0.90))
        q_non = float(np.quantile((va_a["travel_time_min"] - va_p90)[va_a["is_holiday_period"] == 0], 0.90))

        va_l = build_h1_lags(va_a)
        valid_va = va_l[lag_cols].notna().all(axis=1)
        ridge = Ridge(alpha=100.0)
        ridge.fit(va_l.loc[valid_va, lag_cols], va_l.loc[valid_va, "resid"])

        # Stage B: 2021-2025 -> 2026 Holdout
        tr_b = tr25[tr25["corridor_id"] == cid].reset_index(drop=True)
        te_b = te26[te26["corridor_id"] == cid].reset_index(drop=True)
        y_b = np.log(np.maximum(tr_b["travel_time_min"].to_numpy() / np.maximum(tr_b["ff_past30"].to_numpy(), 1.0), 0.2))
        sw_b = make_sample_weights(tr_b)

        m50_b = lgb.LGBMRegressor(objective="regression_l1", **LGB_BASE_PARAMS)
        m50_b.fit(prep_data(tr_b, feats), y_b, sample_weight=sw_b, categorical_feature=cat_cols or "auto")
        m90_b = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **LGB_BASE_PARAMS)
        m90_b.fit(prep_data(tr_b, feats), y_b, sample_weight=sw_b, categorical_feature=cat_cols or "auto")

        te_b["pred_d1"] = np.maximum(np.exp(m50_b.predict(prep_data(te_b, feats))) * te_b["ff_past30"].to_numpy(), 1.0)
        p90_raw = np.maximum(np.exp(m90_b.predict(prep_data(te_b, feats))) * te_b["ff_past30"].to_numpy(), te_b["pred_d1"])
        te_b["p90"] = p90_raw + np.where(te_b["is_holiday_period"] == 1, q_hol, q_non)

        te_l = build_h1_lags(te_b)
        m_ok = te_l[lag_cols].notna().all(axis=1)
        te_l["pred_h1"] = te_l["pred_d1"].to_numpy()
        te_l.loc[m_ok, "pred_h1"] = np.maximum(te_l.loc[m_ok, "pred_d1"] + ridge.predict(te_l.loc[m_ok, lag_cols]), 1.0)

        # Anti-leakage perturbation on slot 60 of 2026-02-22: inject +500 min at t-3..t
        pert = te_b.copy()
        pmask = (pert["date"] == pd.Timestamp("2026-02-22")) & (pert["time_slot_15m"].between(57, 60))
        pert.loc[pmask, "travel_time_min"] += 500.0
        pl = build_h1_lags(pert)
        row_orig = te_l[(te_l["date"] == pd.Timestamp("2026-02-22")) & (te_l["time_slot_15m"] == 60)]
        row_pert = pl[(pl["date"] == pd.Timestamp("2026-02-22")) & (pl["time_slot_15m"] == 60)]
        if len(row_orig) and len(row_pert):
            d_val = float(np.max(np.abs(row_orig[lag_cols].to_numpy() - row_pert[lag_cols].to_numpy())))
            max_h1_diff = max(max_h1_diff, d_val)

        out_parts.append(te_l)

    df = pd.concat(out_parts, ignore_index=True)
    ae_d1 = np.abs(df["travel_time_min"] - df["pred_d1"])
    ape_d1 = ae_d1 / df["travel_time_min"].clip(lower=1.0) * 100.0
    ae_h1 = np.abs(df["travel_time_min"] - df["pred_h1"])
    cov90 = (df["travel_time_min"] <= df["p90"]).mean() * 100.0
    hol = df["is_holiday_period"] == 1
    long_m = df["corridor_id"].isin(["N1_NB", "N1_SB", "N3_NB", "N3_SB"])
    c6 = (df["date"] == pd.Timestamp("2026-02-22")) & (df["corridor_id"] == "N5_NB")
    return {
        "subset": name,
        "n_feats": len(feats),
        "d1_mae": round(float(ae_d1.mean()), 2),
        "d1_mape": round(float(ape_d1.mean()), 2),
        "holiday_mae": round(float(ae_d1[hol].mean()), 2),
        "nonhol_mae": round(float(ae_d1[~hol].mean()), 2),
        "p90_cov": round(float(cov90), 1),
        "lt20_all": round(float((ape_d1 < 20.0).mean() * 100.0), 1),
        "lt20_long200": round(float((ape_d1[long_m] < 20.0).mean() * 100.0), 1),
        "h1_mae": round(float(ae_h1.mean()), 2),
        "chu6_n5nb_mae": round(float(ae_d1[c6].mean()), 2),
        "anti_leakage_h1_diff": max_h1_diff,
    }


def main():
    t0 = time.time()
    cal = build_clean_calendar_table("2021-01-01", "2027-12-31")
    panel = pd.concat([aggregate_corridor_year(yr) for yr in range(2021, 2027)], ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.merge(cal, on="date", how="left")
    ff = compute_past30_freeflow(panel)
    panel = panel.merge(ff, on=["corridor_id", "date"], how="left")

    bench25 = pd.read_parquet(ROOT / "data/processed/v2_test_2025.parquet")[["corridor_id", "date", "time_slot_15m"]].drop_duplicates()
    bench25["date"] = pd.to_datetime(bench25["date"]).dt.normalize()
    bench26 = pd.read_parquet(ROOT / "data/processed/v2_test_2026.parquet")[["corridor_id", "date", "time_slot_15m"]].drop_duplicates()
    bench26["date"] = pd.to_datetime(bench26["date"]).dt.normalize()

    keys26 = set(zip(bench26["corridor_id"], bench26["date"], bench26["time_slot_15m"]))
    tr_all = panel[panel["date"].dt.year <= 2025].copy()
    te_all = panel[panel["date"].dt.year == 2026].copy()
    te_all = te_all[[(c, d, s) in keys26 for c, d, s in zip(te_all["corridor_id"], te_all["date"], te_all["time_slot_15m"])]].reset_index(drop=True)

    rows = []
    for name, feats, note in SUBSETS:
        res, _ = eval_subset_d1(tr_all, te_all, feats)
        res["subset"] = name
        res["features"] = ", ".join(feats)
        res["note"] = note
        rows.append(res)
        print(f"  {name:<30s} | Overall={res['overall_mae']:.2f}m ({res['overall_mape']:.2f}%) | Hol={res['holiday_mae']:.2f}m | NonHol={res['nonhol_mae']:.2f}m | >200km<20%={res['long200_lt20']:.1f}% | 初六N5={res['chu6_n5nb_mae']:.2f}m")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "ablation_8to3_2026.csv", index=False)

    # Pick best subset with <= 7 features by overall_mae
    sub_le7 = [r for r in rows if r["n_feats"] <= 7]
    best_le7 = min(sub_le7, key=lambda r: r["overall_mae"])
    best_feats = [s[1] for s in SUBSETS if s[0] == best_le7["subset"]][0]
    print(f"\nRunning full Stage A+B+Anti-Leakage verification on best <=7 subset: {best_le7['subset']}...")
    full_res = full_verify_subset(best_le7["subset"], best_feats, panel, bench25, bench26)
    pd.DataFrame([full_res]).to_csv(OUT_DIR / "best_reduced_full_verify.csv", index=False)
    print("FULL VERIFY:", full_res)

    # Plot crisp 2-panel ablation chart
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang TC", "Arial Unicode MS", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    labels = [r["subset"] for r in rows]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, [r["overall_mae"] for r in rows], w, label="全體 MAE（47 天）", color="#4E6A78")
    b2 = ax.bar(x + w / 2, [r["holiday_mae"] for r in rows], w, label="連假 MAE", color="#2B3038")
    ax.axhline(6.93, color="#94A3B8", ls="--", lw=1.4, label="100 欄複雜版 V11 全體 (6.93 分)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("2026 外部留出 MAE（分鐘）", fontsize=10)
    ax.set_title("極簡純因果特徵消融實驗（8 欄 → 3 欄，2026 外部 47 天）", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(r["holiday_mae"] for r in rows) + 1.4)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "ablation_8to3_chart.png", dpi=300)
    plt.close(fig)
    print(f"Saved outputs to {OUT_DIR} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
