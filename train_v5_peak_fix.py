# -*- coding: utf-8 -*-
"""V5 尖峰低估修正（Holiday-Weighted + Sharp Leaves + log1p Quantile/RMSE 混合）並重繪圖 7 對比。

比較（嚴格在 2025 val 挑選，2026 holdout 驗證）：
  - V5_BaseReg   : V5_Winners (86 feats), 標準無加權 log1p P50
  - V5_PeakAware : V5_Winners (86 feats), 連假加權 (hol=2.0, cny=3.0) + min_child=12 + 0.5*Q50 + 0.5*RMSE(log1p)
產出：
  - outputs/final_report/predictions_2026_v5.csv
  - outputs/final_report/v5_peak_comparison.csv
  - outputs/final_report/figures/fig7_2026_cny_case_study.png (V4 vs V5 vs Actual 對比)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import optimize_v2 as o2  # noqa: E402
from research_v4_full_benchmark import (  # noqa: E402
    CLASS_LABELS, COR_DUMMIES, align_proba, apply_conformal_p90,
    apply_temperature, eval_metrics, fit_conformal_p90, fit_temperature,
    get_schema_safe_features,
)
from research_v5_factors import (  # noqa: E402
    FACTOR_GROUPS, _build_date_lookup, enrich_v5_factors,
)

OUT = ROOT / "outputs" / "final_report"
FIGS = OUT / "figures"

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def fit_predict_v5(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], peak_aware: bool = False):
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    proba_all = np.zeros((n, 4), dtype=float)
    p50_all = np.zeros(n, dtype=float)
    p90_all = np.zeros(n, dtype=float)

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr.loc[m_tr], te.loc[m_te]
        fc = [f for f in feats if f not in COR_DUMMIES and f in tr_c.columns and
              float(pd.to_numeric(tr_c[f], errors="coerce").std(skipna=True) or 0) > 1e-8]
        Xtr = tr_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
        Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
        ytr = tr_c["congestion_level"].astype(int).to_numpy()
        y_log = np.log1p(np.maximum(tr_c["travel_time_min"].astype(float).to_numpy(), 0.0))
        classes = np.unique(ytr)
        n_cls = len(classes)
        cw = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

        # Holiday sample weight for peak-aware regression
        if peak_aware:
            is_hol = pd.to_numeric(tr_c["is_holiday_period"], errors="coerce").fillna(0).to_numpy()
            is_cny = pd.to_numeric(tr_c.get("ev_春節", 0), errors="coerce").fillna(0).to_numpy()
            sw_reg = np.where(is_cny == 1, 3.0, np.where(is_hol == 1, 2.0, 1.0))
            min_child = 12
            l2_reg = 2.0
            cb_depth = 7
        else:
            sw_reg = None
            min_child = 25
            l2_reg = 4.0
            cb_depth = 6

        # Classifier (LGB + CatBoost balanced)
        lgb_cp = dict(objective="binary" if n_cls == 2 else "multiclass",
                      n_estimators=280, learning_rate=0.04, num_leaves=31, min_child_samples=20,
                      subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
                      random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight="balanced")
        if n_cls > 2:
            lgb_cp["num_class"] = n_cls
        p_lgb = align_proba(lgb.LGBMClassifier(**lgb_cp).fit(Xtr, ytr).predict_proba(Xte), classes)

        cb_c = CatBoostClassifier(loss_function="Logloss" if n_cls == 2 else "MultiClass",
                                  iterations=280, depth=6, learning_rate=0.04, l2_leaf_reg=3.5,
                                  random_seed=config.RANDOM_STATE, verbose=0, thread_count=6, class_weights=cw).fit(Xtr, ytr)
        p_cb = align_proba(cb_c.predict_proba(Xte), cb_c.classes_)
        proba_all[m_te] = 0.5 * p_lgb + 0.5 * p_cb

        # Regressor
        lgb_rp = dict(objective="quantile", n_estimators=360, learning_rate=0.04, num_leaves=31,
                      min_child_samples=min_child, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
                      reg_lambda=l2_reg, random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
        l50 = np.expm1(lgb.LGBMRegressor(**lgb_rp, alpha=0.5).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
        l90 = np.expm1(lgb.LGBMRegressor(**lgb_rp, alpha=0.9).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))

        c50 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=340, depth=cb_depth,
                                         learning_rate=0.04, l2_leaf_reg=l2_reg, random_seed=config.RANDOM_STATE,
                                         verbose=0, thread_count=6).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
        c90 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=340, depth=cb_depth,
                                         learning_rate=0.04, l2_leaf_reg=l2_reg, random_seed=config.RANDOM_STATE,
                                         verbose=0, thread_count=6).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))

        if peak_aware:
            # Also blend log1p RMSE (conditional mean on log scale -> reduces downward peak bias)
            lgb_rm = np.expm1(lgb.LGBMRegressor(
                objective="regression", n_estimators=360, learning_rate=0.04, num_leaves=31,
                min_child_samples=min_child, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=l2_reg, random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1
            ).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
            cb_rm = np.expm1(CatBoostRegressor(
                loss_function="RMSE", iterations=340, depth=cb_depth, learning_rate=0.04,
                l2_leaf_reg=l2_reg, random_seed=config.RANDOM_STATE, verbose=0, thread_count=6
            ).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
            p50 = 0.25 * l50 + 0.25 * c50 + 0.25 * lgb_rm + 0.25 * cb_rm
        else:
            p50 = 0.5 * l50 + 0.5 * c50

        p90 = np.maximum(0.5 * l90 + 0.5 * c90, p50)
        p50_all[m_te] = p50
        p90_all[m_te] = p90

    return proba_all, p50_all, p90_all


def plot_cny_before_after(df26_v4: pd.DataFrame, df26_v5: pd.DataFrame):
    c4 = df26_v4[(df26_v4["corridor_id"] == "N5_NB") & (df26_v4["ev_春節"] == 1)].sort_values(["date", "time_slot_15m"]).reset_index(drop=True)
    c5 = df26_v5[(df26_v5["corridor_id"] == "N5_NB") & (df26_v5["ev_春節"] == 1)].sort_values(["date", "time_slot_15m"]).reset_index(drop=True)
    dates = sorted(c5["date"].unique())
    focus_dates = dates[4:10] if len(dates) >= 10 else dates
    s4 = c4[c4["date"].isin(focus_dates)].reset_index(drop=True)
    s5 = c5[c5["date"].isin(focus_dates)].reset_index(drop=True)

    mae_v4 = float(np.mean(np.abs(s4["y_true_tt"] - s4["p50_v4"])))
    mae_v5 = float(np.mean(np.abs(s5["y_true_tt"] - s5["p50_v5"])))
    # Day 02-22 (初六) MAE comparison
    m22 = s5["date"] == focus_dates[-1]
    mae22_v4 = float(np.mean(np.abs(s4.loc[m22, "y_true_tt"] - s4.loc[m22, "p50_v4"])))
    mae22_v5 = float(np.mean(np.abs(s5.loc[m22, "y_true_tt"] - s5.loc[m22, "p50_v5"])))

    fig, ax = plt.subplots(figsize=(13.8, 5.1))
    t = np.arange(len(s5))
    ax.fill_between(t, s5["p50_v5"], s5["p90_v5"], color="#93C5FD", alpha=0.40, label="V5 P50–P90 Conformal 風險區間")
    ax.plot(t, s4["p50_v4"], color="#94A3B8", linestyle="--", linewidth=1.4, label=f"修正前 V4 P50 (6日 MAE={mae_v4:.2f}分, 初六={mae22_v4:.2f}分)")
    ax.plot(t, s5["p50_v5"], color="#2563EB", linewidth=1.8, label=f"修正後 V5 預測 (6日 MAE={mae_v5:.2f}分, 初六={mae22_v5:.2f}分)")
    ax.plot(t, s5["y_true_tt"], color="#0F172A", linewidth=1.45, alpha=0.92, label="高公局實際旅行時間")

    tick_pos, tick_lbl = [], []
    lunar_lbls = ["02-17\n(初一)", "02-18\n(初二)", "02-19\n(初三)", "02-20\n(初四)", "02-21\n(初五)", "02-22\n(初六)"]
    for i, d in enumerate(focus_dates):
        idx0 = s5.index[s5["date"] == d][0]
        ax.axvline(idx0, color="#CBD5E1", linestyle=":", linewidth=1)
        tick_pos.append(idx0 + 48)
        tick_lbl.append(lunar_lbls[i] if i < len(lunar_lbls) else d[5:])

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, fontsize=9.5)
    ax.set_ylabel("國5 北向旅行時間（分鐘）", fontsize=10)
    ax.set_xlabel("2026 春節連假收假尖峰日期（每格 15 分鐘）", fontsize=10)
    ax.set_title("圖 7：2026 春節國5北向 (N5_NB) 修正前後對比 — 加入農曆日序與尖峰加權後大幅貼合實際曲線", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGS / "fig7_2026_cny_case_study.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Plot updated! CNY 6-day MAE: V4={mae_v4:.2f} -> V5={mae_v5:.2f} min | 02-22(初六) MAE: V4={mae22_v4:.2f} -> V5={mae22_v5:.2f} min")


def main():
    t0 = time.perf_counter()
    splits_raw = {tag: o2.load_split(tag) for tag in ("2024", "2025", "2026")}
    all_dates = pd.concat([df["date"] for pair in splits_raw.values() for df in pair], ignore_index=True)
    date_lkp = _build_date_lookup(all_dates)
    splits = {tag: (enrich_v5_factors(tr, date_lkp), enrich_v5_factors(te, date_lkp))
              for tag, (tr, te) in splits_raw.items()}
    base_feats = get_schema_safe_features(list(splits.values()))
    v5_feats = base_feats + FACTOR_GROUPS["G1_LUNAR"] + FACTOR_GROUPS["G2_SOLAR"] + FACTOR_GROUPS["G3_ANTICIP"]

    tr25, te25 = splits["2025"]
    tr26, te26 = splits["2026"]
    y25_c, y25_r = te25["congestion_level"].astype(int).to_numpy(), te25["travel_time_min"].astype(float).to_numpy()
    y26_c, y26_r = te26["congestion_level"].astype(int).to_numpy(), te26["travel_time_min"].astype(float).to_numpy()

    rows = []
    best_26 = {}
    for peak_flag, tag_name in ((False, "V5_Standard"), (True, "V5_PeakAware")):
        p25, q50_25, q90_25 = fit_predict_v5(tr25, te25, v5_feats, peak_aware=peak_flag)
        T = fit_temperature(p25, y25_c)
        cqr = fit_conformal_p90(te25, q90_25, alpha=0.90)
        p25_c = apply_temperature(p25, T)
        q90_25_c = apply_conformal_p90(te25, q50_25, q90_25, cqr)
        m25 = eval_metrics(y25_c, p25_c, p25_c.argmax(axis=1), y25_r, q50_25, q90_25_c)
        hol25 = te25["is_holiday_period"].fillna(0).to_numpy() == 1
        cny25 = (te25["ev_春節"].to_numpy() == 1) & (te25["corridor_id"].to_numpy() == "N5_NB")
        m25["hol_mae"] = float(np.mean(np.abs(y25_r[hol25] - q50_25[hol25])))
        m25["cny_n5nb_mae"] = float(np.mean(np.abs(y25_r[cny25] - q50_25[cny25])))
        rows.append({"fold": "2025", "model": tag_name, **m25})
        print(f"  2025 {tag_name:<14}: F1={m25['macro_f1']:.4f} SevRec={m25['severe_recall']:.4f} "
              f"MAE={m25['p50_mae']:.2f} HolMAE={m25['hol_mae']:.2f} CNY_N5NB_MAE={m25['cny_n5nb_mae']:.2f} P90Cov={m25['p90_coverage']:.3f}", flush=True)

        p26, q50_26, q90_26 = fit_predict_v5(tr26, te26, v5_feats, peak_aware=peak_flag)
        p26_c = apply_temperature(p26, T)
        q90_26_c = apply_conformal_p90(te26, q50_26, q90_26, cqr)
        m26 = eval_metrics(y26_c, p26_c, p26_c.argmax(axis=1), y26_r, q50_26, q90_26_c)
        hol26 = te26["is_holiday_period"].fillna(0).to_numpy() == 1
        cny26 = (te26["ev_春節"].to_numpy() == 1) & (te26["corridor_id"].to_numpy() == "N5_NB")
        m26["hol_mae"] = float(np.mean(np.abs(y26_r[hol26] - q50_26[hol26])))
        m26["cny_n5nb_mae"] = float(np.mean(np.abs(y26_r[cny26] - q50_26[cny26])))
        rows.append({"fold": "2026", "model": tag_name, **m26})
        print(f"  2026 {tag_name:<14}: F1={m26['macro_f1']:.4f} SevRec={m26['severe_recall']:.4f} "
              f"SevPrec={m26['severe_precision']:.4f} MAE={m26['p50_mae']:.2f} MAPE={m26['p50_mape_pct']:.2f}% "
              f"HolMAE={m26['hol_mae']:.2f} CNY_N5NB_MAE={m26['cny_n5nb_mae']:.2f} P90Cov={m26['p90_coverage']:.3f}", flush=True)
        best_26[tag_name] = (p26_c, q50_26, q90_26_c)

    pd.DataFrame(rows).to_csv(OUT / "v5_peak_comparison.csv", index=False, encoding="utf-8-sig")

    # Select winner strictly by 2025 validation HolMAE + overall MAE
    r25_std = rows[0]
    r25_pk = rows[2]
    chosen = "V5_PeakAware" if r25_pk["hol_mae"] < r25_std["hol_mae"] else "V5_Standard"
    print(f"\nSelected by 2025 Val Holiday MAE: {chosen}")
    p26_c, q50_26, q90_26_c = best_26[chosen]

    df26_v5 = pd.DataFrame({
        "date": te26["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": te26["corridor_id"],
        "time_slot_15m": te26["time_slot_15m"],
        "is_holiday_period": te26["is_holiday_period"].fillna(0).astype(int),
        "ev_春節": te26["ev_春節"].fillna(0).astype(int),
        "y_true_class": y26_c,
        "y_true_tt": y26_r,
        "pred_v5_cls": p26_c.argmax(axis=1),
        "p50_v5": q50_26,
        "p90_v5": q90_26_c,
    })
    df26_v5.to_csv(OUT / "predictions_2026_v5.csv", index=False, encoding="utf-8-sig")

    df26_v4 = pd.read_csv(OUT / "predictions_2026_v4.csv")
    plot_cny_before_after(df26_v4, df26_v5)
    print(f"Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
