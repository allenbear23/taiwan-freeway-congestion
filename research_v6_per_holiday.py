# -*- coding: utf-8 -*-
"""V6 逐連假特化優化管線（涵蓋國道 1、3、5 全線 6 走廊 × 各大連假）。

核心突破：
  1. 嚴格防洩漏（Leave-One-Date-Out + Empirical Bayes 平滑）之「逐連假 × 天序 × 時段」歷史剖面特徵：
     - (corridor, event_code, event_day_index, hour)       -> 同連假第 k 天同小時剖面
     - (corridor, event_code, days_to_event_end, hour)     -> 同連假倒數第 k 天同小時剖面
     - (corridor, days_from_cny_eve, hour)                 -> 春節農曆精確日序（除夕～初六）剖面
     - (corridor, days_from_qingming, hour)                -> 清明節氣正日相對天數剖面
     - (corridor, is_holiday_period, is_last_day_before_work, is_penultimate_holiday, hour)
       -> 收假最後一天 vs 倒數第二天（提前收假）剖面
     註：在 train 計算時扣除「整天 (date)」，絕不讓同日相鄰 15 分鐘時段洩漏！
  2. 雙頭專家架構（Dual-Head Specialist）：
     - All-Day Specialist：全量資料訓練（LGB + CatBoost + Ordinal，含 log1p Quantile + RMSE）
     - Holiday-Only Specialist：僅用連假視窗資料訓練，100% 樹容量專攻各連假差異
     - 連假日由 (1 - α) * AllDay + α * HolidaySpec 融合（α 僅在 2025 驗證集挑選）
  3. 在 2025 驗證集與 2026 未見外部測試集上，逐連假（春節/228/清明/端午/中秋）與逐走廊（N1/N3/N5）驗證。
"""
from __future__ import annotations

import json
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
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score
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
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def add_lodo_holiday_profiles(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """嚴格 Leave-One-Date-Out + Empirical Bayes 平滑之逐連假歷史剖面特徵（零洩漏）。"""
    tr = train.copy()
    te = test.copy()
    for d in (tr, te):
        d["hour_int"] = (pd.to_numeric(d["time_slot_15m"], errors="coerce").fillna(0).astype(int) // 4)
        d["ev_code_int"] = pd.to_numeric(d["event_code"], errors="coerce").fillna(-1).astype(int)
        d["ev_day_int"] = pd.to_numeric(d["event_day_index"], errors="coerce").fillna(-1).astype(int)
        d["ev_end_int"] = pd.to_numeric(d["days_to_event_end"], errors="coerce").fillna(-1).astype(int)
        d["cny_rel_int"] = pd.to_numeric(d["days_from_cny_eve"], errors="coerce").fillna(20).astype(int)
        d["qm_rel_int"] = pd.to_numeric(d["days_from_qingming"], errors="coerce").fillna(20).astype(int)
        d["hol_int"] = pd.to_numeric(d["is_holiday_period"], errors="coerce").fillna(0).astype(int)
        d["last_off_int"] = pd.to_numeric(d["is_last_day_before_work"], errors="coerce").fillna(0).astype(int)
        d["penult_int"] = pd.to_numeric(d["is_penultimate_holiday"], errors="coerce").fillna(0).astype(int)
        d["severe_bin"] = (pd.to_numeric(d["congestion_level"], errors="coerce").fillna(0) >= 2).astype(float)

    # Prior columns already computed leak-free on train
    prior_map = {
        "travel_time_min": "hist_mean_travel",
        "congestion_level": "hist_mean_level",
        "severe_bin": "hist_severe_rate",
    }
    group_specs = [
        ("evday", ["corridor_id", "ev_code_int", "ev_day_int", "hour_int"], 6.0),
        ("evend", ["corridor_id", "ev_code_int", "ev_end_int", "hour_int"], 6.0),
        ("cnyday", ["corridor_id", "cny_rel_int", "hour_int"], 6.0),
        ("qmday", ["corridor_id", "qm_rel_int", "hour_int"], 6.0),
        ("retrole", ["corridor_id", "hol_int", "last_off_int", "penult_int", "hour_int"], 8.0),
    ]

    new_cols: list[str] = []
    for gname, gkeys, m_smooth in group_specs:
        # Aggregate totals across all training dates
        agg_all = tr.groupby(gkeys, sort=False).agg(
            cnt=("travel_time_min", "count"),
            tt_sum=("travel_time_min", "sum"),
            lvl_sum=("congestion_level", "sum"),
            sev_sum=("severe_bin", "sum"),
        ).reset_index()

        # Aggregate per-date totals on train for Leave-One-Date-Out
        agg_day = tr.groupby(["date"] + gkeys, sort=False).agg(
            d_cnt=("travel_time_min", "count"),
            d_tt=("travel_time_min", "sum"),
            d_lvl=("congestion_level", "sum"),
            d_sev=("severe_bin", "sum"),
        ).reset_index()

        tr_m = tr[gkeys + ["date"]].merge(agg_all, on=gkeys, how="left").merge(
            agg_day, on=["date"] + gkeys, how="left"
        )
        te_m = te[gkeys].merge(agg_all, on=gkeys, how="left")

        for tgt, sum_col, d_col, short in (
            ("travel_time_min", "tt_sum", "d_tt", "tt"),
            ("congestion_level", "lvl_sum", "d_lvl", "lvl"),
            ("severe_bin", "sev_sum", "d_sev", "sev"),
        ):
            prior_col = prior_map[tgt]
            p_tr = pd.to_numeric(tr[prior_col], errors="coerce").fillna(tr[tgt].mean()).to_numpy(dtype=float)
            p_te = pd.to_numeric(te[prior_col], errors="coerce").fillna(tr[tgt].mean()).to_numpy(dtype=float)

            # LODO on train
            c_tr = (tr_m["cnt"].fillna(0) - tr_m["d_cnt"].fillna(0)).to_numpy(dtype=float)
            s_tr = (tr_m[sum_col].fillna(0) - tr_m[d_col].fillna(0)).to_numpy(dtype=float)
            val_tr = (s_tr + m_smooth * p_tr) / (c_tr + m_smooth)

            # Full train on test
            c_te = te_m["cnt"].fillna(0).to_numpy(dtype=float)
            s_te = te_m[sum_col].fillna(0).to_numpy(dtype=float)
            val_te = (s_te + m_smooth * p_te) / (c_te + m_smooth)

            cname = f"prof_{gname}_{short}"
            tr[cname] = val_tr
            te[cname] = val_te
            new_cols.append(cname)

    # Also add ratio vs corridor baseline travel time (captures exact surge factor!)
    for d in (tr, te):
        base_tt = pd.to_numeric(d["hist_mean_travel"], errors="coerce").clip(lower=1.0)
        d["prof_evday_surge"] = d["prof_evday_tt"] / base_tt
        d["prof_evend_surge"] = d["prof_evend_tt"] / base_tt
        d["prof_cnyday_surge"] = d["prof_cnyday_tt"] / base_tt
    new_cols.extend(["prof_evday_surge", "prof_evend_surge", "prof_cnyday_surge"])

    # Drop temp helper cols
    tmp_cols = ["hour_int", "ev_code_int", "ev_day_int", "ev_end_int", "cny_rel_int",
                "qm_rel_int", "hol_int", "last_off_int", "penult_int", "severe_bin"]
    tr = tr.drop(columns=tmp_cols)
    te = te.drop(columns=tmp_cols)
    return tr, te, new_cols


def fit_corridor_dual_head(tr_c: pd.DataFrame, te_c: pd.DataFrame, feats: list[str],
                           holiday_only: bool = False):
    """訓練單一走廊模型（All-Day 或 Holiday-Only Specialist）：LGB + CatBoost + Ordinal(N5)。"""
    if holiday_only:
        mask_h = ((pd.to_numeric(tr_c["is_holiday_period"], errors="coerce").fillna(0) == 1) |
                  (pd.to_numeric(tr_c.get("is_window_start", 0), errors="coerce").fillna(0) == 1) |
                  (pd.to_numeric(tr_c.get("is_window_end", 0), errors="coerce").fillna(0) == 1))
        tr_use = tr_c.loc[mask_h].reset_index(drop=True)
    else:
        tr_use = tr_c

    fc = [f for f in feats if f not in COR_DUMMIES and f in tr_use.columns and
          float(pd.to_numeric(tr_use[f], errors="coerce").std(skipna=True) or 0) > 1e-8]
    Xtr = tr_use[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr_use["congestion_level"].astype(int).to_numpy()
    y_log = np.log1p(np.maximum(tr_use["travel_time_min"].astype(float).to_numpy(), 0.0))

    classes = np.unique(ytr)
    n_cls = len(classes)
    cw = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

    # Sample weights for regression
    if holiday_only:
        sw_reg = None
        min_child = 10
        l2_reg = 2.5
        depth_cb = 6
    else:
        is_hol = pd.to_numeric(tr_use["is_holiday_period"], errors="coerce").fillna(0).to_numpy()
        is_cny = pd.to_numeric(tr_use.get("ev_春節", 0), errors="coerce").fillna(0).to_numpy()
        sw_reg = np.where(is_cny == 1, 2.5, np.where(is_hol == 1, 1.8, 1.0))
        min_child = 15
        l2_reg = 3.0
        depth_cb = 6

    # 1. Classifier: LGB + CatBoost (+ Ordinal for 4-class N5)
    lgb_cp = dict(objective="binary" if n_cls == 2 else "multiclass",
                  n_estimators=280, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
                  subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_lambda=l2_reg,
                  random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight="balanced")
    if n_cls > 2:
        lgb_cp["num_class"] = n_cls
    p_lgb = align_proba(lgb.LGBMClassifier(**lgb_cp).fit(Xtr, ytr).predict_proba(Xte), classes)

    cb_c = CatBoostClassifier(loss_function="Logloss" if n_cls == 2 else "MultiClass",
                              iterations=280, depth=depth_cb, learning_rate=0.04, l2_leaf_reg=l2_reg + 1.0,
                              random_seed=config.RANDOM_STATE, verbose=0, thread_count=6, class_weights=cw).fit(Xtr, ytr)
    p_cb = align_proba(cb_c.predict_proba(Xte), cb_c.classes_)

    if n_cls >= 3:
        cum = np.zeros((len(Xte), 3), dtype=float)
        for ki, th in enumerate((1, 2, 3)):
            yk = (ytr >= th).astype(int)
            if yk.sum() < 10:
                continue
            ml = lgb.LGBMClassifier(objective="binary", n_estimators=240, learning_rate=0.04, num_leaves=31,
                                    min_child_samples=min_child, subsample=0.85, subsample_freq=1,
                                    colsample_bytree=0.75, reg_lambda=l2_reg, random_state=42 + th,
                                    n_jobs=-1, verbose=-1, class_weight="balanced").fit(Xtr, yk)
            mc = CatBoostClassifier(loss_function="Logloss", iterations=240, depth=depth_cb, learning_rate=0.04,
                                    l2_leaf_reg=l2_reg + 1.0, random_seed=42 + th, verbose=0, thread_count=6,
                                    auto_class_weights="Balanced").fit(Xtr, yk)
            cum[:, ki] = 0.5 * ml.predict_proba(Xte)[:, 1] + 0.5 * mc.predict_proba(Xte)[:, 1]
        cum[:, 1] = np.minimum(cum[:, 1], cum[:, 0])
        cum[:, 2] = np.minimum(cum[:, 2], cum[:, 1])
        p_ord = np.column_stack([
            np.clip(1.0 - cum[:, 0], 0, 1),
            np.clip(cum[:, 0] - cum[:, 1], 0, 1),
            np.clip(cum[:, 1] - cum[:, 2], 0, 1),
            np.clip(cum[:, 2], 0, 1),
        ])
        p_ord /= np.maximum(p_ord.sum(axis=1, keepdims=True), 1e-8)
        proba = 0.35 * p_lgb + 0.35 * p_cb + 0.30 * p_ord
    else:
        proba = 0.5 * p_lgb + 0.5 * p_cb

    # 2. Regressor: blend log1p Q50 + log1p RMSE (reduces peak bias while keeping low MAE)
    lgb_rp = dict(n_estimators=340, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
                  subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_lambda=l2_reg,
                  random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
    l50 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    lrm = np.expm1(lgb.LGBMRegressor(objective="regression", **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    l90 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.9, **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))

    c50 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=320, depth=depth_cb,
                                     learning_rate=0.04, l2_leaf_reg=l2_reg + 1.0, random_seed=42,
                                     verbose=0, thread_count=6).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    crm = np.expm1(CatBoostRegressor(loss_function="RMSE", iterations=320, depth=depth_cb,
                                     learning_rate=0.04, l2_leaf_reg=l2_reg + 1.0, random_seed=42,
                                     verbose=0, thread_count=6).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    c90 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=320, depth=depth_cb,
                                     learning_rate=0.04, l2_leaf_reg=l2_reg + 1.0, random_seed=42,
                                     verbose=0, thread_count=6).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))

    p50 = 0.30 * l50 + 0.30 * c50 + 0.20 * lrm + 0.20 * crm
    p90 = np.maximum(0.5 * l90 + 0.5 * c90, p50)
    return proba, p50, p90


def run_dual_head_fold(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]):
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    out = {k: [np.zeros((n, 4)), np.zeros(n), np.zeros(n)] for k in ("allday", "holspec")}
    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr.loc[m_tr].reset_index(drop=True), te.loc[m_te].reset_index(drop=True)
        for key, hflag in (("allday", False), ("holspec", True)):
            p, q50, q90 = fit_corridor_dual_head(tr_c, te_c, feats, holiday_only=hflag)
            out[key][0][m_te] = p
            out[key][1][m_te] = q50
            out[key][2][m_te] = q90
    return out


def route_blend(df: pd.DataFrame, dual: dict, alpha_cls: float, alpha_reg: float):
    """非連假 100% 用 All-Day，連假日用 (1 - α) * AllDay + α * HolidaySpec。"""
    is_hol = (pd.to_numeric(df["is_holiday_period"], errors="coerce").fillna(0).to_numpy() == 1)
    p = dual["allday"][0].copy()
    q50 = dual["allday"][1].copy()
    q90 = dual["allday"][2].copy()
    p[is_hol] = (1.0 - alpha_cls) * dual["allday"][0][is_hol] + alpha_cls * dual["holspec"][0][is_hol]
    q50[is_hol] = (1.0 - alpha_reg) * dual["allday"][1][is_hol] + alpha_reg * dual["holspec"][1][is_hol]
    q90[is_hol] = np.maximum((1.0 - alpha_reg) * dual["allday"][2][is_hol] + alpha_reg * dual["holspec"][2][is_hol], q50[is_hol])
    return p, q50, q90


def main():
    t0 = time.perf_counter()
    splits_raw = {tag: o2.load_split(tag) for tag in ("2024", "2025", "2026")}
    all_dates = pd.concat([df["date"] for pair in splits_raw.values() for df in pair], ignore_index=True)
    date_lkp = _build_date_lookup(all_dates)
    splits_v5 = {tag: (enrich_v5_factors(tr, date_lkp), enrich_v5_factors(te, date_lkp))
                 for tag, (tr, te) in splits_raw.items()}
    base_feats = get_schema_safe_features(list(splits_v5.values()))
    v5_feats = base_feats + FACTOR_GROUPS["G1_LUNAR"] + FACTOR_GROUPS["G2_SOLAR"] + FACTOR_GROUPS["G3_ANTICIP"]

    # Add strict LODO per-holiday profiles independently per fold
    splits_v6 = {}
    prof_cols = []
    for tag in ("2025", "2026"):
        tr_e, te_e, prof_cols = add_lodo_holiday_profiles(*splits_v5[tag])
        splits_v6[tag] = (tr_e, te_e)
    v6_feats = v5_feats + prof_cols
    print(f"V6 features: {len(v6_feats)} (V5={len(v5_feats)} + LODO Holiday Profiles={len(prof_cols)})", flush=True)

    # --- 1. 2025 Validation ---
    print("\n=== Step 1: 2025 Validation (All-Day vs Holiday-Specialist Dual-Head) ===", flush=True)
    tr25, te25 = splits_v6["2025"]
    y25_c, y25_r = te25["congestion_level"].astype(int).to_numpy(), te25["travel_time_min"].astype(float).to_numpy()
    hol25 = te25["is_holiday_period"].fillna(0).to_numpy() == 1

    dual25 = run_dual_head_fold(tr25, te25, v6_feats)

    # Search best alpha_cls & alpha_reg strictly on 2025 holiday rows
    best_ac, best_f1 = 0.0, -1.0
    for ac in np.linspace(0.0, 1.0, 11):
        p, _, _ = route_blend(te25, dual25, ac, 0.0)
        sc = f1_score(y25_c[hol25], p[hol25].argmax(axis=1), labels=CLASS_LABELS, average="macro", zero_division=0)
        if sc > best_f1:
            best_f1, best_ac = sc, round(float(ac), 2)

    best_ar, best_mae = 0.0, 1e9
    for ar in np.linspace(0.0, 1.0, 11):
        _, q50, _ = route_blend(te25, dual25, best_ac, ar)
        mae = float(np.mean(np.abs(y25_r[hol25] - q50[hol25])))
        if mae < best_mae:
            best_mae, best_ar = mae, round(float(ar), 2)

    print(f"  2025 Best Dual-Head Routing on Holidays: alpha_cls={best_ac}, alpha_reg={best_ar}", flush=True)

    p25, q50_25, q90_25 = route_blend(te25, dual25, best_ac, best_ar)
    T25 = fit_temperature(p25, y25_c)
    cqr25 = fit_conformal_p90(te25, q90_25, alpha=0.90)
    p25_c = apply_temperature(p25, T25)
    q90_25_c = apply_conformal_p90(te25, q50_25, q90_25, cqr25)

    for lbl, p, q50, q90 in (
        ("2025 V6_AllDay", dual25["allday"][0], dual25["allday"][1], dual25["allday"][2]),
        ("2025 V6_DualHead+CQR", p25_c, q50_25, q90_25_c),
    ):
        m = eval_metrics(y25_c, p, p.argmax(axis=1), y25_r, q50, q90)
        mh = eval_metrics(y25_c[hol25], p[hol25], p[hol25].argmax(axis=1), y25_r[hol25], q50[hol25], q90[hol25])
        print(f"  {lbl:<22} ALL: F1={m['macro_f1']:.4f} SevRec={m['severe_recall']:.4f} MAE={m['p50_mae']:.2f} MAPE={m['p50_mape_pct']:.2f}% P90={m['p90_coverage']:.3f} | "
              f"HOL: F1={mh['macro_f1']:.4f} SevRec={mh['severe_recall']:.4f} MAE={mh['p50_mae']:.2f}", flush=True)

    # --- 2. 2026 Holdout ---
    print("\n=== Step 2: 2026 External Holdout (train 2023-2025, test 2026) ===", flush=True)
    tr26, te26 = splits_v6["2026"]
    y26_c, y26_r = te26["congestion_level"].astype(int).to_numpy(), te26["travel_time_min"].astype(float).to_numpy()
    hol26 = te26["is_holiday_period"].fillna(0).to_numpy() == 1

    dual26 = run_dual_head_fold(tr26, te26, v6_feats)
    p26, q50_26, q90_26 = route_blend(te26, dual26, best_ac, best_ar)
    p26_c = apply_temperature(p26, T25)
    q90_26_c = apply_conformal_p90(te26, q50_26, q90_26, cqr25)

    m26_all = eval_metrics(y26_c, p26_c, p26_c.argmax(axis=1), y26_r, q50_26, q90_26_c)
    m26_hol = eval_metrics(y26_c[hol26], p26_c[hol26], p26_c[hol26].argmax(axis=1), y26_r[hol26], q50_26[hol26], q90_26_c[hol26])
    print(f"  2026 V6_DualHead ALL: F1={m26_all['macro_f1']:.4f} SevRec={m26_all['severe_recall']:.4f} "
          f"SevPrec={m26_all['severe_precision']:.4f} LL={m26_all['log_loss']:.4f} ECE={m26_all['ece']:.4f} "
          f"MAE={m26_all['p50_mae']:.2f} MAPE={m26_all['p50_mape_pct']:.2f}% P90Cov={m26_all['p90_coverage']:.3f}", flush=True)
    print(f"  2026 V6_DualHead HOL: F1={m26_hol['macro_f1']:.4f} SevRec={m26_hol['severe_recall']:.4f} "
          f"SevPrec={m26_hol['severe_precision']:.4f} MAE={m26_hol['p50_mae']:.2f} MAPE={m26_hol['p50_mape_pct']:.2f}% "
          f"P90Cov={m26_hol['p90_coverage']:.3f}", flush=True)

    # Save 2026 V6 predictions
    outp = pd.DataFrame({
        "date": te26["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": te26["corridor_id"],
        "time_slot_15m": te26["time_slot_15m"],
        "is_holiday_period": te26["is_holiday_period"].fillna(0).astype(int),
        "y_true_class": y26_c,
        "y_true_tt": y26_r,
        "pred_v6_cls": p26_c.argmax(axis=1),
        "p50_v6": q50_26,
        "p90_v6": q90_26_c,
    })
    for c in range(4):
        outp[f"prob_v6_c{c}"] = p26_c[:, c]
    for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋"):
        outp[ev] = te26[ev].fillna(0).astype(int)
    outp.to_csv(OUT / "predictions_2026_v6.csv", index=False, encoding="utf-8-sig")

    # Per-holiday comparison: V4 vs V5 vs V6 on 2026
    df_v4 = pd.read_csv(OUT / "predictions_2026_v4.csv")
    df_v5 = pd.read_csv(OUT / "predictions_2026_v5.csv")
    pr4 = df_v4[["prob_v4_c0", "prob_v4_c1", "prob_v4_c2", "prob_v4_c3"]].to_numpy().argmax(axis=1)
    pr5 = df_v5["pred_v5_cls"].to_numpy()
    pr6 = outp["pred_v6_cls"].to_numpy()

    hol_rows = []
    for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋"):
        m = outp[ev].to_numpy() == 1
        m_n5 = m & outp["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
        for ver, pr, q50, q90 in (
            ("V4", pr4, df_v4["p50_v4"].to_numpy(), df_v4["p90_v4"].to_numpy()),
            ("V5", pr5, df_v5["p50_v5"].to_numpy(), df_v5["p90_v5"].to_numpy()),
            ("V6", pr6, q50_26, q90_26_c),
        ):
            hol_rows.append({
                "event": ev.replace("ev_", ""), "version": ver,
                "macro_f1": float(f1_score(y26_c[m], pr[m], labels=CLASS_LABELS, average="macro", zero_division=0)),
                "sev_rec": float(recall_score(y26_c[m] >= 2, pr[m] >= 2, zero_division=0)),
                "sev_prec": float(precision_score(y26_c[m] >= 2, pr[m] >= 2, zero_division=0)),
                "mae_all": float(np.mean(np.abs(y26_r[m] - q50[m]))),
                "mape_all": float(np.mean(np.abs(y26_r[m] - q50[m]) / np.maximum(y26_r[m], 1.0)) * 100.0),
                "n5_mae": float(np.mean(np.abs(y26_r[m_n5] - q50[m_n5]))),
                "p90_cov": float(np.mean(y26_r[m] <= q90[m])),
            })
    df_hol = pd.DataFrame(hol_rows)
    df_hol.to_csv(OUT / "v6_per_holiday_2026.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2026 Per-Holiday Progression (V4 -> V5 -> V6) ===")
    print(df_hol.to_string(index=False))

    # Per-corridor 2026
    cor_rows = []
    for cor in sorted(te26["corridor_id"].unique()):
        mc = te26["corridor_id"].to_numpy() == cor
        m_c = eval_metrics(y26_c[mc], p26_c[mc], pr6[mc], y26_r[mc], q50_26[mc], q90_26_c[mc])
        cor_rows.append({"corridor": cor, **m_c})
    df_cor = pd.DataFrame(cor_rows)
    df_cor.to_csv(OUT / "v6_per_corridor_2026.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2026 Per-Corridor (V6) ===")
    print(df_cor[["corridor", "macro_f1", "severe_recall", "severe_precision", "p50_mae", "p50_mape_pct", "p90_coverage"]].to_string(index=False))
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
