# -*- coding: utf-8 -*-
"""V7 Per-Holiday Specialist Modeling on Clean V5 86-Feature Set (All 6 Corridors).

Strict anti-leakage protocol:
  - Feature set: base 59 schema-safe features + G1_LUNAR (15) + G2_SOLAR (5) + G3_ANTICIP (7) = 86 features.
  - 3 specialist heads per corridor (LGB + CatBoost: balanced clf + log1p Q50/RMSE/Q90 reg):
      * Head A: All-Day model (all training rows)
      * Head B: Holiday-Only Specialist (is_holiday_period==1 or window start/end)
      * Head C: Holiday-Cluster Specialist:
          - Cluster 1 (CNY: ev_春節==1): holiday rows with 4x sample weight on ev_春節==1, deeper trees (depth=7, min_child_samples=10)
          - Cluster 2 (Qingming: ev_清明==1): holiday rows with 4x sample weight on ev_清明==1
          - Cluster 3 (3-day holidays: 228/端午/中秋/國慶): non-CNY/non-Qingming holiday rows
  - Architecture selection (Head A vs Head A+B vs Head A+B+C), blend weights, Temperature Scaling T,
    and Conformal P90 (CQR) are fitted/selected STRICTLY on 2025 validation (train 2023-2024, val 2025).
  - Final out-of-sample evaluation is performed ONCE on 2026 holdout (train 2023-2025, test 2026).

Outputs saved ONLY to outputs/final_report/v7_specialist/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import optimize_v2 as o2  # noqa: E402
from research_v4_full_benchmark import (  # noqa: E402
    CLASS_LABELS,
    COR_DUMMIES,
    align_proba,
    apply_conformal_p90,
    apply_temperature,
    eval_metrics,
    fit_conformal_p90,
    fit_temperature,
    get_schema_safe_features,
)
from research_v5_factors import (  # noqa: E402
    FACTOR_GROUPS,
    _build_date_lookup,
    enrich_v5_factors,
)

OUT = ROOT / "outputs" / "final_report" / "v7_specialist"
OUT.mkdir(parents=True, exist_ok=True)

CLUSTERS = ("cny", "qingming", "3day")
EVENTS_2026 = ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋")


def get_holiday_window_mask(df: pd.DataFrame) -> np.ndarray:
    return (
        (pd.to_numeric(df["is_holiday_period"], errors="coerce").fillna(0).to_numpy() == 1)
        | (pd.to_numeric(df.get("is_window_start", 0), errors="coerce").fillna(0).to_numpy() == 1)
        | (pd.to_numeric(df.get("is_window_end", 0), errors="coerce").fillna(0).to_numpy() == 1)
    )


def get_cluster_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    hol_win = get_holiday_window_mask(df)
    ev_cny = pd.to_numeric(df.get("ev_春節", 0), errors="coerce").fillna(0).to_numpy() == 1
    ev_qm = pd.to_numeric(df.get("ev_清明", 0), errors="coerce").fillna(0).to_numpy() == 1
    return {
        "cny": hol_win & ev_cny,
        "qingming": hol_win & ev_qm,
        "3day": hol_win & (~ev_cny) & (~ev_qm),
        "hol_win": hol_win,
    }


def get_cluster_labels(df: pd.DataFrame) -> np.ndarray:
    masks = get_cluster_masks(df)
    labels = np.full(len(df), "none", dtype=object)
    for k in CLUSTERS:
        labels[masks[k]] = k
    return labels


def fit_predict_head(
    tr_sub: pd.DataFrame,
    te_c: pd.DataFrame,
    feats: list[str],
    sw_cluster: np.ndarray | None = None,
    depth_cb: int = 6,
    min_child_samples: int = 20,
    num_leaves_lgb: int = 31,
    max_depth_lgb: int = -1,
    l2_reg: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train one LGB + CatBoost specialist head (balanced clf + log1p Q50/RMSE/Q90 reg)."""
    fc = [
        f
        for f in feats
        if f not in COR_DUMMIES
        and f in tr_sub.columns
        and float(pd.to_numeric(tr_sub[f], errors="coerce").std(skipna=True) or 0) > 1e-8
    ]
    Xtr = tr_sub[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr_sub["congestion_level"].astype(int).to_numpy()
    y_log = np.log1p(np.maximum(tr_sub["travel_time_min"].astype(float).to_numpy(), 0.0))

    classes = np.unique(ytr)
    n_cls = len(classes)

    # --- 1. Classifier (balanced + optional cluster sample weight) ---
    if n_cls < 2:
        proba = np.zeros((len(Xte), 4), dtype=float)
        proba[:, int(classes[0])] = 1.0
    else:
        if sw_cluster is not None:
            sw_bal = compute_sample_weight("balanced", y=ytr)
            sw_clf = sw_bal * sw_cluster
            lgb_cw = None
            cb_cw = None
        else:
            sw_clf = None
            lgb_cw = "balanced"
            cb_cw = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

        lgb_cp = dict(
            objective="binary" if n_cls == 2 else "multiclass",
            n_estimators=280,
            learning_rate=0.04,
            num_leaves=num_leaves_lgb,
            max_depth=max_depth_lgb,
            min_child_samples=min_child_samples,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=l2_reg,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        if lgb_cw is not None:
            lgb_cp["class_weight"] = lgb_cw
        if n_cls > 2:
            lgb_cp["num_class"] = n_cls

        lgb_clf = lgb.LGBMClassifier(**lgb_cp)
        lgb_clf.fit(Xtr, ytr, sample_weight=sw_clf)
        p_lgb = align_proba(lgb_clf.predict_proba(Xte), lgb_clf.classes_)

        cb_cp = dict(
            loss_function="Logloss" if n_cls == 2 else "MultiClass",
            iterations=280,
            depth=depth_cb,
            learning_rate=0.04,
            l2_leaf_reg=l2_reg + 1.0,
            random_seed=config.RANDOM_STATE,
            verbose=0,
            thread_count=6,
        )
        if cb_cw is not None:
            cb_cp["class_weights"] = cb_cw
        cb_clf = CatBoostClassifier(**cb_cp)
        cb_clf.fit(Xtr, ytr, sample_weight=sw_clf)
        p_cb = align_proba(cb_clf.predict_proba(Xte), cb_clf.classes_)

        proba = 0.5 * p_lgb + 0.5 * p_cb

    # --- 2. Regressors: log1p Q50 + RMSE + Q90 (LGB + CatBoost) ---
    lgb_rp = dict(
        n_estimators=320,
        learning_rate=0.04,
        num_leaves=num_leaves_lgb,
        max_depth=max_depth_lgb,
        min_child_samples=min_child_samples,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=l2_reg,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    l50 = np.expm1(
        lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_rp)
        .fit(Xtr, y_log, sample_weight=sw_cluster)
        .predict(Xte)
    )
    lrm = np.expm1(
        lgb.LGBMRegressor(objective="regression", **lgb_rp)
        .fit(Xtr, y_log, sample_weight=sw_cluster)
        .predict(Xte)
    )
    l90 = np.expm1(
        lgb.LGBMRegressor(objective="quantile", alpha=0.9, **lgb_rp)
        .fit(Xtr, y_log, sample_weight=sw_cluster)
        .predict(Xte)
    )

    cb_rp = dict(
        iterations=300,
        depth=depth_cb,
        learning_rate=0.04,
        l2_leaf_reg=l2_reg + 1.0,
        random_seed=config.RANDOM_STATE,
        verbose=0,
        thread_count=6,
    )
    c50 = np.expm1(
        CatBoostRegressor(loss_function="Quantile:alpha=0.5", **cb_rp)
        .fit(Xtr, y_log, sample_weight=sw_cluster)
        .predict(Xte)
    )
    crm = np.expm1(
        CatBoostRegressor(loss_function="RMSE", **cb_rp)
        .fit(Xtr, y_log, sample_weight=sw_cluster)
        .predict(Xte)
    )
    c90 = np.expm1(
        CatBoostRegressor(loss_function="Quantile:alpha=0.9", **cb_rp)
        .fit(Xtr, y_log, sample_weight=sw_cluster)
        .predict(Xte)
    )

    p50 = 0.30 * l50 + 0.30 * c50 + 0.20 * lrm + 0.20 * crm
    p90 = np.maximum(0.5 * l90 + 0.5 * c90, p50)
    return proba, p50, p90


def run_all_heads_fold(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]) -> dict[str, list[np.ndarray]]:
    """Train Head A, Head B, and Head C (routed by cluster) per corridor for one fold."""
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    heads = {k: [np.zeros((n, 4), dtype=float), np.zeros(n, dtype=float), np.zeros(n, dtype=float)]
             for k in ("A", "B", "C")}

    for cor in corridors:
        t_c = time.perf_counter()
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c = tr.loc[m_tr].reset_index(drop=True)
        te_c = te.loc[m_te].reset_index(drop=True)

        tr_cm = get_cluster_masks(tr_c)
        te_cm = get_cluster_masks(te_c)
        tr_hol = tr_c.loc[tr_cm["hol_win"]].reset_index(drop=True)

        # Head A: All-Day
        pA, q50A, q90A = fit_predict_head(
            tr_c, te_c, feats, sw_cluster=None, depth_cb=6, min_child_samples=25, num_leaves_lgb=31, l2_reg=3.0
        )
        heads["A"][0][m_te] = pA
        heads["A"][1][m_te] = q50A
        heads["A"][2][m_te] = q90A

        # Head B: Holiday-Only Specialist
        pB, q50B, q90B = fit_predict_head(
            tr_hol, te_c, feats, sw_cluster=None, depth_cb=6, min_child_samples=15, num_leaves_lgb=31, l2_reg=2.5
        )
        heads["B"][0][m_te] = pB
        heads["B"][1][m_te] = q50B
        heads["B"][2][m_te] = q90B

        # Head C: Holiday-Cluster Specialist (routed per cluster on test rows; fallback to Head B on non-holiday)
        pC = pB.copy()
        q50C = q50B.copy()
        q90C = q90B.copy()

        # Cluster 1: CNY (4x weight on ev_春節==1, deeper trees: depth=7, min_child_samples=10)
        m_te_cny = te_cm["cny"]
        if m_te_cny.sum() > 0:
            is_cny_h = pd.to_numeric(tr_hol.get("ev_春節", 0), errors="coerce").fillna(0).to_numpy() == 1
            sw_cny = np.where(is_cny_h, 4.0, 1.0)
            p1, q50_1, q90_1 = fit_predict_head(
                tr_hol, te_c.loc[m_te_cny], feats,
                sw_cluster=sw_cny, depth_cb=7, min_child_samples=10,
                num_leaves_lgb=63, max_depth_lgb=7, l2_reg=2.5,
            )
            pC[m_te_cny] = p1
            q50C[m_te_cny] = q50_1
            q90C[m_te_cny] = q90_1

        # Cluster 2: Qingming (4x weight on ev_清明==1)
        m_te_qm = te_cm["qingming"]
        if m_te_qm.sum() > 0:
            is_qm_h = pd.to_numeric(tr_hol.get("ev_清明", 0), errors="coerce").fillna(0).to_numpy() == 1
            sw_qm = np.where(is_qm_h, 4.0, 1.0)
            p2, q50_2, q90_2 = fit_predict_head(
                tr_hol, te_c.loc[m_te_qm], feats,
                sw_cluster=sw_qm, depth_cb=6, min_child_samples=15, num_leaves_lgb=31, l2_reg=2.5,
            )
            pC[m_te_qm] = p2
            q50C[m_te_qm] = q50_2
            q90C[m_te_qm] = q90_2

        # Cluster 3: 3-day holidays (non-CNY / non-Qingming holiday rows)
        m_te_3d = te_cm["3day"]
        if m_te_3d.sum() > 0:
            tr_3d = tr_c.loc[tr_cm["3day"]].reset_index(drop=True)
            p3, q50_3, q90_3 = fit_predict_head(
                tr_3d, te_c.loc[m_te_3d], feats,
                sw_cluster=None, depth_cb=6, min_child_samples=15, num_leaves_lgb=31, l2_reg=2.5,
            )
            pC[m_te_3d] = p3
            q50C[m_te_3d] = q50_3
            q90C[m_te_3d] = q90_3

        heads["C"][0][m_te] = pC
        heads["C"][1][m_te] = q50C
        heads["C"][2][m_te] = q90C
        print(f"    Corridor {cor} (A+B+C1/C2/C3) done in {time.perf_counter() - t_c:.1f}s", flush=True)

    return heads


def apply_ab_routing(df: pd.DataFrame, heads: dict, alpha_cls: float, alpha_reg: float):
    cm = get_cluster_masks(df)
    m = cm["hol_win"]
    p = heads["A"][0].copy()
    q50 = heads["A"][1].copy()
    q90 = heads["A"][2].copy()
    p[m] = (1.0 - alpha_cls) * heads["A"][0][m] + alpha_cls * heads["B"][0][m]
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-8)
    q50[m] = (1.0 - alpha_reg) * heads["A"][1][m] + alpha_reg * heads["B"][1][m]
    q90[m] = np.maximum((1.0 - alpha_reg) * heads["A"][2][m] + alpha_reg * heads["B"][2][m], q50[m])
    return p, q50, q90


def apply_abc_routing(df: pd.DataFrame, heads: dict, weights_cls: dict, weights_reg: dict):
    cm = get_cluster_masks(df)
    p = heads["A"][0].copy()
    q50 = heads["A"][1].copy()
    q90 = heads["A"][2].copy()
    for k in CLUSTERS:
        m = cm[k]
        if m.sum() == 0:
            continue
        wa, wb, wc = weights_cls[k]
        p[m] = wa * heads["A"][0][m] + wb * heads["B"][0][m] + wc * heads["C"][0][m]
        ra, rb, rc = weights_reg[k]
        q50[m] = ra * heads["A"][1][m] + rb * heads["B"][1][m] + rc * heads["C"][1][m]
        q90[m] = np.maximum(ra * heads["A"][2][m] + rb * heads["B"][2][m] + rc * heads["C"][2][m], q50[m])
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-8)
    return p, q50, q90


def tune_ab_on_val(df_val: pd.DataFrame, heads_val: dict) -> tuple[float, float]:
    yc = df_val["congestion_level"].astype(int).to_numpy()
    yr = df_val["travel_time_min"].astype(float).to_numpy()
    m = get_cluster_masks(df_val)["hol_win"]

    best_ac, best_f1 = 0.0, -1.0
    for ac in np.linspace(0.0, 1.0, 21):
        p = (1.0 - ac) * heads_val["A"][0][m] + ac * heads_val["B"][0][m]
        f1 = float(f1_score(yc[m], p.argmax(axis=1), labels=CLASS_LABELS, average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1, best_ac = f1, round(float(ac), 2)

    best_ar, best_mae = 0.0, 1e9
    for ar in np.linspace(0.0, 1.0, 21):
        q50 = (1.0 - ar) * heads_val["A"][1][m] + ar * heads_val["B"][1][m]
        mae = float(np.mean(np.abs(yr[m] - q50)))
        if mae < best_mae:
            best_mae, best_ar = mae, round(float(ar), 2)
    return best_ac, best_ar


def tune_abc_on_val(df_val: pd.DataFrame, heads_val: dict) -> tuple[dict, dict]:
    yc = df_val["congestion_level"].astype(int).to_numpy()
    yr = df_val["travel_time_min"].astype(float).to_numpy()
    cm = get_cluster_masks(df_val)

    # Simplex grid with step 0.1 (66 combinations)
    grid = []
    for i in range(11):
        for j in range(11 - i):
            k = 10 - i - j
            grid.append((round(i / 10.0, 2), round(j / 10.0, 2), round(k / 10.0, 2)))

    w_cls, w_reg = {}, {}
    for cl in CLUSTERS:
        m = cm[cl]
        best_wc, best_f1, best_ll = (1.0, 0.0, 0.0), -1.0, 1e9
        pA, pB, pC = heads_val["A"][0][m], heads_val["B"][0][m], heads_val["C"][0][m]
        for wa, wb, wc in grid:
            p = wa * pA + wb * pB + wc * pC
            p_norm = np.clip(p, 1e-7, 1.0)
            p_norm /= p_norm.sum(axis=1, keepdims=True)
            f1 = float(f1_score(yc[m], p_norm.argmax(axis=1), labels=CLASS_LABELS, average="macro", zero_division=0))
            ll = float(log_loss(yc[m], p_norm, labels=CLASS_LABELS))
            if (f1 > best_f1 + 1e-6) or (abs(f1 - best_f1) <= 1e-6 and ll < best_ll):
                best_f1, best_ll, best_wc = f1, ll, (wa, wb, wc)
        w_cls[cl] = best_wc

        best_wr, best_mae = (1.0, 0.0, 0.0), 1e9
        qA, qB, qC = heads_val["A"][1][m], heads_val["B"][1][m], heads_val["C"][1][m]
        for wa, wb, wc in grid:
            q50 = wa * qA + wb * qB + wc * qC
            mae = float(np.mean(np.abs(yr[m] - q50)))
            if mae < best_mae:
                best_mae, best_wr = mae, (wa, wb, wc)
        w_reg[cl] = best_wr

    return w_cls, w_reg


def build_pred_df(df: pd.DataFrame, proba: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame({
        "date": df["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": df["corridor_id"].to_numpy(),
        "time_slot_15m": df["time_slot_15m"].to_numpy(),
        "is_holiday_period": pd.to_numeric(df["is_holiday_period"], errors="coerce").fillna(0).astype(int).to_numpy(),
        "holiday_cluster": get_cluster_labels(df),
        "y_true_class": df["congestion_level"].astype(int).to_numpy(),
        "y_true_tt": df["travel_time_min"].astype(float).to_numpy(),
        "pred_cls": proba.argmax(axis=1),
        "p50": p50,
        "p90": p90,
    })
    for c in range(4):
        out[f"prob_c{c}"] = proba[:, c]
    for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋", "ev_國慶"):
        out[ev] = pd.to_numeric(df.get(ev, 0), errors="coerce").fillna(0).astype(int).to_numpy()
    return out


def main():
    t0 = time.perf_counter()
    print("=== V7 Per-Holiday Specialist Modeling (Clean V5 86-Feature Set, All 6 Corridors) ===", flush=True)

    # 1. Load and enrich with V5 factors (strictly deterministic D-1 features)
    splits_raw = {tag: o2.load_split(tag) for tag in ("2024", "2025", "2026")}
    all_dates = pd.concat([df["date"] for pair in splits_raw.values() for df in pair], ignore_index=True)
    date_lkp = _build_date_lookup(all_dates)
    splits_v5 = {
        tag: (enrich_v5_factors(tr, date_lkp), enrich_v5_factors(te, date_lkp))
        for tag, (tr, te) in splits_raw.items()
    }
    base_feats = get_schema_safe_features(list(splits_v5.values()))
    v5_feats = base_feats + FACTOR_GROUPS["G1_LUNAR"] + FACTOR_GROUPS["G2_SOLAR"] + FACTOR_GROUPS["G3_ANTICIP"]
    print(f"Features: {len(v5_feats)} (base={len(base_feats)} + G1={len(FACTOR_GROUPS['G1_LUNAR'])} + "
          f"G2={len(FACTOR_GROUPS['G2_SOLAR'])} + G3={len(FACTOR_GROUPS['G3_ANTICIP'])})", flush=True)

    # 2. 2025 Validation (train 2023-2024, val 2025)
    print("\n=== Step 1: 2025 Validation (Train 2023-2024 -> Val 2025) ===", flush=True)
    tr25, te25 = splits_v5["2025"]
    y25_c = te25["congestion_level"].astype(int).to_numpy()
    y25_r = te25["travel_time_min"].astype(float).to_numpy()
    hol25 = pd.to_numeric(te25["is_holiday_period"], errors="coerce").fillna(0).to_numpy() == 1

    heads25 = run_all_heads_fold(tr25, te25, v5_feats)

    # Tune A+B and A+B+C routing weights strictly on 2025 val
    ab_ac, ab_ar = tune_ab_on_val(te25, heads25)
    abc_wc, abc_wr = tune_abc_on_val(te25, heads25)
    print(f"  2025 Tuned Head A+B weights: alpha_cls={ab_ac}, alpha_reg={ab_ar}", flush=True)
    print(f"  2025 Tuned Head A+B+C cls weights (wA,wB,wC): {abc_wc}", flush=True)
    print(f"  2025 Tuned Head A+B+C reg weights (wA,wB,wC): {abc_wr}", flush=True)

    cand25 = {
        "Head_A": (heads25["A"][0], heads25["A"][1], heads25["A"][2]),
        "Head_AB": apply_ab_routing(te25, heads25, ab_ac, ab_ar),
        "Head_ABC": apply_abc_routing(te25, heads25, abc_wc, abc_wr),
    }

    summary_rows = []
    val_scores = {}
    for name, (p, q50, q90) in cand25.items():
        m_ov = eval_metrics(y25_c, p, p.argmax(axis=1), y25_r, q50, q90)
        m_hol = eval_metrics(y25_c[hol25], p[hol25], p[hol25].argmax(axis=1), y25_r[hol25], q50[hol25], q90[hol25])
        summary_rows.append({"split": "2025_val", "model": name, "scope": "OVERALL", **m_ov})
        summary_rows.append({"split": "2025_val", "model": name, "scope": "HOLIDAY", **m_hol})
        # Combined selection score strictly on 2025 val: overall (macro_f1 - 0.01*mape) + holiday (macro_f1 - 0.01*mape)
        score = (m_ov["macro_f1"] - 0.01 * m_ov["p50_mape_pct"]) + (m_hol["macro_f1"] - 0.01 * m_hol["p50_mape_pct"])
        val_scores[name] = score
        print(
            f"  2025 {name:<10} OVERALL: F1={m_ov['macro_f1']:.4f} SevRec={m_ov['severe_recall']:.4f} "
            f"SevPrec={m_ov['severe_precision']:.4f} MAE={m_ov['p50_mae']:.2f} MAPE={m_ov['p50_mape_pct']:.2f}% "
            f"P90={m_ov['p90_coverage']:.3f} | "
            f"HOLIDAY: F1={m_hol['macro_f1']:.4f} SevRec={m_hol['severe_recall']:.4f} "
            f"MAE={m_hol['p50_mae']:.2f} MAPE={m_hol['p50_mape_pct']:.2f}% | score={score:.4f}",
            flush=True,
        )

    winner_name = max(val_scores, key=val_scores.get)
    print(f"\n  >>> Selected Winner on 2025 Validation: {winner_name} (score={val_scores[winner_name]:.4f})", flush=True)

    # Fit Temperature Scaling & Conformal P90 strictly on 2025 val for the selected winner
    p25_w, q50_25_w, q90_25_w = cand25[winner_name]
    T_cal = fit_temperature(p25_w, y25_c)
    cqr_cal = fit_conformal_p90(te25, q90_25_w, alpha=0.90)
    p25_cal = apply_temperature(p25_w, T_cal)
    q90_25_cal = apply_conformal_p90(te25, q50_25_w, q90_25_w, cqr_cal)

    m25_cal_ov = eval_metrics(y25_c, p25_cal, p25_cal.argmax(axis=1), y25_r, q50_25_w, q90_25_cal)
    m25_cal_hol = eval_metrics(
        y25_c[hol25], p25_cal[hol25], p25_cal[hol25].argmax(axis=1), y25_r[hol25], q50_25_w[hol25], q90_25_cal[hol25]
    )
    summary_rows.append({"split": "2025_val", "model": f"{winner_name}+Cal", "scope": "OVERALL", **m25_cal_ov})
    summary_rows.append({"split": "2025_val", "model": f"{winner_name}+Cal", "scope": "HOLIDAY", **m25_cal_hol})
    print(
        f"  2025 {winner_name}+Cal (T={T_cal:.3f}) OVERALL: F1={m25_cal_ov['macro_f1']:.4f} "
        f"LL={m25_cal_ov['log_loss']:.4f} ECE={m25_cal_ov['ece']:.4f} P90={m25_cal_ov['p90_coverage']:.3f}",
        flush=True,
    )

    df_pred25 = build_pred_df(te25, p25_cal, q50_25_w, q90_25_cal)
    df_pred25.to_csv(OUT / "predictions_2025.csv", index=False, encoding="utf-8-sig")

    # 3. 2026 External Holdout (train 2023-2025, test 2026) — evaluated ONCE for the selected winner
    print(f"\n=== Step 2: 2026 Holdout Evaluation for Selected Winner ({winner_name}) ===", flush=True)
    tr26, te26 = splits_v5["2026"]
    y26_c = te26["congestion_level"].astype(int).to_numpy()
    y26_r = te26["travel_time_min"].astype(float).to_numpy()
    hol26 = pd.to_numeric(te26["is_holiday_period"], errors="coerce").fillna(0).to_numpy() == 1

    heads26 = run_all_heads_fold(tr26, te26, v5_feats)

    if winner_name == "Head_A":
        p26_raw, q50_26, q90_26_raw = heads26["A"][0], heads26["A"][1], heads26["A"][2]
    elif winner_name == "Head_AB":
        p26_raw, q50_26, q90_26_raw = apply_ab_routing(te26, heads26, ab_ac, ab_ar)
    else:
        p26_raw, q50_26, q90_26_raw = apply_abc_routing(te26, heads26, abc_wc, abc_wr)

    p26_cal = apply_temperature(p26_raw, T_cal)
    q90_26_cal = apply_conformal_p90(te26, q50_26, q90_26_raw, cqr_cal)
    pr26 = p26_cal.argmax(axis=1)

    m26_ov = eval_metrics(y26_c, p26_cal, pr26, y26_r, q50_26, q90_26_cal)
    m26_hol = eval_metrics(y26_c[hol26], p26_cal[hol26], pr26[hol26], y26_r[hol26], q50_26[hol26], q90_26_cal[hol26])
    summary_rows.append({"split": "2026_holdout", "model": winner_name, "scope": "OVERALL", **m26_ov})
    summary_rows.append({"split": "2026_holdout", "model": winner_name, "scope": "HOLIDAY", **m26_hol})

    print(
        f"  2026 {winner_name} OVERALL: F1={m26_ov['macro_f1']:.4f} SevRec={m26_ov['severe_recall']:.4f} "
        f"SevPrec={m26_ov['severe_precision']:.4f} LL={m26_ov['log_loss']:.4f} ECE={m26_ov['ece']:.4f} "
        f"MAE={m26_ov['p50_mae']:.2f} MAPE={m26_ov['p50_mape_pct']:.2f}% P90Cov={m26_ov['p90_coverage']:.3f}",
        flush=True,
    )
    print(
        f"  2026 {winner_name} HOLIDAY: F1={m26_hol['macro_f1']:.4f} SevRec={m26_hol['severe_recall']:.4f} "
        f"SevPrec={m26_hol['severe_precision']:.4f} MAE={m26_hol['p50_mae']:.2f} "
        f"MAPE={m26_hol['p50_mape_pct']:.2f}% P90Cov={m26_hol['p90_coverage']:.3f}",
        flush=True,
    )

    # Per-corridor 2026
    print("\n--- 2026 Per-Corridor ---", flush=True)
    for cor in sorted(te26["corridor_id"].unique()):
        mc = te26["corridor_id"].to_numpy() == cor
        m_c = eval_metrics(y26_c[mc], p26_cal[mc], pr26[mc], y26_r[mc], q50_26[mc], q90_26_cal[mc])
        summary_rows.append({"split": "2026_holdout", "model": winner_name, "scope": cor, **m_c})
        print(
            f"  {cor:<6}: F1={m_c['macro_f1']:.4f} SevRec={m_c['severe_recall']:.4f} "
            f"SevPrec={m_c['severe_precision']:.4f} MAE={m_c['p50_mae']:.2f} "
            f"MAPE={m_c['p50_mape_pct']:.2f}% P90Cov={m_c['p90_coverage']:.3f}",
            flush=True,
        )

    # Per-holiday 2026
    df_pred26 = build_pred_df(te26, p26_cal, q50_26, q90_26_cal)
    df_pred26.to_csv(OUT / "predictions_2026.csv", index=False, encoding="utf-8-sig")

    hol_rows = []
    ev_to_cluster = {"ev_春節": "cny", "ev_清明": "qingming", "ev_228": "3day", "ev_端午": "3day", "ev_中秋": "3day"}
    for ev in EVENTS_2026:
        m = df_pred26[ev].to_numpy() == 1
        m_n5 = m & df_pred26["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
        has_sev = int((y26_c[m] >= 2).sum()) > 0
        hol_rows.append({
            "event": ev.replace("ev_", ""),
            "cluster": ev_to_cluster[ev],
            "n": int(m.sum()),
            "macro_f1": float(f1_score(y26_c[m], pr26[m], labels=CLASS_LABELS, average="macro", zero_division=0)),
            "severe_recall": float(recall_score(y26_c[m] >= 2, pr26[m] >= 2, zero_division=0)) if has_sev else np.nan,
            "severe_precision": float(precision_score(y26_c[m] >= 2, pr26[m] >= 2, zero_division=0)) if has_sev else np.nan,
            "p50_mae": float(np.mean(np.abs(y26_r[m] - q50_26[m]))),
            "p50_mape_pct": float(np.mean(np.abs(y26_r[m] - q50_26[m]) / np.maximum(y26_r[m], 1.0)) * 100.0),
            "n5_mae": float(np.mean(np.abs(y26_r[m_n5] - q50_26[m_n5]))),
            "p90_coverage": float(np.mean(y26_r[m] <= q90_26_cal[m])),
        })
    df_hol26 = pd.DataFrame(hol_rows)
    df_hol26.to_csv(OUT / "per_holiday_2026.csv", index=False, encoding="utf-8-sig")

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT / "summary_metrics.csv", index=False, encoding="utf-8-sig")

    # Save routing config metadata for reproducibility
    meta = {
        "n_features": len(v5_feats),
        "winner_on_2025_val": winner_name,
        "val_scores": val_scores,
        "ab_weights": {"alpha_cls": ab_ac, "alpha_reg": ab_ar},
        "abc_weights": {"cls": abc_wc, "reg": abc_wr},
        "temperature_T": T_cal,
        "cqr_delta": cqr_cal,
    }
    (OUT / "routing_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n--- 2026 Per-Holiday ---", flush=True)
    print(df_hol26.to_string(index=False), flush=True)
    print(f"\nSaved outputs to {OUT} in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
