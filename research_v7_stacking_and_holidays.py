# -*- coding: utf-8 -*-
"""V7: 2-Year Out-of-Fold (2024 + 2025) Stacking & Per-Holiday Calibration Pipeline.

Covers ALL 6 corridors (N1_NB, N1_SB, N3_NB, N3_SB, N5_NB, N5_SB) on the clean V5 86-feature set.

Strict anti-leakage protocol:
  - Base models are trained independently on 3 walk-forward folds:
      * Fold 2024: train 2023        -> OOF val 2024
      * Fold 2025: train 2023-2024   -> OOF val 2025
      * Fold 2026: train 2023-2025   -> Holdout test 2026
  - Meta-learners (per-corridor Ridge P50, per-corridor Simplex/LogReg classification),
    temperature scaling, per-holiday multiplicative scale s_ev, per-holiday recall-preserving
    class multipliers (w_sev >= 0.95), and group-conditional Conformal P90 are fit STRICTLY
    on the 2-year OOF (2024 + 2025), NEVER on 2026.
  - Evaluated strictly once on 2026 holdout.

Outputs are saved ONLY to outputs/final_report/v7_stacking/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss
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

OUT_DIR = ROOT / "outputs" / "final_report" / "v7_stacking"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_COLS = [
    ("ev_春節", "春節"),
    ("ev_228", "228"),
    ("ev_清明", "清明"),
    ("ev_端午", "端午"),
    ("ev_中秋", "中秋"),
    ("ev_國慶", "國慶"),
]
HOLIDAYS_2026 = ["春節", "228", "清明", "端午", "中秋"]
REG_HEADS = ("lgb_q50", "lgb_rmse", "cb_q50", "cb_rmse", "xgb_q50", "xgb_rmse")
P90_HEADS = ("lgb_q90", "cb_q90", "xgb_q90")
CLS_FAMILIES = ("lgb", "cb", "xgb", "ord")


def assign_event_group(df: pd.DataFrame) -> np.ndarray:
    """Map each row to its mutually exclusive holiday event_group or NON_HOLIDAY."""
    out = np.full(len(df), "NON_HOLIDAY", dtype=object)
    for col, name in EVENT_COLS:
        if col in df.columns:
            m = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy() == 1
            out[m] = name
    return out


# ---------------------------------------------------------------------------
# 1. Base Model Training (4 Diverse Families per Corridor, log1p Q50/RMSE/Q90)
# ---------------------------------------------------------------------------
def fit_corridor_base_families(tr_c: pd.DataFrame, te_c: pd.DataFrame, feats: list[str]) -> dict:
    """Train 4 diverse model families (LGBM, CatBoost, XGBoost, Ordinal) for one corridor."""
    fc = [
        f for f in feats
        if f not in COR_DUMMIES
        and f in tr_c.columns
        and float(pd.to_numeric(tr_c[f], errors="coerce").std(skipna=True) or 0.0) > 1e-8
    ]
    Xtr = tr_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr_c["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr_c["travel_time_min"].astype(float).to_numpy()
    y_log = np.log1p(np.maximum(yreg_tr, 0.0))

    classes = np.unique(ytr)
    n_cls = len(classes)
    sw_bal = compute_sample_weight("balanced", y=ytr)
    cw_list = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

    # --- Family 1: LightGBM ---
    lgb_cp = dict(
        objective="binary" if n_cls == 2 else "multiclass",
        n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=25,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
        random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight="balanced",
    )
    if n_cls > 2:
        lgb_cp["num_class"] = n_cls
    lgb_clf = lgb.LGBMClassifier(**lgb_cp).fit(Xtr, ytr)
    p_lgb = align_proba(lgb_clf.predict_proba(Xte), lgb_clf.classes_)

    lgb_rp = dict(
        n_estimators=340, learning_rate=0.04, num_leaves=31, min_child_samples=25,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
        random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    lgb_q50 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_rp).fit(Xtr, y_log).predict(Xte))
    lgb_rmse = np.expm1(lgb.LGBMRegressor(objective="regression", **lgb_rp).fit(Xtr, y_log).predict(Xte))
    lgb_q90 = np.maximum(
        np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.9, **lgb_rp).fit(Xtr, y_log).predict(Xte)),
        lgb_q50,
    )

    # --- Family 2: CatBoost ---
    cb_clf = CatBoostClassifier(
        loss_function="Logloss" if n_cls == 2 else "MultiClass",
        iterations=280, depth=6, learning_rate=0.04, l2_leaf_reg=4.0,
        random_seed=config.RANDOM_STATE, verbose=0, thread_count=6, class_weights=cw_list,
    ).fit(Xtr, ytr)
    p_cb = align_proba(cb_clf.predict_proba(Xte), cb_clf.classes_)

    cb_rp = dict(
        iterations=320, depth=6, learning_rate=0.04, l2_leaf_reg=4.0,
        random_seed=config.RANDOM_STATE, verbose=0, thread_count=6,
    )
    cb_q50 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.5", **cb_rp).fit(Xtr, y_log).predict(Xte))
    cb_rmse = np.expm1(CatBoostRegressor(loss_function="RMSE", **cb_rp).fit(Xtr, y_log).predict(Xte))
    cb_q90 = np.maximum(
        np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.9", **cb_rp).fit(Xtr, y_log).predict(Xte)),
        cb_q50,
    )

    # --- Family 3: XGBoost ---
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    ytr_idx = np.array([cls_to_idx[int(c)] for c in ytr], dtype=int)
    xgb_clf = xgb.XGBClassifier(
        objective="binary:logistic" if n_cls == 2 else "multi:softprob",
        num_class=None if n_cls == 2 else n_cls,
        n_estimators=280, max_depth=6, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.8, reg_lambda=4.0, min_child_weight=15,
        tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1, verbosity=0,
    )
    xgb_clf.fit(Xtr, ytr_idx, sample_weight=sw_bal)
    p_xgb = align_proba(xgb_clf.predict_proba(Xte), classes)

    xgb_rp = dict(
        n_estimators=320, max_depth=6, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.8, reg_lambda=4.0, min_child_weight=15,
        tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1, verbosity=0,
    )
    xgb_q50 = np.expm1(
        xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.5, **xgb_rp).fit(Xtr, y_log).predict(Xte)
    )
    xgb_rmse = np.expm1(
        xgb.XGBRegressor(objective="reg:squarederror", **xgb_rp).fit(Xtr, y_log).predict(Xte)
    )
    xgb_q90 = np.maximum(
        np.expm1(
            xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.9, **xgb_rp).fit(Xtr, y_log).predict(Xte)
        ),
        xgb_q50,
    )

    # --- Family 4: Ordinal Cumulative Classifier ---
    if n_cls >= 3:
        cum_probs = np.zeros((len(Xte), 3), dtype=float)
        for k_idx, thresh in enumerate((1, 2, 3)):
            yk = (ytr >= thresh).astype(int)
            if yk.sum() < 10:
                cum_probs[:, k_idx] = 0.0
                continue
            m_lgb = lgb.LGBMClassifier(
                objective="binary", n_estimators=260, learning_rate=0.04, num_leaves=31,
                min_child_samples=25, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=3.0, random_state=config.RANDOM_STATE + thresh, n_jobs=-1,
                verbose=-1, class_weight="balanced",
            ).fit(Xtr, yk)
            m_cb = CatBoostClassifier(
                loss_function="Logloss", iterations=240, depth=6, learning_rate=0.04,
                l2_leaf_reg=4.0, random_seed=config.RANDOM_STATE + thresh, verbose=0,
                thread_count=6, auto_class_weights="Balanced",
            ).fit(Xtr, yk)
            cum_probs[:, k_idx] = 0.5 * m_lgb.predict_proba(Xte)[:, 1] + 0.5 * m_cb.predict_proba(Xte)[:, 1]
        cum_probs[:, 1] = np.minimum(cum_probs[:, 1], cum_probs[:, 0])
        cum_probs[:, 2] = np.minimum(cum_probs[:, 2], cum_probs[:, 1])
        p_ord = np.column_stack([
            np.clip(1.0 - cum_probs[:, 0], 0.0, 1.0),
            np.clip(cum_probs[:, 0] - cum_probs[:, 1], 0.0, 1.0),
            np.clip(cum_probs[:, 1] - cum_probs[:, 2], 0.0, 1.0),
            np.clip(cum_probs[:, 2], 0.0, 1.0),
        ])
        p_ord /= np.maximum(p_ord.sum(axis=1, keepdims=True), 1e-8)
    else:
        # For binary corridors (N1/N3), train a regularized shallower cumulative P(y>=1) head
        yk = (ytr >= 1).astype(int)
        m_lgb = lgb.LGBMClassifier(
            objective="binary", n_estimators=240, learning_rate=0.035, num_leaves=15,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_lambda=6.0, random_state=config.RANDOM_STATE + 101, n_jobs=-1,
            verbose=-1, class_weight="balanced",
        ).fit(Xtr, yk)
        m_cb = CatBoostClassifier(
            loss_function="Logloss", iterations=240, depth=5, learning_rate=0.035,
            l2_leaf_reg=6.0, random_seed=config.RANDOM_STATE + 101, verbose=0,
            thread_count=6, auto_class_weights="Balanced",
        ).fit(Xtr, yk)
        p1 = 0.5 * m_lgb.predict_proba(Xte)[:, 1] + 0.5 * m_cb.predict_proba(Xte)[:, 1]
        p_ord = np.zeros((len(Xte), 4), dtype=float)
        p_ord[:, 0] = np.clip(1.0 - p1, 0.0, 1.0)
        p_ord[:, 1] = np.clip(p1, 0.0, 1.0)

    return {
        "cls": {"lgb": p_lgb, "cb": p_cb, "xgb": p_xgb, "ord": p_ord},
        "reg": {
            "lgb_q50": np.maximum(lgb_q50, 0.1),
            "lgb_rmse": np.maximum(lgb_rmse, 0.1),
            "cb_q50": np.maximum(cb_q50, 0.1),
            "cb_rmse": np.maximum(cb_rmse, 0.1),
            "xgb_q50": np.maximum(xgb_q50, 0.1),
            "xgb_rmse": np.maximum(xgb_rmse, 0.1),
        },
        "p90": {
            "lgb_q90": np.maximum(lgb_q90, 0.1),
            "cb_q90": np.maximum(cb_q90, 0.1),
            "xgb_q90": np.maximum(xgb_q90, 0.1),
        },
    }


def run_base_fold(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]) -> dict:
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    out = {
        "cls": {k: np.zeros((n, 4), dtype=float) for k in CLS_FAMILIES},
        "reg": {k: np.zeros(n, dtype=float) for k in REG_HEADS},
        "p90": {k: np.zeros(n, dtype=float) for k in P90_HEADS},
    }
    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        res = fit_corridor_base_families(
            tr.loc[m_tr].reset_index(drop=True),
            te.loc[m_te].reset_index(drop=True),
            feats,
        )
        for k in CLS_FAMILIES:
            out["cls"][k][m_te] = res["cls"][k]
        for k in REG_HEADS:
            out["reg"][k][m_te] = res["reg"][k]
        for k in P90_HEADS:
            out["p90"][k][m_te] = res["p90"][k]
    return out


def concat_fold_preds(p24: dict, p25: dict) -> dict:
    return {
        "cls": {k: np.vstack([p24["cls"][k], p25["cls"][k]]) for k in CLS_FAMILIES},
        "reg": {k: np.concatenate([p24["reg"][k], p25["reg"][k]]) for k in REG_HEADS},
        "p90": {k: np.concatenate([p24["p90"][k], p25["p90"][k]]) for k in P90_HEADS},
    }


def base_average_preds(preds: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    proba = sum(preds["cls"][k] for k in CLS_FAMILIES) / len(CLS_FAMILIES)
    proba /= np.maximum(proba.sum(axis=1, keepdims=True), 1e-8)
    p50 = sum(preds["reg"][k] for k in REG_HEADS) / len(REG_HEADS)
    p90 = np.maximum(sum(preds["p90"][k] for k in P90_HEADS) / len(P90_HEADS), p50)
    return proba, p50, p90


# ---------------------------------------------------------------------------
# 2. 2-Year OOF Meta-Learners (Per Corridor: Ridge P50 + Simplex/LogReg Cls)
# ---------------------------------------------------------------------------
def _build_reg_matrix(preds: dict, mask: np.ndarray) -> np.ndarray:
    return np.column_stack([np.log1p(np.maximum(preds["reg"][k][mask], 0.0)) for k in REG_HEADS])


def fit_ridge_p50_meta(
    df_oof: pd.DataFrame, preds_oof: dict, oof_years: np.ndarray
) -> tuple[dict, np.ndarray]:
    """Fit per-corridor non-negative L2 Ridge meta-learner in log1p space via 2-year LOYO CV."""
    y_log = np.log1p(np.maximum(df_oof["travel_time_min"].astype(float).to_numpy(), 0.0))
    y_true = df_oof["travel_time_min"].astype(float).to_numpy()
    cor_arr = df_oof["corridor_id"].to_numpy()

    meta_models = {}
    oof_stack_p50 = np.zeros(len(df_oof), dtype=float)
    alphas = [1.0, 5.0, 20.0, 100.0, 500.0, 2000.0]

    for cor in sorted(df_oof["corridor_id"].unique()):
        mc = cor_arr == cor
        Xc = _build_reg_matrix(preds_oof, mc)
        yc = y_log[mc]
        yc_raw = y_true[mc]
        yr_c = oof_years[mc]

        best_alpha, best_loyo_mae = 100.0, 1e18
        for alpha in alphas:
            pred_loyo = np.zeros(len(yc), dtype=float)
            for val_yr in (2024, 2025):
                m_tr = yr_c != val_yr
                m_va = yr_c == val_yr
                mdl = Ridge(alpha=alpha, positive=True, fit_intercept=True).fit(Xc[m_tr], yc[m_tr])
                pred_loyo[m_va] = np.expm1(mdl.predict(Xc[m_va]))
            mae = float(np.mean(np.abs(yc_raw - pred_loyo)))
            if mae < best_loyo_mae:
                best_loyo_mae, best_alpha = mae, alpha

        final_mdl = Ridge(alpha=best_alpha, positive=True, fit_intercept=True).fit(Xc, yc)
        # Store strictly out-of-year LOYO predictions for downstream Step 3 calibration!
        loyo_p50 = np.zeros(len(yc), dtype=float)
        for val_yr in (2024, 2025):
            m_tr = yr_c != val_yr
            m_va = yr_c == val_yr
            mdl = Ridge(alpha=best_alpha, positive=True, fit_intercept=True).fit(Xc[m_tr], yc[m_tr])
            loyo_p50[m_va] = np.maximum(np.expm1(mdl.predict(Xc[m_va])), 0.1)
        oof_stack_p50[mc] = loyo_p50

        meta_models[cor] = {
            "model": final_mdl,
            "alpha": best_alpha,
            "loyo_mae": round(best_loyo_mae, 4),
            "coef": {k: round(float(w), 4) for k, w in zip(REG_HEADS, final_mdl.coef_)},
            "intercept": round(float(final_mdl.intercept_), 5),
        }
    return meta_models, oof_stack_p50


def predict_ridge_p50_meta(df: pd.DataFrame, preds: dict, meta_models: dict) -> np.ndarray:
    cor_arr = df["corridor_id"].to_numpy()
    out = np.zeros(len(df), dtype=float)
    for cor, info in meta_models.items():
        mc = cor_arr == cor
        if mc.sum() > 0:
            Xc = _build_reg_matrix(preds, mc)
            out[mc] = np.maximum(np.expm1(info["model"].predict(Xc)), 0.1)
    return out


def _fit_simplex_weights(p_list: list[np.ndarray], y: np.ndarray, reg_l2: float = 0.05) -> np.ndarray:
    """Optimize convex simplex weights over the 4 probability matrices minimizing regularized log-loss."""
    k = len(p_list)
    unif = np.full(k, 1.0 / k)

    def obj(logits_w):
        z = logits_w - np.max(logits_w)
        w = np.exp(z)
        w /= w.sum()
        p = sum(w[i] * p_list[i] for i in range(k))
        p = np.clip(p, 1e-7, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        nll = log_loss(y, p, labels=CLASS_LABELS)
        return nll + reg_l2 * float(np.sum((w - unif) ** 2))

    res = minimize(obj, np.zeros(k), method="BFGS")
    z = res.x - np.max(res.x)
    w = np.exp(z)
    return w / w.sum()


def _apply_simplex(p_list: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    p = sum(w[i] * p_list[i] for i in range(len(w)))
    p = np.clip(p, 1e-7, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def _build_logit_features(preds: dict, mask: np.ndarray, present_classes: np.ndarray) -> np.ndarray:
    cols = []
    for fam in CLS_FAMILIES:
        p = np.clip(preds["cls"][fam][mask][:, present_classes], 1e-6, 1.0 - 1e-6)
        cols.append(np.log(p))
    return np.hstack(cols)


def fit_cls_meta(
    df_oof: pd.DataFrame, preds_oof: dict, oof_years: np.ndarray
) -> tuple[dict, np.ndarray]:
    """Compare Simplex-weighted + Temp vs L2 LogisticRegression(balanced) + Temp per corridor via LOYO CV."""
    y_all = df_oof["congestion_level"].astype(int).to_numpy()
    cor_arr = df_oof["corridor_id"].to_numpy()

    meta_cls = {}
    oof_stack_proba = np.zeros((len(df_oof), 4), dtype=float)

    for cor in sorted(df_oof["corridor_id"].unique()):
        mc = cor_arr == cor
        yc = y_all[mc]
        yr_c = oof_years[mc]
        present = np.unique(yc)
        p_list_all = [preds_oof["cls"][f][mc] for f in CLS_FAMILIES]

        # Candidate 1: Simplex-weighted pooling (+ temperature)
        p_loyo_simplex = np.zeros((len(yc), 4), dtype=float)
        for val_yr in (2024, 2025):
            m_tr = yr_c != val_yr
            m_va = yr_c == val_yr
            w = _fit_simplex_weights([p[m_tr] for p in p_list_all], yc[m_tr], reg_l2=0.05)
            p_tr_b = _apply_simplex([p[m_tr] for p in p_list_all], w)
            T = fit_temperature(p_tr_b, yc[m_tr])
            p_loyo_simplex[m_va] = apply_temperature(_apply_simplex([p[m_va] for p in p_list_all], w), T)

        # Candidate 2: L2 LogisticRegression on log-probabilities (balanced to preserve recall, + Temp)
        X_log_all = _build_logit_features(preds_oof, mc, present)
        best_c, best_lr_sc, p_loyo_lr_best = 0.1, -1e9, None
        for C_val in (0.02, 0.1, 0.5):
            p_loyo_lr = np.zeros((len(yc), 4), dtype=float)
            for val_yr in (2024, 2025):
                m_tr = yr_c != val_yr
                m_va = yr_c == val_yr
                lr = LogisticRegression(C=C_val, class_weight="balanced", max_iter=500, random_state=42)
                lr.fit(X_log_all[m_tr], yc[m_tr])
                p_tr_b = align_proba(lr.predict_proba(X_log_all[m_tr]), lr.classes_)
                T = fit_temperature(p_tr_b, yc[m_tr])
                p_va_b = align_proba(lr.predict_proba(X_log_all[m_va]), lr.classes_)
                p_loyo_lr[m_va] = apply_temperature(p_va_b, T)
            f1_lr = f1_score(yc, p_loyo_lr.argmax(axis=1), labels=present, average="macro", zero_division=0)
            ll_lr = log_loss(yc, np.clip(p_loyo_lr, 1e-7, 1.0), labels=CLASS_LABELS)
            sc = f1_lr - 0.15 * ll_lr
            if sc > best_lr_sc:
                best_lr_sc, best_c, p_loyo_lr_best = sc, C_val, p_loyo_lr

        # Compare Simplex vs LogReg strictly on LOYO CV (macro_f1 - 0.15 * log_loss)
        f1_s = f1_score(yc, p_loyo_simplex.argmax(axis=1), labels=present, average="macro", zero_division=0)
        ll_s = log_loss(yc, np.clip(p_loyo_simplex, 1e-7, 1.0), labels=CLASS_LABELS)
        sc_simplex = f1_s - 0.15 * ll_s

        if best_lr_sc > sc_simplex + 0.002:
            # Fit final LogReg on full 2-year OOF
            lr_final = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, random_state=42)
            lr_final.fit(X_log_all, yc)
            p_tr_full = align_proba(lr_final.predict_proba(X_log_all), lr_final.classes_)
            T_final = fit_temperature(p_tr_full, yc)
            oof_stack_proba[mc] = p_loyo_lr_best
            meta_cls[cor] = {
                "type": "logreg",
                "model": lr_final,
                "present": present,
                "C": best_c,
                "T": round(float(T_final), 4),
                "loyo_f1": round(float(f1_score(yc, p_loyo_lr_best.argmax(axis=1), labels=present, average="macro", zero_division=0)), 4),
                "loyo_ll": round(float(log_loss(yc, np.clip(p_loyo_lr_best, 1e-7, 1.0), labels=CLASS_LABELS)), 4),
            }
        else:
            # Fit final Simplex weights + Temp on full 2-year OOF
            w_final = _fit_simplex_weights(p_list_all, yc, reg_l2=0.05)
            p_tr_full = _apply_simplex(p_list_all, w_final)
            T_final = fit_temperature(p_tr_full, yc)
            oof_stack_proba[mc] = p_loyo_simplex
            meta_cls[cor] = {
                "type": "simplex",
                "weights": w_final,
                "weights_dict": {k: round(float(v), 4) for k, v in zip(CLS_FAMILIES, w_final)},
                "T": round(float(T_final), 4),
                "loyo_f1": round(float(f1_s), 4),
                "loyo_ll": round(float(ll_s), 4),
            }

    return meta_cls, oof_stack_proba


def predict_cls_meta(df: pd.DataFrame, preds: dict, meta_cls: dict) -> np.ndarray:
    cor_arr = df["corridor_id"].to_numpy()
    out = np.zeros((len(df), 4), dtype=float)
    for cor, info in meta_cls.items():
        mc = cor_arr == cor
        if mc.sum() == 0:
            continue
        if info["type"] == "logreg":
            X_log = _build_logit_features(preds, mc, info["present"])
            p_raw = align_proba(info["model"].predict_proba(X_log), info["model"].classes_)
        else:
            p_list = [preds["cls"][f][mc] for f in CLS_FAMILIES]
            p_raw = _apply_simplex(p_list, info["weights"])
        out[mc] = apply_temperature(p_raw, info["T"])
    return out


# ---------------------------------------------------------------------------
# 3. Per-Holiday Residual & Threshold Calibration + Group Conformal P90
# ---------------------------------------------------------------------------
def fit_per_holiday_scale(
    df_oof: pd.DataFrame,
    p50_oof: np.ndarray,
    oof_years: np.ndarray,
) -> tuple[dict, float]:
    """Fit regularized multiplicative scale s_ev (shrunk toward 1.0) per (corridor, event_group)."""
    y_true = df_oof["travel_time_min"].astype(float).to_numpy()
    cor_arr = df_oof["corridor_id"].to_numpy()
    ev_arr = df_oof["event_group"].to_numpy()
    dates_arr = df_oof["date"].dt.strftime("%Y-%m-%d").to_numpy()

    def _compute_scales(mask_fit: np.ndarray, lam_days: float) -> dict:
        scales = {}
        for cor in sorted(np.unique(cor_arr)):
            scales[cor] = {}
            for ev in sorted(np.unique(ev_arr)):
                m = mask_fit & (cor_arr == cor) & (ev_arr == ev)
                if m.sum() < 48:
                    scales[cor][ev] = 1.0
                    continue
                d_g = float(len(np.unique(dates_arr[m])))
                r_raw = float(np.median(y_true[m] / np.maximum(p50_oof[m], 1.0)))
                s_reg = (d_g * r_raw + lam_days * 1.0) / (d_g + lam_days)
                scales[cor][ev] = round(float(np.clip(s_reg, 0.92, 1.08)), 5)
        return scales

    # Select shrinkage strength lam_days via 2-year LOYO CV on OOF
    best_lam, best_mae = 12.0, 1e18
    for lam in (4.0, 8.0, 12.0, 20.0, 40.0, 100.0):
        pred_loyo = p50_oof.copy()
        for val_yr in (2024, 2025):
            sc_map = _compute_scales(oof_years != val_yr, lam)
            m_va = oof_years == val_yr
            for cor, emap in sc_map.items():
                for ev, s_val in emap.items():
                    m = m_va & (cor_arr == cor) & (ev_arr == ev)
                    if m.sum() > 0:
                        pred_loyo[m] = p50_oof[m] * s_val
        mae = float(np.mean(np.abs(y_true - pred_loyo)))
        if mae < best_mae:
            best_mae, best_lam = mae, lam

    final_scales = _compute_scales(np.ones(len(df_oof), dtype=bool), best_lam)
    return final_scales, best_lam


def apply_per_holiday_scale(df: pd.DataFrame, p50: np.ndarray, scales: dict) -> np.ndarray:
    out = p50.copy()
    cor_arr = df["corridor_id"].to_numpy()
    ev_arr = df["event_group"].to_numpy()
    for cor, emap in scales.items():
        for ev, s_val in emap.items():
            m = (cor_arr == cor) & (ev_arr == ev)
            if m.sum() > 0:
                out[m] = p50[m] * float(s_val)
    return out


def fit_per_holiday_thresholds(
    df_oof: pd.DataFrame, proba_oof: np.ndarray, lam_days: float = 10.0
) -> dict:
    """Fit regularized recall-preserving class multiplier (w_sev >= 0.95) per (corridor, event_group)."""
    y_true = df_oof["congestion_level"].astype(int).to_numpy()
    cor_arr = df_oof["corridor_id"].to_numpy()
    ev_arr = df_oof["event_group"].to_numpy()
    dates_arr = df_oof["date"].dt.strftime("%Y-%m-%d").to_numpy()

    mults: dict[str, dict[str, list[float]]] = {}

    for cor in sorted(df_oof["corridor_id"].unique()):
        mults[cor] = {}
        mc = cor_arr == cor
        present_cor = np.unique(y_true[mc])
        is_binary_cor = set(present_cor).issubset({0, 1})

        # Corridor-level baseline multiplier (prior for shrinkage)
        if is_binary_cor:
            best_w_cor, best_sc_cor = 1.0, -1.0
            for w1 in np.linspace(0.95, 1.60, 14):
                pr = (proba_oof[mc] * np.array([1.0, w1, 1.0, 1.0])).argmax(axis=1)
                sc = f1_score(y_true[mc], pr, labels=[0, 1], average="macro", zero_division=0)
                if sc > best_sc_cor:
                    best_sc_cor, best_w_cor = sc, float(w1)
        else:
            best_w_cor, best_sc_cor = 1.0, -1.0
            for ws in np.linspace(0.95, 1.80, 18):
                pr = (proba_oof[mc] * np.array([1.0, 1.0, ws, ws])).argmax(axis=1)
                mf1 = f1_score(y_true[mc], pr, labels=CLASS_LABELS, average="macro", zero_division=0)
                sf1 = f1_score(y_true[mc] >= 2, pr >= 2, zero_division=0)
                sc = mf1 + 0.20 * sf1
                if sc > best_sc_cor:
                    best_sc_cor, best_w_cor = sc, float(ws)

        for ev in sorted(np.unique(ev_arr)):
            m = mc & (ev_arr == ev)
            if m.sum() < 48 or len(np.unique(y_true[m])) <= 1:
                if is_binary_cor:
                    mults[cor][ev] = [1.0, round(best_w_cor, 4), 1.0, 1.0]
                else:
                    mults[cor][ev] = [1.0, 1.0, round(best_w_cor, 4), round(best_w_cor, 4)]
                continue

            d_g = float(len(np.unique(dates_arr[m])))
            yc, pc = y_true[m], proba_oof[m]

            if is_binary_cor:
                best_w_ev, best_sc = best_w_cor, -1.0
                for w1 in np.linspace(0.95, 1.60, 14):
                    pr = (pc * np.array([1.0, w1, 1.0, 1.0])).argmax(axis=1)
                    sc = f1_score(yc, pr, labels=[0, 1], average="macro", zero_division=0)
                    if sc > best_sc:
                        best_sc, best_w_ev = sc, float(w1)
                w_reg = max(0.95, (d_g * best_w_ev + lam_days * best_w_cor) / (d_g + lam_days))
                mults[cor][ev] = [1.0, round(float(w_reg), 4), 1.0, 1.0]
            else:
                best_w_ev, best_sc = best_w_cor, -1.0
                for ws in np.linspace(0.95, 1.80, 18):
                    pr = (pc * np.array([1.0, 1.0, ws, ws])).argmax(axis=1)
                    mf1 = f1_score(yc, pr, labels=CLASS_LABELS, average="macro", zero_division=0)
                    sf1 = f1_score(yc >= 2, pr >= 2, zero_division=0)
                    sc = mf1 + 0.20 * sf1
                    if sc > best_sc:
                        best_sc, best_w_ev = sc, float(ws)
                w_reg = max(0.95, (d_g * best_w_ev + lam_days * best_w_cor) / (d_g + lam_days))
                mults[cor][ev] = [1.0, 1.0, round(float(w_reg), 4), round(float(w_reg), 4)]

    return mults


def apply_per_holiday_thresholds(df: pd.DataFrame, proba: np.ndarray, mults: dict) -> np.ndarray:
    pred = proba.argmax(axis=1).copy()
    cor_arr = df["corridor_id"].to_numpy()
    ev_arr = df["event_group"].to_numpy()
    for cor, emap in mults.items():
        for ev, w in emap.items():
            m = (cor_arr == cor) & (ev_arr == ev)
            if m.sum() > 0:
                pred[m] = (proba[m] * np.asarray(w, dtype=float)).argmax(axis=1)
    return pred


# ---------------------------------------------------------------------------
# 4. Main Pipeline & Strict 2026 Holdout Evaluation
# ---------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    print("=== V7: 2-Year OOF (2024+2025) Stacking & Per-Holiday Calibration ===", flush=True)

    # Load splits & build clean V5 86-feature set
    splits_raw = {tag: o2.load_split(tag) for tag in ("2024", "2025", "2026")}
    all_dates = pd.concat([df["date"] for pair in splits_raw.values() for df in pair], ignore_index=True)
    date_lkp = _build_date_lookup(all_dates)

    splits = {}
    for tag, (tr, te) in splits_raw.items():
        tr_e = enrich_v5_factors(tr, date_lkp)
        te_e = enrich_v5_factors(te, date_lkp)
        tr_e["event_group"] = assign_event_group(tr_e)
        te_e["event_group"] = assign_event_group(te_e)
        splits[tag] = (tr_e, te_e)

    base_feats = get_schema_safe_features(list(splits.values()))
    v5_feats = base_feats + FACTOR_GROUPS["G1_LUNAR"] + FACTOR_GROUPS["G2_SOLAR"] + FACTOR_GROUPS["G3_ANTICIP"]
    print(f"V5 feature set: {len(v5_feats)} features (base={len(base_feats)} + G1/G2/G3={len(v5_feats) - len(base_feats)})", flush=True)

    # Step 1: Train 4 base model families on folds 2024, 2025, 2026
    fold_preds = {}
    for tag in ("2024", "2025", "2026"):
        tf = time.perf_counter()
        tr, te = splits[tag]
        print(f"Training 4 base families on Fold {tag} (tr={len(tr)}, te={len(te)})...", flush=True)
        fold_preds[tag] = run_base_fold(tr, te, v5_feats)
        print(f"  Fold {tag} done in {time.perf_counter() - tf:.1f}s", flush=True)

    # Combine 2024 + 2025 into strict 2-year OOF (NEVER touch 2026!)
    te24, te25, te26 = splits["2024"][1], splits["2025"][1], splits["2026"][1]
    df_oof = pd.concat([te24, te25], ignore_index=True)
    oof_years = np.concatenate([np.full(len(te24), 2024), np.full(len(te25), 2025)])
    preds_oof = concat_fold_preds(fold_preds["2024"], fold_preds["2025"])

    # Step 2: Fit 2-Year OOF Meta-Learners (per corridor)
    print("\n=== Step 2: Fitting 2-Year OOF Meta-Learners (2024+2025 ONLY) ===", flush=True)
    ridge_meta, oof_stack_p50 = fit_ridge_p50_meta(df_oof, preds_oof, oof_years)
    cls_meta, oof_stack_proba = fit_cls_meta(df_oof, preds_oof, oof_years)
    _, _, oof_base_p90 = base_average_preds(preds_oof)
    oof_stack_p90 = np.maximum(oof_base_p90, oof_stack_p50)

    for cor in sorted(ridge_meta):
        rm = ridge_meta[cor]
        cm = cls_meta[cor]
        print(
            f"  {cor}: Ridge(a={rm['alpha']}, loyo_MAE={rm['loyo_mae']:.2f}) | "
            f"Cls({cm['type']}, T={cm['T']}, loyo_F1={cm['loyo_f1']:.4f}, loyo_LL={cm['loyo_ll']:.4f})",
            flush=True,
        )

    # Step 3: Fit Per-Holiday Residual & Threshold Calibration + Group Conformal P90 on 2-Year OOF
    print("\n=== Step 3: Fitting Per-Holiday Calibration & Conformal P90 (2024+2025 ONLY) ===", flush=True)
    hol_scales, best_lam_scale = fit_per_holiday_scale(df_oof, oof_stack_p50, oof_years)
    hol_mults = fit_per_holiday_thresholds(df_oof, oof_stack_proba, lam_days=10.0)
    cqr_offsets = fit_conformal_p90(df_oof, oof_stack_p90, alpha=0.90)
    print(f"  Per-holiday P50 scale shrinkage lambda_days={best_lam_scale}", flush=True)
    print(f"  Conformal P90 offsets (corridor -> hol=0/1): {cqr_offsets}", flush=True)

    # Save fitted meta/calibration parameters for full auditability
    meta_summary = {
        "n_features": len(v5_feats),
        "oof_rows": int(len(df_oof)),
        "holdout_2026_rows": int(len(te26)),
        "ridge_p50_meta": {
            cor: {k: v for k, v in info.items() if k != "model"}
            for cor, info in ridge_meta.items()
        },
        "cls_meta": {
            cor: {k: v for k, v in info.items() if k not in ("model", "weights", "present")}
            for cor, info in cls_meta.items()
        },
        "per_holiday_scale_lambda_days": best_lam_scale,
        "per_holiday_scales": hol_scales,
        "per_holiday_thresholds": hol_mults,
        "conformal_p90_offsets": cqr_offsets,
    }
    (OUT_DIR / "v7_meta_params.json").write_text(
        json.dumps(meta_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Step 4: Strict Single Evaluation on 2026 Holdout
    print("\n=== Step 4: Strict 2026 Holdout Evaluation ===", flush=True)
    preds26 = fold_preds["2026"]

    # Method 1: Base Average
    p26_base_proba, p26_base_p50, p26_base_p90 = base_average_preds(preds26)
    p26_base_cls = p26_base_proba.argmax(axis=1)

    # Method 2: 2-Year OOF Stacking
    p26_stk_proba = predict_cls_meta(te26, preds26, cls_meta)
    p26_stk_cls = p26_stk_proba.argmax(axis=1)
    p26_stk_p50 = predict_ridge_p50_meta(te26, preds26, ridge_meta)
    p26_stk_p90 = np.maximum(p26_base_p90, p26_stk_p50)

    # Method 3: Stacking + Per-Holiday Calibration + Conformal P90
    p26_cal_proba = p26_stk_proba.copy()
    p26_cal_cls = apply_per_holiday_thresholds(te26, p26_cal_proba, hol_mults)
    p26_cal_p50 = apply_per_holiday_scale(te26, p26_stk_p50, hol_scales)
    p26_cal_p90 = apply_conformal_p90(te26, p26_cal_p50, p26_stk_p90, cqr_offsets)

    methods = [
        ("Base_Avg", p26_base_proba, p26_base_cls, p26_base_p50, p26_base_p90),
        ("OOF_Stacking", p26_stk_proba, p26_stk_cls, p26_stk_p50, p26_stk_p90),
        ("Stacking_PerHoliday_Cal", p26_cal_proba, p26_cal_cls, p26_cal_p50, p26_cal_p90),
    ]

    y26_c = te26["congestion_level"].astype(int).to_numpy()
    y26_r = te26["travel_time_min"].astype(float).to_numpy()
    hol26 = te26["is_holiday_period"].fillna(0).to_numpy() == 1
    cor26 = te26["corridor_id"].to_numpy()
    ev26 = te26["event_group"].to_numpy()

    # Build comparison_2026.csv (OVERALL, HOLIDAY, + all 6 corridors)
    comp_rows = []
    slices = [("OVERALL", np.ones(len(te26), dtype=bool)), ("HOLIDAY", hol26)] + [
        (cor, cor26 == cor) for cor in sorted(te26["corridor_id"].unique())
    ]
    for sl_name, mask in slices:
        for m_name, prb, cls_p, q50, q90 in methods:
            met = eval_metrics(y26_c[mask], prb[mask], cls_p[mask], y26_r[mask], q50[mask], q90[mask])
            # For binary corridors (N1/N3), also record binary Macro-F1 over [0, 1]
            if sl_name in ("N1_NB", "N1_SB", "N3_NB", "N3_SB"):
                met["macro_f1_present"] = float(
                    f1_score(y26_c[mask], cls_p[mask], labels=[0, 1], average="macro", zero_division=0)
                )
            else:
                met["macro_f1_present"] = met["macro_f1"]
            comp_rows.append({"slice": sl_name, "method": m_name, **met})

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(OUT_DIR / "comparison_2026.csv", index=False, encoding="utf-8-sig")

    # Build per_holiday_2026.csv (all 5 2026 holidays)
    hol_rows = []
    for ev_name in HOLIDAYS_2026:
        m_ev = ev26 == ev_name
        m_ev_n5 = m_ev & np.isin(cor26, ["N5_NB", "N5_SB"])
        for m_name, prb, cls_p, q50, q90 in methods:
            met = eval_metrics(y26_c[m_ev], prb[m_ev], cls_p[m_ev], y26_r[m_ev], q50[m_ev], q90[m_ev])
            met_n5 = eval_metrics(
                y26_c[m_ev_n5], prb[m_ev_n5], cls_p[m_ev_n5], y26_r[m_ev_n5], q50[m_ev_n5], q90[m_ev_n5]
            )
            hol_rows.append({
                "event": ev_name,
                "method": m_name,
                **met,
                "n5_macro_f1": met_n5["macro_f1"],
                "n5_severe_recall": met_n5["severe_recall"],
                "n5_p50_mae": met_n5["p50_mae"],
                "n5_p50_mape_pct": met_n5["p50_mape_pct"],
            })
    df_hol = pd.DataFrame(hol_rows)
    df_hol.to_csv(OUT_DIR / "per_holiday_2026.csv", index=False, encoding="utf-8-sig")

    # Save row-level predictions_2026.csv
    pred_df = pd.DataFrame({
        "date": te26["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": cor26,
        "time_slot_15m": te26["time_slot_15m"].astype(int),
        "is_holiday_period": hol26.astype(int),
        "event_group": ev26,
        "y_true_class": y26_c,
        "y_true_tt": y26_r,
        "pred_base_cls": p26_base_cls,
        "p50_base": p26_base_p50,
        "p90_base": p26_base_p90,
        "pred_stk_cls": p26_stk_cls,
        "p50_stk": p26_stk_p50,
        "p90_stk": p26_stk_p90,
        "pred_cal_cls": p26_cal_cls,
        "p50_cal": p26_cal_p50,
        "p90_cal": p26_cal_p90,
    })
    for c in range(4):
        pred_df[f"prob_base_c{c}"] = p26_base_proba[:, c]
        pred_df[f"prob_stk_c{c}"] = p26_stk_proba[:, c]
        pred_df[f"prob_cal_c{c}"] = p26_cal_proba[:, c]
    pred_df.to_csv(OUT_DIR / "predictions_2026.csv", index=False, encoding="utf-8-sig")

    # Print concise summary tables
    print("\n--- 2026 Holdout Comparison (OVERALL, HOLIDAY, Corridors) ---", flush=True)
    cols_show = [
        "slice", "method", "macro_f1", "severe_recall", "severe_precision",
        "log_loss", "ece", "p50_mae", "p50_mape_pct", "p90_coverage",
    ]
    print(df_comp[cols_show].to_string(index=False), flush=True)

    print("\n--- 2026 Holdout Per-Holiday Breakdown ---", flush=True)
    hcols = [
        "event", "method", "macro_f1", "severe_recall", "p50_mae",
        "p50_mape_pct", "p90_coverage", "n5_macro_f1", "n5_p50_mae",
    ]
    print(df_hol[hcols].to_string(index=False), flush=True)

    print(f"\nSaved outputs to {OUT_DIR} in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
