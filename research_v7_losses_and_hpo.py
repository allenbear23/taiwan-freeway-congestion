# -*- coding: utf-8 -*-
"""V7 Physics-Based Regression Targets, Loss Diversity & HPO across all 6 corridors (N1/N3/N5).

Strict anti-leakage protocol:
  - Feature set: Clean V5 86 features (59 schema-safe V4 base + G1_LUNAR + G2_SOLAR + G3_ANTICIP).
  - ALL target/loss/hyperparameter choices, temperature scaling T, and conformal P90 shifts
    are selected/fitted STRICTLY on 2025 validation (train 2023-2024, val 2025).
  - Corridor median implied distance for T2/T3 is computed ONLY on each fold's training split.
  - 2026 holdout (train 2023-2025, test 2026) is evaluated strictly out-of-sample once.
  - Outputs saved ONLY to outputs/final_report/v7_hpo/.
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
from sklearn.metrics import f1_score, precision_score, recall_score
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

OUT = ROOT / "outputs" / "final_report" / "v7_hpo"
OUT.mkdir(parents=True, exist_ok=True)
SEED = config.RANDOM_STATE
HOLIDAY_COLS = ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋")


def get_corridor_features(tr_c: pd.DataFrame, feats: list[str]) -> list[str]:
    return [
        f
        for f in feats
        if f not in COR_DUMMIES
        and f in tr_c.columns
        and float(pd.to_numeric(tr_c[f], errors="coerce").std(skipna=True) or 0.0) > 1e-8
    ]


def prep_xy(tr_c: pd.DataFrame, te_c: pd.DataFrame, feats: list[str]):
    fc = get_corridor_features(tr_c, feats)
    Xtr = tr_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    return Xtr, Xte, fc


def analyze_speed_tt_physics(tr25: pd.DataFrame) -> pd.DataFrame:
    """Step 1: Check speed_kmh and travel_time_min relationship in v2_train_2025.parquet."""
    rows = []
    for cor, g in tr25.groupby("corridor_id", sort=True):
        tt = pd.to_numeric(g["travel_time_min"], errors="coerce").to_numpy(dtype=float)
        spd = pd.to_numeric(g["speed_kmh"], errors="coerce").to_numpy(dtype=float)
        lvl = pd.to_numeric(g["congestion_level"], errors="coerce").fillna(0).to_numpy(dtype=int)
        dist = tt * spd / 60.0
        m_free = lvl == 0
        m_cong = lvl >= 1
        rows.append(
            {
                "corridor_id": cor,
                "n": int(len(g)),
                "tt_med": float(np.median(tt)),
                "tt_max": float(np.max(tt)),
                "spd_med": float(np.median(spd)),
                "spd_min": float(np.min(spd)),
                "dist_med_km": float(np.median(dist)),
                "dist_std_km": float(np.std(dist)),
                "dist_p01_km": float(np.percentile(dist, 1)),
                "dist_p99_km": float(np.percentile(dist, 99)),
                "dist_free_med_km": float(np.median(dist[m_free])) if m_free.any() else np.nan,
                "dist_cong_med_km": float(np.median(dist[m_cong])) if m_cong.any() else np.nan,
                "corr_tt_spd": float(np.corrcoef(tt, spd)[0, 1]),
                "corr_tt_inv_spd": float(np.corrcoef(tt, 1.0 / np.clip(spd, 1.0, None))[0, 1]),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "speed_tt_physics_2025.csv", index=False, encoding="utf-8-sig")
    return df


def _fit_cb_huber_centered(
    Xtr: pd.DataFrame,
    y_tr: np.ndarray,
    Xte: pd.DataFrame,
    iterations: int,
    depth: int,
    lr: float,
    l2_reg: float,
    min_data_in_leaf: int,
    delta: float,
) -> np.ndarray:
    """Center y around training median because CatBoost Huber does not support boost_from_average."""
    y_med = float(np.median(y_tr))
    model = CatBoostRegressor(
        loss_function=f"Huber:delta={delta:.4f}",
        iterations=iterations,
        depth=depth,
        learning_rate=lr,
        l2_leaf_reg=l2_reg,
        min_data_in_leaf=min_data_in_leaf,
        random_seed=SEED,
        verbose=0,
        thread_count=6,
    ).fit(Xtr, y_tr - y_med)
    return model.predict(Xte) + y_med


def run_regression_experiment(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    feats: list[str],
    exp_name: str,
    cfg: dict,
) -> np.ndarray:
    """Run one per-corridor regression experiment and return p50 predictions."""
    corridors = sorted(te["corridor_id"].unique())
    p50_all = np.zeros(len(te), dtype=float)
    mode = cfg["mode"]

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr.loc[m_tr], te.loc[m_te]
        Xtr, Xte, _ = prep_xy(tr_c, te_c, feats)
        tt_tr = pd.to_numeric(tr_c["travel_time_min"], errors="coerce").to_numpy(dtype=float)
        spd_tr = pd.to_numeric(tr_c["speed_kmh"], errors="coerce").to_numpy(dtype=float)
        # Strictly train-only median implied distance
        med_dist_km = float(np.median(tt_tr * spd_tr / 60.0))

        lr = cfg.get("lr", 0.04)
        n_est = cfg.get("n_est", 320)
        depth = cfg.get("depth", 6)
        min_child = cfg.get("min_child", 25)
        num_leaves = cfg.get("num_leaves", 31 if depth <= 6 else 48)
        l2_lgb = cfg.get("l2_lgb", 3.0)
        l2_cb = cfg.get("l2_cb", 4.0)

        lgb_common = dict(
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=num_leaves,
            max_depth=depth,
            min_child_samples=min_child,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=l2_lgb,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
        cb_common = dict(
            iterations=n_est,
            depth=depth,
            learning_rate=lr,
            l2_leaf_reg=l2_cb,
            min_data_in_leaf=min_child,
            random_seed=SEED,
            verbose=0,
            thread_count=6,
        )

        if mode == "T1_log1p_q50_rmse":
            y_log = np.log1p(np.maximum(tt_tr, 0.0))
            l_q50 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_common).fit(Xtr, y_log).predict(Xte))
            l_rms = np.expm1(lgb.LGBMRegressor(objective="regression", **lgb_common).fit(Xtr, y_log).predict(Xte))
            c_q50 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.5", **cb_common).fit(Xtr, y_log).predict(Xte))
            c_rms = np.expm1(CatBoostRegressor(loss_function="RMSE", **cb_common).fit(Xtr, y_log).predict(Xte))
            pred = 0.25 * (l_q50 + l_rms + c_q50 + c_rms)

        elif mode == "T2_speed_physics":
            l_rms = lgb.LGBMRegressor(objective="regression", **lgb_common).fit(Xtr, spd_tr).predict(Xte)
            l_mae = lgb.LGBMRegressor(objective="mae", **lgb_common).fit(Xtr, spd_tr).predict(Xte)
            c_rms = CatBoostRegressor(loss_function="RMSE", **cb_common).fit(Xtr, spd_tr).predict(Xte)
            c_mae = CatBoostRegressor(loss_function="MAE", **cb_common).fit(Xtr, spd_tr).predict(Xte)
            pred_spd = np.clip(0.25 * (l_rms + l_mae + c_rms + c_mae), 20.0, 110.0)
            pred = med_dist_km / pred_spd * 60.0

        elif mode == "T3_pace_huber_l1_q50":
            pace_tr = tt_tr / med_dist_km
            delta = float(np.clip(0.5 * np.std(pace_tr), 0.05, 0.25))
            l_hub = lgb.LGBMRegressor(objective="huber", alpha=delta, **lgb_common).fit(Xtr, pace_tr).predict(Xte)
            l_l1 = lgb.LGBMRegressor(objective="mae", **lgb_common).fit(Xtr, pace_tr).predict(Xte)
            l_q50 = lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_common).fit(Xtr, pace_tr).predict(Xte)
            c_hub = _fit_cb_huber_centered(Xtr, pace_tr, Xte, n_est, depth, lr, l2_cb, min_child, delta)
            c_l1 = CatBoostRegressor(loss_function="MAE", **cb_common).fit(Xtr, pace_tr).predict(Xte)
            c_q50 = CatBoostRegressor(loss_function="Quantile:alpha=0.5", **cb_common).fit(Xtr, pace_tr).predict(Xte)
            pred_pace = (l_hub + l_l1 + l_q50 + c_hub + c_l1 + c_q50) / 6.0
            pred = np.maximum(pred_pace * med_dist_km, 1.0)

        elif mode == "T4_log1p_4loss":
            y_log = np.log1p(np.maximum(tt_tr, 0.0))
            delta = float(np.clip(0.5 * np.std(y_log), 0.05, 0.25))
            l_hub = np.expm1(lgb.LGBMRegressor(objective="huber", alpha=delta, **lgb_common).fit(Xtr, y_log).predict(Xte))
            l_l1 = np.expm1(lgb.LGBMRegressor(objective="mae", **lgb_common).fit(Xtr, y_log).predict(Xte))
            l_q50 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_common).fit(Xtr, y_log).predict(Xte))
            l_q55 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.55, **lgb_common).fit(Xtr, y_log).predict(Xte))

            c_hub = np.expm1(_fit_cb_huber_centered(Xtr, y_log, Xte, n_est, depth, lr, l2_cb, min_child, delta))
            c_l1 = np.expm1(CatBoostRegressor(loss_function="MAE", **cb_common).fit(Xtr, y_log).predict(Xte))
            c_q50 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.5", **cb_common).fit(Xtr, y_log).predict(Xte))
            c_q55 = np.expm1(CatBoostRegressor(loss_function="Quantile:alpha=0.55", **cb_common).fit(Xtr, y_log).predict(Xte))

            w = cfg.get("weights", (0.25, 0.25, 0.25, 0.25))
            pred_lgb = w[0] * l_hub + w[1] * l_l1 + w[2] * l_q50 + w[3] * l_q55
            pred_cb = w[0] * c_hub + w[1] * c_l1 + w[2] * c_q50 + w[3] * c_q55
            pred = 0.5 * pred_lgb + 0.5 * pred_cb
        else:
            raise ValueError(f"Unknown mode: {mode}")

        p50_all[m_te] = np.maximum(pred, 1.0)
    return p50_all


def fit_predict_p90(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], p50: np.ndarray, cfg: dict) -> np.ndarray:
    """Train per-corridor Q90 (LGB + CatBoost on log1p) matching the winning regression HPO."""
    corridors = sorted(te["corridor_id"].unique())
    p90_all = np.zeros(len(te), dtype=float)
    lr = cfg.get("lr", 0.03)
    n_est = cfg.get("n_est", 450)
    depth = cfg.get("depth", 6)
    min_child = cfg.get("min_child", 18)
    num_leaves = cfg.get("num_leaves", 31 if depth <= 6 else 48)
    l2_lgb = cfg.get("l2_lgb", 3.0)
    l2_cb = cfg.get("l2_cb", 4.0)

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr.loc[m_tr], te.loc[m_te]
        Xtr, Xte, _ = prep_xy(tr_c, te_c, feats)
        y_log = np.log1p(np.maximum(pd.to_numeric(tr_c["travel_time_min"], errors="coerce").to_numpy(dtype=float), 0.0))

        l90 = np.expm1(
            lgb.LGBMRegressor(
                objective="quantile",
                alpha=0.9,
                n_estimators=n_est,
                learning_rate=lr,
                num_leaves=num_leaves,
                max_depth=depth,
                min_child_samples=min_child,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=l2_lgb,
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            )
            .fit(Xtr, y_log)
            .predict(Xte)
        )
        c90 = np.expm1(
            CatBoostRegressor(
                loss_function="Quantile:alpha=0.9",
                iterations=n_est,
                depth=depth,
                learning_rate=lr,
                l2_leaf_reg=l2_cb,
                min_data_in_leaf=min_child,
                random_seed=SEED,
                verbose=0,
                thread_count=6,
            )
            .fit(Xtr, y_log)
            .predict(Xte)
        )
        p90_all[m_te] = np.maximum(0.5 * l90 + 0.5 * c90, p50[m_te])
    return p90_all


def fit_classifier_families(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    feats: list[str],
    lr: float,
    n_est: int,
    depth: int,
    min_child: int,
    include_ord_xgb: bool = True,
) -> dict[str, np.ndarray]:
    """Fit per-corridor classifier families (LGB, CB, Ordinal, XGB) and return raw probability arrays."""
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    fams = ("lgb", "cb", "ord", "xgb") if include_ord_xgb else ("lgb", "cb")
    out = {k: np.zeros((n, 4), dtype=float) for k in fams}
    num_leaves = 31 if depth <= 6 else 48

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr.loc[m_tr], te.loc[m_te]
        Xtr, Xte, _ = prep_xy(tr_c, te_c, feats)
        ytr = tr_c["congestion_level"].astype(int).to_numpy()
        classes = np.unique(ytr)
        n_cls = len(classes)
        cw_list = compute_class_weight("balanced", classes=classes, y=ytr).tolist()
        sw_bal = compute_sample_weight("balanced", y=ytr)

        # 1. LightGBM
        lgb_cp = dict(
            objective="binary" if n_cls == 2 else "multiclass",
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=num_leaves,
            max_depth=depth,
            min_child_samples=min_child,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
            class_weight="balanced",
        )
        if n_cls > 2:
            lgb_cp["num_class"] = n_cls
        m_lgb = lgb.LGBMClassifier(**lgb_cp).fit(Xtr, ytr)
        p_lgb = align_proba(m_lgb.predict_proba(Xte), m_lgb.classes_)
        out["lgb"][m_te] = p_lgb

        # 2. CatBoost MultiClass / Logloss
        m_cb = CatBoostClassifier(
            loss_function="Logloss" if n_cls == 2 else "MultiClass",
            iterations=n_est,
            depth=depth,
            learning_rate=lr,
            l2_leaf_reg=4.0,
            min_data_in_leaf=min_child,
            random_seed=SEED,
            verbose=0,
            thread_count=6,
            class_weights=cw_list,
        ).fit(Xtr, ytr)
        p_cb = align_proba(m_cb.predict_proba(Xte), m_cb.classes_)
        out["cb"][m_te] = p_cb

        if not include_ord_xgb:
            continue

        # 3. Ordinal cumulative classifier (LGB + CatBoost) for 4-class corridors
        if n_cls >= 3:
            cum_probs = np.zeros((len(Xte), 3), dtype=float)
            for k_idx, thresh in enumerate((1, 2, 3)):
                yk = (ytr >= thresh).astype(int)
                if yk.sum() < 10:
                    cum_probs[:, k_idx] = 0.0
                    continue
                ol = lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=n_est,
                    learning_rate=lr,
                    num_leaves=num_leaves,
                    max_depth=depth,
                    min_child_samples=min_child,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=3.0,
                    random_state=SEED + thresh,
                    n_jobs=-1,
                    verbose=-1,
                    class_weight="balanced",
                ).fit(Xtr, yk)
                oc = CatBoostClassifier(
                    loss_function="Logloss",
                    iterations=n_est,
                    depth=depth,
                    learning_rate=lr,
                    l2_leaf_reg=4.0,
                    min_data_in_leaf=min_child,
                    random_seed=SEED + thresh,
                    verbose=0,
                    thread_count=6,
                    auto_class_weights="Balanced",
                ).fit(Xtr, yk)
                cum_probs[:, k_idx] = 0.5 * ol.predict_proba(Xte)[:, 1] + 0.5 * oc.predict_proba(Xte)[:, 1]
            cum_probs[:, 1] = np.minimum(cum_probs[:, 1], cum_probs[:, 0])
            cum_probs[:, 2] = np.minimum(cum_probs[:, 2], cum_probs[:, 1])
            p_ord = np.zeros((len(Xte), 4), dtype=float)
            p_ord[:, 0] = np.clip(1.0 - cum_probs[:, 0], 0.0, 1.0)
            p_ord[:, 1] = np.clip(cum_probs[:, 0] - cum_probs[:, 1], 0.0, 1.0)
            p_ord[:, 2] = np.clip(cum_probs[:, 1] - cum_probs[:, 2], 0.0, 1.0)
            p_ord[:, 3] = np.clip(cum_probs[:, 2], 0.0, 1.0)
            p_ord /= np.maximum(p_ord.sum(axis=1, keepdims=True), 1e-8)
        else:
            p_ord = 0.5 * p_lgb + 0.5 * p_cb
        out["ord"][m_te] = p_ord

        # 4. XGBoost
        cls_to_idx = {int(c): i for i, c in enumerate(classes)}
        ytr_idx = np.array([cls_to_idx[int(c)] for c in ytr], dtype=int)
        m_xgb = xgb.XGBClassifier(
            objective="binary:logistic" if n_cls == 2 else "multi:softprob",
            num_class=None if n_cls == 2 else n_cls,
            n_estimators=n_est,
            max_depth=depth,
            learning_rate=lr,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=4.0,
            min_child_weight=max(10, min_child),
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1,
            verbosity=0,
        )
        m_xgb.fit(Xtr, ytr_idx, sample_weight=sw_bal)
        p_xgb = align_proba(m_xgb.predict_proba(Xte), classes)
        out["xgb"][m_te] = p_xgb

    return out


def blend_clf_probs(fams: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    p = np.zeros_like(next(iter(fams.values())))
    wsum = 0.0
    for k, w in weights.items():
        if w > 0:
            p += w * fams[k]
            wsum += w
    p /= max(wsum, 1e-8)
    return p


def reg_summary(y_true: np.ndarray, pred: np.ndarray, te: pd.DataFrame) -> dict:
    hol = pd.to_numeric(te["is_holiday_period"], errors="coerce").fillna(0).to_numpy() == 1
    m_west = te["corridor_id"].isin(["N1_NB", "N1_SB", "N3_NB", "N3_SB"]).to_numpy()
    m_n5 = ~m_west
    return {
        "p50_mae": float(np.mean(np.abs(y_true - pred))),
        "p50_mape_pct": float(np.mean(np.abs(y_true - pred) / np.maximum(y_true, 1.0)) * 100.0),
        "hol_mae": float(np.mean(np.abs(y_true[hol] - pred[hol]))),
        "hol_mape_pct": float(np.mean(np.abs(y_true[hol] - pred[hol]) / np.maximum(y_true[hol], 1.0)) * 100.0),
        "west_mae": float(np.mean(np.abs(y_true[m_west] - pred[m_west]))),
        "n5_mae": float(np.mean(np.abs(y_true[m_n5] - pred[m_n5]))),
        "n5_mape_pct": float(np.mean(np.abs(y_true[m_n5] - pred[m_n5]) / np.maximum(y_true[m_n5], 1.0)) * 100.0),
    }


def clf_summary(y_cls: np.ndarray, proba: np.ndarray, te: pd.DataFrame) -> dict:
    hol = pd.to_numeric(te["is_holiday_period"], errors="coerce").fillna(0).to_numpy() == 1
    m_west = te["corridor_id"].isin(["N1_NB", "N1_SB", "N3_NB", "N3_SB"]).to_numpy()
    m_n5 = ~m_west
    pr = proba.argmax(axis=1)
    dummy_r = np.ones(len(y_cls), dtype=float)
    m_all = eval_metrics(y_cls, proba, pr, dummy_r, dummy_r, dummy_r)
    m_hol = eval_metrics(y_cls[hol], proba[hol], pr[hol], dummy_r[hol], dummy_r[hol], dummy_r[hol])
    return {
        "macro_f1": m_all["macro_f1"],
        "severe_recall": m_all["severe_recall"],
        "severe_precision": m_all["severe_precision"],
        "severe_f1": m_all["severe_f1"],
        "log_loss": m_all["log_loss"],
        "ece": m_all["ece"],
        "hol_macro_f1": m_hol["macro_f1"],
        "hol_severe_recall": m_hol["severe_recall"],
        "west_f1": float(f1_score(y_cls[m_west], pr[m_west], labels=[0, 1], average="macro", zero_division=0)),
        "n5_f1": float(f1_score(y_cls[m_n5], pr[m_n5], labels=CLASS_LABELS, average="macro", zero_division=0)),
    }


def main():
    t0 = time.perf_counter()
    print("=== Loading Splits & Building Clean V5 86-Feature Set ===", flush=True)
    splits_raw = {tag: o2.load_split(tag) for tag in ("2024", "2025", "2026")}
    all_dates = pd.concat([df["date"] for pair in splits_raw.values() for df in pair], ignore_index=True)
    date_lkp = _build_date_lookup(all_dates)
    splits = {
        tag: (enrich_v5_factors(tr, date_lkp), enrich_v5_factors(te, date_lkp))
        for tag, (tr, te) in splits_raw.items()
    }
    base_feats = get_schema_safe_features(list(splits.values()))
    v5_feats = base_feats + FACTOR_GROUPS["G1_LUNAR"] + FACTOR_GROUPS["G2_SOLAR"] + FACTOR_GROUPS["G3_ANTICIP"]
    print(f"V5 feature count: {len(v5_feats)} (expected 86)", flush=True)

    tr25, te25 = splits["2025"]
    tr26, te26 = splits["2026"]
    y25_c = te25["congestion_level"].astype(int).to_numpy()
    y25_r = te25["travel_time_min"].astype(float).to_numpy()
    y26_c = te26["congestion_level"].astype(int).to_numpy()
    y26_r = te26["travel_time_min"].astype(float).to_numpy()

    # =========================================================================
    # Step 1: Physics check on v2_train_2025.parquet
    # =========================================================================
    print("\n=== Step 1: Speed vs Travel-Time Physics Check (v2_train_2025) ===", flush=True)
    df_phys = analyze_speed_tt_physics(tr25)
    print(df_phys.to_string(index=False), flush=True)

    # =========================================================================
    # Step 2A & 2B: 2025 Validation Ablation (or resume from existing ablation_2025.csv)
    # =========================================================================
    resume = "--resume-from-ablation" in sys.argv and (OUT / "ablation_2025.csv").exists()
    reg_configs = {
        "T1_Log1p_Q50_RMSE_Base": dict(mode="T1_log1p_q50_rmse", lr=0.04, n_est=320, depth=6, min_child=25),
        "T2_Speed_Physics": dict(mode="T2_speed_physics", lr=0.04, n_est=320, depth=6, min_child=25),
        "T3_Pace_Huber_L1_Q50": dict(mode="T3_pace_huber_l1_q50", lr=0.04, n_est=320, depth=6, min_child=25),
        "T4_Log1p_4Loss_mc10_d6": dict(mode="T4_log1p_4loss", lr=0.03, n_est=450, depth=6, min_child=10),
        "T4_Log1p_4Loss_mc10_d7": dict(mode="T4_log1p_4loss", lr=0.03, n_est=450, depth=7, min_child=10),
        "T4_Log1p_4Loss_mc18_d6": dict(mode="T4_log1p_4loss", lr=0.03, n_est=450, depth=6, min_child=18),
        "T4_Log1p_4Loss_mc18_d7": dict(mode="T4_log1p_4loss", lr=0.03, n_est=450, depth=7, min_child=18),
    }
    clf_runs = {
        "base": dict(lr=0.04, n_est=280, depth=6, min_child=25, include_ord_xgb=False),
        "hpo_d6_mc18": dict(lr=0.03, n_est=450, depth=6, min_child=18, include_ord_xgb=True),
        "hpo_d7_mc10": dict(lr=0.03, n_est=450, depth=7, min_child=10, include_ord_xgb=True),
    }
    clf_candidates = {
        "C1_V5Base_LGB_CB": ("base", {"lgb": 0.50, "cb": 0.50}),
        "C2_LGB_CB_450_d6_mc18": ("hpo_d6_mc18", {"lgb": 0.50, "cb": 0.50}),
        "C3_LGB_CB_ORD_450_d6_mc18": ("hpo_d6_mc18", {"lgb": 0.35, "cb": 0.35, "ord": 0.30}),
        "C4_LGB_CB_ORD_XGB_450_d6_mc18": ("hpo_d6_mc18", {"lgb": 0.25, "cb": 0.25, "ord": 0.25, "xgb": 0.25}),
        "C5_CB_ORD_XGB_450_d6_mc18": ("hpo_d6_mc18", {"cb": 0.35, "ord": 0.35, "xgb": 0.30}),
        "C6_LGB_CB_ORD_450_d7_mc10": ("hpo_d7_mc10", {"lgb": 0.35, "cb": 0.35, "ord": 0.30}),
        "C7_LGB_CB_ORD_XGB_450_d7_mc10": ("hpo_d7_mc10", {"lgb": 0.25, "cb": 0.25, "ord": 0.25, "xgb": 0.25}),
        "C8_CB_ORD_XGB_450_d7_mc10": ("hpo_d7_mc10", {"cb": 0.35, "ord": 0.35, "xgb": 0.30}),
    }

    if resume:
        print("\n=== Resuming from existing ablation_2025.csv ===", flush=True)
        df_ab = pd.read_csv(OUT / "ablation_2025.csv")
        df_ab_reg = df_ab[df_ab["task"] == "regression"].set_index("exp")
        df_ab_clf = df_ab[df_ab["task"] == "classification"].set_index("exp")
        reg_metrics_25 = {k: df_ab_reg.loc[k].dropna().to_dict() for k in reg_configs if k in df_ab_reg.index}
        clf_metrics_25 = {k: df_ab_clf.loc[k].dropna().to_dict() for k in clf_candidates if k in df_ab_clf.index}
        base_mae = reg_metrics_25["T1_Log1p_Q50_RMSE_Base"]["p50_mae"]
        base_mape = reg_metrics_25["T1_Log1p_Q50_RMSE_Base"]["p50_mape_pct"]
        best_reg_name = min(
            reg_metrics_25.keys(),
            key=lambda k: (reg_metrics_25[k]["p50_mae"] / base_mae) + (reg_metrics_25[k]["p50_mape_pct"] / base_mape),
        )
        best_clf_name = max(clf_metrics_25.keys(), key=lambda k: clf_metrics_25[k]["macro_f1"])
        best_reg_cfg = reg_configs[best_reg_name]
        best_clf_run, best_clf_weights = clf_candidates[best_clf_name]
        best_clf_rcfg = clf_runs[best_clf_run]
        print(f"  --> Selected Regression (2025 val): {best_reg_name}", flush=True)
        print(f"  --> Selected Classification (2025 val): {best_clf_name}", flush=True)
        p50_25_best = run_regression_experiment(tr25, te25, v5_feats, best_reg_name, best_reg_cfg)
        fams_25_best = fit_classifier_families(tr25, te25, v5_feats, **best_clf_rcfg)
        p25_best = blend_clf_probs(fams_25_best, best_clf_weights)
    else:
        print("\n=== Step 2A: 2025 Validation - Regression Benchmark (All 6 Corridors) ===", flush=True)
        ablation_rows = []
        reg_preds_25 = {}
        reg_metrics_25 = {}
        for name, cfg in reg_configs.items():
            ts = time.perf_counter()
            p50 = run_regression_experiment(tr25, te25, v5_feats, name, cfg)
            ms = reg_summary(y25_r, p50, te25)
            reg_preds_25[name] = p50
            reg_metrics_25[name] = ms
            ablation_rows.append({"task": "regression", "exp": name, **ms})
            print(
                f"  {name:<26}: MAE={ms['p50_mae']:.3f} MAPE={ms['p50_mape_pct']:.2f}% | "
                f"HOL MAE={ms['hol_mae']:.3f} MAPE={ms['hol_mape_pct']:.2f}% | "
                f"West={ms['west_mae']:.2f} N5={ms['n5_mae']:.2f} ({ms['n5_mape_pct']:.2f}%) [{time.perf_counter()-ts:.1f}s]",
                flush=True,
            )

        base_mae = reg_metrics_25["T1_Log1p_Q50_RMSE_Base"]["p50_mae"]
        base_mape = reg_metrics_25["T1_Log1p_Q50_RMSE_Base"]["p50_mape_pct"]
        best_reg_name = min(
            reg_metrics_25.keys(),
            key=lambda k: (reg_metrics_25[k]["p50_mae"] / base_mae) + (reg_metrics_25[k]["p50_mape_pct"] / base_mape),
        )
        best_reg_cfg = reg_configs[best_reg_name]
        p50_25_best = reg_preds_25[best_reg_name]
        print(f"  --> Selected Regression (2025 val): {best_reg_name}", flush=True)

        print("\n=== Step 2B: 2025 Validation - Classification Benchmark (All 6 Corridors) ===", flush=True)
        fam_probs_25 = {}
        for rname, rcfg in clf_runs.items():
            ts = time.perf_counter()
            fam_probs_25[rname] = fit_classifier_families(tr25, te25, v5_feats, **rcfg)
            print(f"  Fitted classifier suite '{rname}' in {time.perf_counter()-ts:.1f}s", flush=True)

        clf_preds_25 = {}
        clf_metrics_25 = {}
        for cname, (rname, wdict) in clf_candidates.items():
            p = blend_clf_probs(fam_probs_25[rname], wdict)
            ms = clf_summary(y25_c, p, te25)
            clf_preds_25[cname] = p
            clf_metrics_25[cname] = ms
            ablation_rows.append({"task": "classification", "exp": cname, **ms})
            print(
                f"  {cname:<30}: F1={ms['macro_f1']:.4f} SevRec={ms['severe_recall']:.4f} "
                f"SevPrec={ms['severe_precision']:.4f} LL={ms['log_loss']:.4f} | "
                f"HOL F1={ms['hol_macro_f1']:.4f} West={ms['west_f1']:.4f} N5={ms['n5_f1']:.4f}",
                flush=True,
            )

        best_clf_name = max(clf_metrics_25.keys(), key=lambda k: clf_metrics_25[k]["macro_f1"])
        best_clf_run, best_clf_weights = clf_candidates[best_clf_name]
        best_clf_rcfg = clf_runs[best_clf_run]
        p25_best = clf_preds_25[best_clf_name]
        print(f"  --> Selected Classification (2025 val): {best_clf_name}", flush=True)

        pd.DataFrame(ablation_rows).to_csv(OUT / "ablation_2025.csv", index=False, encoding="utf-8-sig")

    # Fit P90, Temperature Scaling T, and Conformal P90 STRICTLY on 2025 validation
    p90_25_best = fit_predict_p90(tr25, te25, v5_feats, p50_25_best, best_reg_cfg)
    T_cal = fit_temperature(p25_best, y25_c)
    cqr_cal = fit_conformal_p90(te25, p90_25_best, alpha=0.90)
    p25_cal = apply_temperature(p25_best, T_cal)
    p90_25_cal = apply_conformal_p90(te25, p50_25_best, p90_25_best, cqr_cal)
    print(f"  2025 Calibration: T={T_cal:.4f}, CQR_shifts={cqr_cal}", flush=True)

    # Save 2025 predictions
    df_p25 = pd.DataFrame(
        {
            "date": te25["date"].dt.strftime("%Y-%m-%d"),
            "corridor_id": te25["corridor_id"],
            "time_slot_15m": te25["time_slot_15m"],
            "is_holiday_period": te25["is_holiday_period"].fillna(0).astype(int),
            "y_true_class": y25_c,
            "y_true_tt": y25_r,
            "pred_v7_cls": p25_cal.argmax(axis=1),
            "p50_v7": p50_25_best,
            "p90_v7": p90_25_cal,
        }
    )
    for c in range(4):
        df_p25[f"prob_v7_c{c}"] = p25_cal[:, c]
    df_p25.to_csv(OUT / "predictions_2025.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # Step 3: Strictly Out-of-Sample 2026 Holdout Evaluation
    # =========================================================================
    print("\n=== Step 3: 2026 External Holdout (train 2023-2025, test 2026) ===", flush=True)
    ts26 = time.perf_counter()
    p50_26 = run_regression_experiment(tr26, te26, v5_feats, best_reg_name, best_reg_cfg)
    p90_26_raw = fit_predict_p90(tr26, te26, v5_feats, p50_26, best_reg_cfg)
    fams_26 = fit_classifier_families(tr26, te26, v5_feats, **best_clf_rcfg)
    p26_raw = blend_clf_probs(fams_26, best_clf_weights)

    p26_cal = apply_temperature(p26_raw, T_cal)
    p90_26_cal = apply_conformal_p90(te26, p50_26, p90_26_raw, cqr_cal)
    pr26 = p26_cal.argmax(axis=1)
    print(f"  2026 training & inference finished in {time.perf_counter()-ts26:.1f}s", flush=True)

    # Save 2026 predictions
    df_p26 = pd.DataFrame(
        {
            "date": te26["date"].dt.strftime("%Y-%m-%d"),
            "corridor_id": te26["corridor_id"],
            "time_slot_15m": te26["time_slot_15m"],
            "is_holiday_period": te26["is_holiday_period"].fillna(0).astype(int),
            "y_true_class": y26_c,
            "y_true_tt": y26_r,
            "pred_v7_cls": pr26,
            "p50_v7": p50_26,
            "p90_v7": p90_26_cal,
        }
    )
    for c in range(4):
        df_p26[f"prob_v7_c{c}"] = p26_cal[:, c]
    for ev in HOLIDAY_COLS:
        df_p26[ev] = te26[ev].fillna(0).astype(int)
    df_p26.to_csv(OUT / "predictions_2026.csv", index=False, encoding="utf-8-sig")

    # OVERALL, HOLIDAY, and Per-Corridor 2026 metrics
    hol26 = te26["is_holiday_period"].fillna(0).to_numpy() == 1
    m26_ov = eval_metrics(y26_c, p26_cal, pr26, y26_r, p50_26, p90_26_cal)
    m26_hol = eval_metrics(y26_c[hol26], p26_cal[hol26], pr26[hol26], y26_r[hol26], p50_26[hol26], p90_26_cal[hol26])

    print(
        f"  2026 OVERALL: F1={m26_ov['macro_f1']:.4f} SevRec={m26_ov['severe_recall']:.4f} "
        f"SevPrec={m26_ov['severe_precision']:.4f} LL={m26_ov['log_loss']:.4f} ECE={m26_ov['ece']:.4f} "
        f"MAE={m26_ov['p50_mae']:.3f} MAPE={m26_ov['p50_mape_pct']:.2f}% P90Cov={m26_ov['p90_coverage']:.3f}",
        flush=True,
    )
    print(
        f"  2026 HOLIDAY: F1={m26_hol['macro_f1']:.4f} SevRec={m26_hol['severe_recall']:.4f} "
        f"SevPrec={m26_hol['severe_precision']:.4f} LL={m26_hol['log_loss']:.4f} ECE={m26_hol['ece']:.4f} "
        f"MAE={m26_hol['p50_mae']:.3f} MAPE={m26_hol['p50_mape_pct']:.2f}% P90Cov={m26_hol['p90_coverage']:.3f}",
        flush=True,
    )

    cor_rows = [
        {"slice": "OVERALL", **m26_ov},
        {"slice": "HOLIDAY", **m26_hol},
    ]
    for cor in sorted(te26["corridor_id"].unique()):
        mc = te26["corridor_id"].to_numpy() == cor
        m_c = eval_metrics(y26_c[mc], p26_cal[mc], pr26[mc], y26_r[mc], p50_26[mc], p90_26_cal[mc])
        cor_rows.append({"slice": cor, **m_c})
    df_cor = pd.DataFrame(cor_rows)
    df_cor.to_csv(OUT / "per_corridor_2026.csv", index=False, encoding="utf-8-sig")
    print("\n--- 2026 OVERALL / HOLIDAY / Per-Corridor ---")
    print(
        df_cor[
            ["slice", "n", "macro_f1", "severe_recall", "severe_precision", "log_loss", "p50_mae", "p50_mape_pct", "p90_coverage"]
        ].to_string(index=False),
        flush=True,
    )

    # Per-Holiday 2026 metrics (all 5 holidays)
    hol_rows = []
    for ev in HOLIDAY_COLS:
        m = df_p26[ev].to_numpy() == 1
        m_n5 = m & df_p26["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
        m_west = m & ~df_p26["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
        m_ev = eval_metrics(y26_c[m], p26_cal[m], pr26[m], y26_r[m], p50_26[m], p90_26_cal[m])
        hol_rows.append(
            {
                "event": ev.replace("ev_", ""),
                "n": int(m.sum()),
                "macro_f1": m_ev["macro_f1"],
                "severe_recall": m_ev["severe_recall"],
                "severe_precision": m_ev["severe_precision"],
                "log_loss": m_ev["log_loss"],
                "p50_mae": m_ev["p50_mae"],
                "p50_mape_pct": m_ev["p50_mape_pct"],
                "west_mae": float(np.mean(np.abs(y26_r[m_west] - p50_26[m_west]))),
                "n5_mae": float(np.mean(np.abs(y26_r[m_n5] - p50_26[m_n5]))),
                "p90_coverage": m_ev["p90_coverage"],
            }
        )
    df_hol = pd.DataFrame(hol_rows)
    df_hol.to_csv(OUT / "per_holiday_2026.csv", index=False, encoding="utf-8-sig")
    print("\n--- 2026 Per-Holiday (All 5 Holidays) ---")
    print(df_hol.to_string(index=False), flush=True)

    summary = {
        "n_features": len(v5_feats),
        "selected_reg": best_reg_name,
        "selected_reg_cfg": best_reg_cfg,
        "selected_clf": best_clf_name,
        "selected_clf_run": best_clf_run,
        "selected_clf_weights": best_clf_weights,
        "T_cal_2025": float(T_cal),
        "cqr_cal_2025": cqr_cal,
        "val_2025_reg": reg_metrics_25[best_reg_name],
        "val_2025_clf": clf_metrics_25[best_clf_name],
        "test_2026_overall": m26_ov,
        "test_2026_holiday": m26_hol,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    with open(OUT / "summary_v7.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nAll outputs saved to {OUT} in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
