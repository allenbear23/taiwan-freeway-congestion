# -*- coding: utf-8 -*-
"""Ensemble: LightGBM + XGBoost + CatBoost on V2 features."""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, log_loss, recall_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import optimize_v2 as o2

OUT = Path("outputs/optimized")
OUT.mkdir(parents=True, exist_ok=True)


def load_split(tag):
    tr = pd.read_parquet(Path("data/processed") / f"v2_train_{tag}.parquet")
    te = pd.read_parquet(Path("data/processed") / f"v2_test_{tag}.parquet")
    tr["date"] = pd.to_datetime(tr["date"])
    te["date"] = pd.to_datetime(te["date"])
    return tr, te


def select_features(train, test, cands):
    return o2.select_features(train, test, cands)


def cls_metrics(y_true, proba, pred):
    from sklearn.metrics import brier_score_loss
    one_hot = np.eye(4, dtype=float)[y_true]
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "severe_recall": float(recall_score(y_true >= 2, pred >= 2, zero_division=0)),
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1, 2, 3])),
        "brier": float(np.mean(np.sum((proba - one_hot) ** 2, axis=1))),
    }


def main():
    tr, te = load_split("2025")
    feats = select_features(tr, te, o2.FEATURE_SETS["V2"])
    print(f"features={len(feats)} train={len(tr)} test={len(te)}")

    Xtr = tr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr["congestion_level"].astype(int).to_numpy()
    yte = te["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr["travel_time_min"].astype(float).to_numpy()
    yreg_te = te["travel_time_min"].astype(float).to_numpy()

    # class weights
    cw_arr = compute_class_weight("balanced", classes=np.arange(4), y=ytr)
    cw_dict = {i: float(w) for i, w in enumerate(cw_arr)}
    sample_w = np.array([cw_dict[y] for y in ytr], dtype=float)

    # --- LightGBM ---
    lgb_clf = lgb.LGBMClassifier(
        objective="multiclass", num_class=4, n_estimators=70, learning_rate=0.08,
        num_leaves=31, min_child_samples=20, subsample=1.0, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=0.5, random_state=42, n_jobs=8, verbose=-1,
        class_weight=cw_dict,
    )
    lgb_clf.fit(Xtr, ytr)
    lgb_proba = lgb_clf.predict_proba(Xte)
    # align columns
    lgb_proba_full = np.zeros((len(Xte), 4))
    for i, c in enumerate(lgb_clf.classes_):
        lgb_proba_full[:, int(c)] = lgb_proba[:, i]

    # LGBM regression
    lgb_p50 = lgb.LGBMRegressor(**{**o2.REG_BASE, "alpha": 0.5, "n_estimators": 400})
    lgb_p90 = lgb.LGBMRegressor(**{**o2.REG_BASE, "alpha": 0.9, "n_estimators": 400})
    lgb_p50.fit(Xtr, yreg_tr)
    lgb_p90.fit(Xtr, yreg_tr)
    lgb_p50_pred = np.asarray(lgb_p50.predict(Xte), dtype=float)
    lgb_p90_pred = np.asarray(lgb_p90.predict(Xte), dtype=float)
    lgb_p90_pred = np.maximum(lgb_p90_pred, lgb_p50_pred)

    # --- XGBoost ---
    xgb_clf = xgb.XGBClassifier(
        objective="multi:softprob", num_class=4, n_estimators=400, learning_rate=0.05,
        max_depth=6, subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
        tree_method="hist", n_jobs=8, random_state=42, eval_metric="mlogloss",
    )
    xgb_clf.fit(Xtr, ytr, sample_weight=sample_w)
    xgb_proba = xgb_clf.predict_proba(Xte)

    xgb_p50 = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=0.5, n_estimators=400,
        learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.8,
        reg_lambda=1.0, tree_method="hist", n_jobs=8, random_state=42,
    )
    xgb_p90 = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=0.9, n_estimators=400,
        learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.8,
        reg_lambda=1.0, tree_method="hist", n_jobs=8, random_state=42,
    )
    xgb_p50.fit(Xtr, yreg_tr, sample_weight=sample_w)
    xgb_p90.fit(Xtr, yreg_tr, sample_weight=sample_w)
    xgb_p50_pred = np.asarray(xgb_p50.predict(Xte), dtype=float)
    xgb_p90_pred = np.asarray(xgb_p90.predict(Xte), dtype=float)
    xgb_p90_pred = np.maximum(xgb_p90_pred, xgb_p50_pred)

    # --- CatBoost ---
    cat_clf = CatBoostClassifier(
        loss_function="MultiClass", iterations=400, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42, class_weights=cw_arr.tolist(),
    )
    cat_clf.fit(Xtr, ytr)
    cat_proba = cat_clf.predict_proba(Xte)

    cat_p50 = CatBoostRegressor(
        loss_function="Quantile:alpha=0.5", iterations=400, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42,
    )
    cat_p90 = CatBoostRegressor(
        loss_function="Quantile:alpha=0.9", iterations=400, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42,
    )
    cat_p50.fit(Xtr, yreg_tr)
    cat_p90.fit(Xtr, yreg_tr)
    cat_p50_pred = np.asarray(cat_p50.predict(Xte), dtype=float)
    cat_p90_pred = np.asarray(cat_p90.predict(Xte), dtype=float)
    cat_p90_pred = np.maximum(cat_p90_pred, cat_p50_pred)

    # --- Ensemble ---
    ens_proba = (lgb_proba_full + xgb_proba + cat_proba) / 3.0
    ens_pred = ens_proba.argmax(axis=1)
    ens_p50 = (lgb_p50_pred + xgb_p50_pred + cat_p50_pred) / 3.0
    ens_p90 = (lgb_p90_pred + xgb_p90_pred + cat_p90_pred) / 3.0
    ens_p90 = np.maximum(ens_p90, ens_p50)

    # --- Evaluate ---
    def eval_model(name, proba, pred, p50, p90):
        m = o2.compute_metrics(yte, proba, pred, yreg_te, p50, p90)
        m = o2.fix_severe_precision(m, yte, pred)
        m["model"] = name
        return m

    results = []
    results.append(eval_model("LGBM", lgb_proba_full, lgb_proba_full.argmax(1), lgb_p50_pred, lgb_p90_pred))
    results.append(eval_model("XGBoost", xgb_proba, xgb_proba.argmax(1), xgb_p50_pred, xgb_p90_pred))
    results.append(eval_model("CatBoost", cat_proba, cat_proba.argmax(1), cat_p50_pred, cat_p90_pred))
    results.append(eval_model("Ensemble", ens_proba, ens_pred, ens_p50, ens_p90))

    df = pd.DataFrame(results)
    print(df[["model", "macro_f1", "severe_recall", "severe_precision", "log_loss", "brier",
              "p50_mae", "p90_coverage", "ece"]].to_string(index=False))
    df.to_csv(OUT / "ensemble_metrics.csv", index=False, encoding="utf-8-sig")

    # save predictions
    base_pred = pd.DataFrame({
        "date": te["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": te["corridor_id"],
        "time_slot_15m": te["time_slot_15m"],
        "y_true_class": yte,
    })
    out = base_pred.copy()
    out["y_pred_class"] = ens_pred
    out["p50"] = ens_p50
    out["p90"] = ens_p90
    for cls in range(4):
        out[f"prob_class_{cls}"] = ens_proba[:, cls]
    out.to_csv(OUT / "predictions_2025_ensemble.csv", index=False, encoding="utf-8-sig")
    print("saved ensemble_metrics.csv and predictions_2025_ensemble.csv")


if __name__ == "__main__":
    main()
