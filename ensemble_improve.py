# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)

import optimize_v2 as o2

def load_split(tag):
    tr = pd.read_parquet(ROOT / "data/processed" / f"v2_train_{tag}.parquet")
    te = pd.read_parquet(ROOT / "data/processed" / f"v2_test_{tag}.parquet")
    tr["date"] = pd.to_datetime(tr["date"]); te["date"] = pd.to_datetime(te["date"])
    return tr, te

def add_interactions(df):
    df = df.copy()
    if "is_holiday_period" in df.columns and "slot_sin" in df.columns:
        df["slot_x_holiday"] = df["slot_sin"] * df["is_holiday_period"].fillna(0)
    if "event_day_index" in df.columns and "hour_cos" in df.columns:
        df["dayidx_x_hour"] = df["event_day_index"].fillna(0) * df["hour_cos"].fillna(0)
    if "hist_mean_level" in df.columns and "is_weekend" in df.columns:
        df["histlevel_x_weekend"] = df["hist_mean_level"] * df["is_weekend"].fillna(0)
    df["day_of_year"] = df["date"].dt.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    df["woy"] = df["date"].dt.isocalendar().week.astype(int)
    df["woy_sin"] = np.sin(2 * np.pi * df["woy"] / 52)
    df["woy_cos"] = np.cos(2 * np.pi * df["woy"] / 52)
    return df

def select_features(train, test, cands):
    return o2.select_features(train, test, cands)

BEST_FEATS = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS + ["slot_x_holiday", "dayidx_x_hour", "histlevel_x_weekend", "doy_sin", "doy_cos", "woy_sin", "woy_cos"]

def main():
    tr, te = load_split("2025")
    tr = add_interactions(tr)
    te = add_interactions(te)
    feats = select_features(tr, te, BEST_FEATS)
    print(f"features={len(feats)} train={len(tr)} test={len(te)}")

    Xtr = tr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr["congestion_level"].astype(int).to_numpy()
    yte = te["congestion_level"].astype(int).to_numpy()
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr)
    cw_dict = {i: float(w) for i, w in enumerate(cw)}

    # Validation split for early stopping
    tr24, va24 = load_split("2024")
    tr24 = add_interactions(tr24)
    va24 = add_interactions(va24)
    feats24 = [f for f in select_features(tr24, va24, BEST_FEATS) if f in feats]
    Xtr24 = tr24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xva24 = va24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr24 = tr24["congestion_level"].astype(int).to_numpy()
    yva24 = va24["congestion_level"].astype(int).to_numpy()

    # --- CatBoost ---
    cb = CatBoostClassifier(loss_function="MultiClass", iterations=250, depth=8, learning_rate=0.03,
                            verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(),
                            l2_leaf_reg=2.0, early_stopping_rounds=50)
    cb.fit(Xtr24[feats24], ytr24, eval_set=(Xva24[feats24], yva24))
    cb_best = cb.best_iteration_
    cb_final = CatBoostClassifier(loss_function="MultiClass", iterations=cb_best, depth=8, learning_rate=0.03,
                                 verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(),
                                 l2_leaf_reg=2.0)
    cb_final.fit(Xtr[feats], ytr)
    cb_proba = cb_final.predict_proba(Xte[feats])

    # --- LightGBM ---
    lgbm = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=500, learning_rate=0.03,
                               num_leaves=63, min_child_samples=20, subsample=0.9, colsample_bytree=0.8,
                               reg_lambda=2.0, random_state=42, n_jobs=8, verbose=-1, class_weight=cw_dict)
    lgbm.fit(Xtr[feats], ytr)
    lgb_proba = lgbm.predict_proba(Xte[feats])

    # --- XGBoost ---
    sample_w = np.array([cw_dict[y] for y in ytr])
    xgbm = xgb.XGBClassifier(objective="multi:softprob", num_class=4, n_estimators=500, learning_rate=0.03,
                              max_depth=8, subsample=0.9, colsample_bytree=0.8, reg_lambda=2.0,
                              tree_method="hist", n_jobs=8, random_state=42, eval_metric="mlogloss")
    xgbm.fit(Xtr[feats], ytr, sample_weight=sample_w)
    xgb_proba = xgbm.predict_proba(Xte[feats])

    # --- Ensemble: weighted average ---
    # Weights based on validation performance (equal for now)
    ens_proba = (cb_proba + lgb_proba + xgb_proba) / 3.0
    ens_pred = ens_proba.argmax(axis=1)

    # Evaluate
    for name, proba, pred in [("CatBoost", cb_proba, cb_proba.argmax(1)),
                               ("LightGBM", lgb_proba, lgb_proba.argmax(1)),
                               ("XGBoost", xgb_proba, xgb_proba.argmax(1)),
                               ("Ensemble", ens_proba, ens_pred)]:
        acc = accuracy_score(yte, pred)
        mf1 = f1_score(yte, pred, labels=[0,1,2,3], average="macro", zero_division=0)
        sr = (pred[yte >= 2] >= 2).mean() if (yte >= 2).sum() > 0 else 0
        print(f"{name:12s}: Accuracy={acc:.4f}  MacroF1={mf1:.4f}  SevereRecall={sr:.4f}")

    # Save best
    import json
    json.dump({"ensemble_accuracy": float(accuracy_score(yte, ens_pred)),
               "ensemble_macro_f1": float(f1_score(yte, ens_pred, labels=[0,1,2,3], average="macro", zero_division=0)),
               "ensemble_severe_recall": float((ens_pred[yte >= 2] >= 2).mean())},
              open(OUT / "ensemble_improved_metrics.json", "w"), indent=2)
    print("saved ensemble_improved_metrics.json")

if __name__ == "__main__":
    main()
