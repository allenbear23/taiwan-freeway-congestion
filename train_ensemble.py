# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)

import json
feat_cols = json.load(open(OUT / "section_feat_cols.json"))

def load_data():
    df = pd.read_parquet(ROOT / "data/processed/section_features.parquet")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df

def prepare(df):
    drop = ["date","corridor_id","section_id","GantryFrom","GantryTo","event_type","event_id",
            "speed_kmh","volume_15m","travel_time_min","heavy_share","congestion_level",
            "next_day_cong","is_anticipatory"]
    # Keep new features
    y_cls = df["congestion_level"].astype(int).to_numpy()
    X = df[[c for c in feat_cols if c in df.columns]].copy()
    for c in feat_cols:
        if c not in X.columns:
            X[c] = 0.0
    X = X[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    return X, y_cls

def main():
    df = load_data()
    train = df[df["date"].dt.year.isin([2023,2024])].copy()
    val = df[df["date"].dt.year == 2025].copy()
    test = df[df["date"].dt.year == 2026].copy()
    
    # Sample for speed
    train = train.sample(frac=0.3, random_state=42).reset_index(drop=True)
    val = val.sample(n=min(100000, len(val)), random_state=42).reset_index(drop=True)
    test = test.sample(n=min(100000, len(test)), random_state=42).reset_index(drop=True)
    
    Xtr, ytr = prepare(train)
    Xva, yva = prepare(val)
    Xte, yte = prepare(test)
    
    print(f"train={len(Xtr)} val={len(Xva)} test={len(Xte)}")
    
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr)
    cw_dict = {i: float(w) for i, w in enumerate(cw)}
    
    # CatBoost
    print("Training CatBoost...")
    cb = CatBoostClassifier(loss_function="MultiClass", iterations=200, depth=6, learning_rate=0.05,
                            verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(),
                            l2_leaf_reg=3.0, early_stopping_rounds=30)
    cb.fit(Xtr, ytr, eval_set=(Xva, yva))
    cb_proba = cb.predict_proba(Xte)
    
    # LightGBM
    print("Training LightGBM...")
    lgbm = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=200, learning_rate=0.05,
                               num_leaves=31, min_child_samples=20, subsample=0.9, colsample_bytree=0.8,
                               reg_lambda=3.0, random_state=42, n_jobs=8, verbose=-1, class_weight=cw_dict)
    lgbm.fit(Xtr, ytr)
    lgb_proba = lgbm.predict_proba(Xte)
    
    # XGBoost
    print("Training XGBoost...")
    sample_w = np.array([cw_dict[y] for y in ytr])
    xgbm = xgb.XGBClassifier(objective="multi:softprob", num_class=4, n_estimators=200, learning_rate=0.05,
                              max_depth=6, subsample=0.9, colsample_bytree=0.8, reg_lambda=3.0,
                              tree_method="hist", n_jobs=8, random_state=42, eval_metric="mlogloss")
    xgbm.fit(Xtr, ytr, sample_weight=sample_w)
    xgb_proba = xgbm.predict_proba(Xte)
    
    # Ensemble
    ens_proba = (cb_proba + lgb_proba + xgb_proba) / 3.0
    ens_pred = ens_proba.argmax(axis=1)
    
    for name, proba, pred in [("CatBoost", cb_proba, cb_proba.argmax(1)),
                               ("LightGBM", lgb_proba, lgb_proba.argmax(1)),
                               ("XGBoost", xgb_proba, xgb_proba.argmax(1)),
                               ("Ensemble", ens_proba, ens_pred)]:
        acc = accuracy_score(yte, pred)
        mf1 = f1_score(yte, pred, labels=[0,1,2,3], average="macro", zero_division=0)
        sr = (pred[yte >= 2] >= 2).mean() if (yte >= 2).sum() > 0 else 0
        print(f"{name:12s}: Acc={acc:.4f}  MacroF1={mf1:.4f}  SevereRecall={sr:.4f}")
    
    import json as _j
    _j.dump({"ensemble_macro_f1": float(f1_score(yte, ens_pred, labels=[0,1,2,3], average="macro", zero_division=0)),
             "ensemble_accuracy": float(accuracy_score(yte, ens_pred))},
            open(OUT / "ensemble_metrics_v2.json", "w"), indent=2)

if __name__ == "__main__":
    main()
