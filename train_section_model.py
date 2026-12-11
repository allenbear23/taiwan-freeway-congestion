# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.metrics import f1_score, mean_absolute_error

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)

def load_data():
    df = pd.read_parquet(ROOT / "data/processed/section_features.parquet")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df

def prepare(df):
    # Drop string columns that can't be features
    drop = ["date","corridor_id","section_id","GantryFrom","GantryTo","event_type","event_id",
            "speed_kmh","volume_15m","travel_time_min","heavy_share","congestion_level"]
    # Actually keep congestion_level as target
    y_cls = df["congestion_level"].astype(int).to_numpy()
    y_reg = df["speed_kmh"].astype(float).to_numpy()
    # speed target alternative
    # features
    feat_cols = [c for c in df.columns if c not in drop and c != "congestion_level"]
    # remove any remaining object columns
    for c in feat_cols:
        if df[c].dtype == object:
            feat_cols.remove(c)
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    return X, y_cls, y_reg, feat_cols

def main():
    df = load_data()
    print("total rows:", len(df))

    # Train: 2023-2024, Val: 2025, Test: 2026
    train = df[df["date"].dt.year.isin([2023,2024])].copy()
    val = df[df["date"].dt.year == 2025].copy()
    test = df[df["date"].dt.year == 2026].copy()
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    # Sample training data to keep manageable (30%)
    train = train.sample(frac=0.3, random_state=42).reset_index(drop=True)
    print(f"train sampled={len(train)}")

    Xtr, ytr_cls, ytr_reg, feat_cols = prepare(train)
    Xva, yva_cls, yva_reg, _ = prepare(val)
    Xte, yte_cls, yte_reg, _ = prepare(test)

    # Align columns
    Xva = Xva[feat_cols]
    Xte = Xte[feat_cols]

    print("num features:", len(feat_cols))

    # Classifier (congestion level 0-3)
    clf = CatBoostClassifier(loss_function="MultiClass", iterations=200, depth=6, learning_rate=0.05,
                             verbose=50, thread_count=8, random_seed=42, l2_leaf_reg=3.0,
                             early_stopping_rounds=30)
    clf.fit(Xtr, ytr_cls, eval_set=(Xva, yva_cls))
    print("clf best_iter:", clf.best_iteration_)

    # Regressor (travel time)
    reg = CatBoostRegressor(loss_function="RMSE", iterations=200, depth=6, learning_rate=0.05,
                            verbose=50, thread_count=8, random_seed=42, l2_leaf_reg=3.0,
                            early_stopping_rounds=30)
    reg.fit(Xtr, ytr_reg, eval_set=(Xva, yva_reg))
    print("reg best_iter:", reg.best_iteration_)

    # Evaluate on 2026 test (sample for speed)
    test_sample = test.sample(n=min(200000, len(test)), random_state=42).reset_index(drop=True)
    Xte_s, yte_cls_s, yte_reg_s, _ = prepare(test_sample)
    Xte_s = Xte_s[feat_cols]
    proba = clf.predict_proba(Xte_s)
    pred = proba.argmax(axis=1)
    pred_time = reg.predict(Xte_s)

    mf1 = f1_score(yte_cls_s, pred, labels=[0,1,2,3], average="macro", zero_division=0)
    mae = mean_absolute_error(yte_reg_s, pred_time)
    print(f"\n=== Section-level 2026 (sampled) ===")
    print(f"  Macro F1: {mf1:.4f}")
    print(f"  Speed MAE: {mae:.4f} km/h")
    print(f"  Congestion dist (pred): {pd.Series(pred).value_counts().to_dict()}")
    print(f"  Congestion dist (true): {pd.Series(yte_cls_s).value_counts().to_dict()}")

    # Save models
    clf.save_model(str(OUT / "section_clf.cbm"))
    reg.save_model(str(OUT / "section_reg.cbm"))
    import json
    json.dump(feat_cols, open(OUT / "section_feat_cols.json", "w"))
    print("saved models")

if __name__ == "__main__":
    main()
