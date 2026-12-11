# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)

def load_split(tag):
    tr = pd.read_parquet(ROOT / "data/processed" / f"v2_train_{tag}.parquet")
    te = pd.read_parquet(ROOT / "data/processed" / f"v2_test_{tag}.parquet")
    tr["date"] = pd.to_datetime(tr["date"]); te["date"] = pd.to_datetime(te["date"])
    return tr, te

import optimize_v2 as o2

# Add interaction features
def add_interactions(df):
    df = df.copy()
    # corridor × slot interaction (as combined string for catboost? No, use numeric)
    # slot × holiday interaction
    if "is_holiday_period" in df.columns and "slot_sin" in df.columns:
        df["slot_x_holiday"] = df["slot_sin"] * df["is_holiday_period"].fillna(0)
    if "event_day_index" in df.columns and "hour_cos" in df.columns:
        df["dayidx_x_hour"] = df["event_day_index"].fillna(0) * df["hour_cos"].fillna(0)
    if "hist_mean_level" in df.columns and "is_weekend" in df.columns:
        df["histlevel_x_weekend"] = df["hist_mean_level"] * df["is_weekend"].fillna(0)
    # Fourier for annual seasonality
    if "day_of_year" not in df.columns:
        df["day_of_year"] = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    # week of year fourier
    df["woy"] = df["date"].dt.isocalendar().week.astype(int)
    df["woy_sin"] = np.sin(2 * np.pi * df["woy"] / 52)
    df["woy_cos"] = np.cos(2 * np.pi * df["woy"] / 52)
    return df

BEST_FEATS = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS + ["slot_x_holiday", "dayidx_x_hour", "histlevel_x_weekend", "doy_sin", "doy_cos", "woy_sin", "woy_cos"]

def select_features(train, test, cands):
    return o2.select_features(train, test, cands)

def main():
    # Train on 2023-2024, test on 2025
    tr, te = load_split("2025")
    tr = add_interactions(tr)
    te = add_interactions(te)
    feats = select_features(tr, te, BEST_FEATS)
    print(f"features={len(feats)} train={len(tr)} test={len(te)}")

    Xtr = tr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr["congestion_level"].astype(int).to_numpy()
    yte = te["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr["travel_time_min"].astype(float).to_numpy()
    yreg_te = te["travel_time_min"].astype(float).to_numpy()
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr)

    # More complex model: deeper, more trees
    clf = CatBoostClassifier(
        loss_function="MultiClass", iterations=500, depth=8, learning_rate=0.03,
        verbose=100, thread_count=8, random_seed=42, class_weights=cw.tolist(),
        l2_leaf_reg=2.0, early_stopping_rounds=50,
    )
    # Use 2024 as validation
    tr24, va24 = load_split("2024")
    tr24 = add_interactions(tr24)
    va24 = add_interactions(va24)
    feats24 = select_features(tr24, va24, BEST_FEATS)
    feats24 = [f for f in feats24 if f in feats]
    Xtr24 = tr24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xva24 = va24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr24 = tr24["congestion_level"].astype(int).to_numpy()
    yva24 = va24["congestion_level"].astype(int).to_numpy()
    clf.fit(Xtr24, ytr24, eval_set=(Xva24, yva24))

    # Retrain on full 2023-2024 with best iterations
    best_iter = clf.best_iteration_
    print(f"best_iter={best_iter}")

    clf_final = CatBoostClassifier(
        loss_function="MultiClass", iterations=best_iter, depth=8, learning_rate=0.03,
        verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(),
        l2_leaf_reg=2.0,
    )
    clf_final.fit(Xtr, ytr)
    proba = clf_final.predict_proba(Xte)
    pred = proba.argmax(axis=1)

    # Metrics
    acc = accuracy_score(yte, pred)
    mf1 = f1_score(yte, pred, labels=[0,1,2,3], average="macro", zero_division=0)
    sr = (yte >= 2) & (pred >= 2)
    severe_recall = (pred[yte >= 2] >= 2).mean() if (yte >= 2).sum() > 0 else 0
    print(f"\n=== Improved Model (2025 test) ===")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro F1: {mf1:.4f}")
    print(f"  Severe Recall: {severe_recall:.4f}")
    print(f"  Class dist (pred): {pd.Series(pred).value_counts().to_dict()}")
    print(f"  Class dist (true): {pd.Series(yte).value_counts().to_dict()}")

    # Save
    import json
    json.dump({"best_iter": best_iter, "accuracy": float(acc), "macro_f1": float(mf1),
               "severe_recall": float(severe_recall), "n_features": len(feats)}, 
              open(OUT / "improved_metrics.json", "w"), indent=2)
    print("saved improved_metrics.json")

if __name__ == "__main__":
    main()
