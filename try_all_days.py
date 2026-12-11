# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE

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
    return df

def select_features(train, test, cands):
    return o2.select_features(train, test, cands)

BEST_FEATS = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS + ["slot_x_holiday", "dayidx_x_hour", "histlevel_x_weekend", "doy_sin", "doy_cos"]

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

    # SMOTE on training data
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42, k_neighbors=3)
    Xtr_sm, ytr_sm = smote.fit_resample(Xtr, ytr)
    print(f"After SMOTE: {len(Xtr_sm)} samples")
    print(f"Class dist: {pd.Series(ytr_sm).value_counts().to_dict()}")

    # Train with SMOTE data
    cb = CatBoostClassifier(loss_function="MultiClass", iterations=500, depth=8, learning_rate=0.03,
                            verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=2.0,
                            early_stopping_rounds=50)
    # Use 2024 as val
    tr24, va24 = load_split("2024")
    tr24 = add_interactions(tr24)
    va24 = add_interactions(va24)
    feats24 = [f for f in select_features(tr24, va24, BEST_FEATS) if f in feats]
    Xtr24 = tr24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xva24 = va24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr24 = tr24["congestion_level"].astype(int).to_numpy()
    yva24 = va24["congestion_level"].astype(int).to_numpy()

    # SMOTE on 2024 training data
    Xtr24_sm, ytr24_sm = smote.fit_resample(Xtr24, ytr24)
    cb.fit(Xtr24_sm, ytr24_sm, eval_set=(Xva24, yva24))
    best_iter = cb.best_iteration_
    print(f"best_iter={best_iter}")

    # Retrain on full 2023-2024 SMOTE data
    Xtr_sm_aligned = Xtr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    # Need to re-SMOTE on full training data
    Xtr_full_sm, ytr_full_sm = smote.fit_resample(Xtr[feats], ytr)

    cb_final = CatBoostClassifier(loss_function="MultiClass", iterations=best_iter, depth=8,
                                 learning_rate=0.03, verbose=0, thread_count=8, random_seed=42,
                                 l2_leaf_reg=2.0)
    cb_final.fit(Xtr_full_sm, ytr_full_sm)
    proba = cb_final.predict_proba(Xte[feats])
    pred = proba.argmax(axis=1)

    acc = accuracy_score(yte, pred)
    mf1 = f1_score(yte, pred, labels=[0,1,2,3], average="macro", zero_division=0)
    sr = (pred[yte >= 2] >= 2).mean() if (yte >= 2).sum() > 0 else 0
    print(f"\n=== SMOTE + CatBoost (2025 test) ===")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro F1: {mf1:.4f}")
    print(f"  Severe Recall: {sr:.4f}")
    print(f"  Class dist (pred): {pd.Series(pred).value_counts().to_dict()}")
    print(f"  Class dist (true): {pd.Series(yte).value_counts().to_dict()}")

    import json
    json.dump({"smote_accuracy": float(acc), "smote_macro_f1": float(mf1),
               "smote_severe_recall": float(sr)}, open(OUT / "smote_metrics.json", "w"), indent=2)

if __name__ == "__main__":
    main()
