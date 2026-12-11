# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import json
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error, confusion_matrix, classification_report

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
    drop = ["date","corridor_id","section_id","GantryFrom","GantryTo","event_type","event_id",
            "speed_kmh","volume_15m","travel_time_min","heavy_share","congestion_level"]
    y_cls = df["congestion_level"].astype(int).to_numpy()
    y_reg = df["speed_kmh"].astype(float).to_numpy()
    feat_cols = [c for c in df.columns if c not in drop and c != "congestion_level"]
    for c in list(feat_cols):
        if df[c].dtype == object:
            feat_cols.remove(c)
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    return X, y_cls, y_reg, feat_cols

def main():
    df = load_data()
    print("total rows:", len(df))

    train = df[df["date"].dt.year.isin([2023,2024])].copy().sample(frac=0.3, random_state=42)
    val = df[df["date"].dt.year == 2025].copy()
    test = df[df["date"].dt.year == 2026].copy()
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    Xtr, ytr_cls, ytr_reg, feat_cols = prepare(train)
    Xva, yva_cls, yva_reg, _ = prepare(val)
    Xte, yte_cls, yte_reg, _ = prepare(test)
    Xva = Xva[feat_cols]; Xte = Xte[feat_cols]

    # Class weights (inverse frequency, boosted for level 3)
    from collections import Counter
    counts = Counter(ytr_cls)
    total = len(ytr_cls)
    n_classes = 4
    # Inverse frequency
    weights = {c: total / (n_classes * counts[c]) for c in counts}
    # Boost level 3 (severe) extra
    weights[3] *= 3.0
    weights[2] *= 1.5
    class_weights = [weights.get(i, 1.0) for i in range(4)]
    print("Class weights:", class_weights)

    # --- Train classifier with class weights ---
    clf = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.08,
                             loss_function='MultiClass', eval_metric='TotalF1',
                             class_weights=class_weights,
                             random_seed=42, verbose=50)
    clf.fit(Xtr, ytr_cls, eval_set=(Xva, yva_cls), early_stopping_rounds=40)

    # --- Train regressor ---
    reg = CatBoostRegressor(iterations=300, depth=6, learning_rate=0.08,
                            loss_function='RMSE', eval_metric='MAE',
                            random_seed=42, verbose=50)
    reg.fit(Xtr, ytr_reg, eval_set=(Xva, yva_reg), early_stopping_rounds=40)

    # --- Baseline evaluation ---
    pred_cls = clf.predict(Xte).flatten().astype(int)
    pred_speed = reg.predict(Xte)
    macro_f1 = f1_score(yte_cls, pred_cls, average='macro')
    acc = accuracy_score(yte_cls, pred_cls)
    speed_mae = mean_absolute_error(yte_reg, pred_speed)
    print("\n=== Baseline (argmax) ===")
    print(f"  Macro F1: {macro_f1:.4f}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Speed MAE: {speed_mae:.4f} km/h")
    print(classification_report(yte_cls, pred_cls, target_names=['0 順暢','1 車多','2 壅塞','3 嚴重']))

    # --- Threshold tuning on validation set ---
    va_proba = clf.predict_proba(Xva)
    # Grid search per-class thresholds to maximize macro F1 on val
    from itertools import product
    best_f1 = 0
    best_thresholds = [0.25, 0.25, 0.25, 0.25]
    # Simple: try boosting class 3 threshold down (easier to predict 3)
    for t3 in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
        for t2 in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]:
            thresholds = [0.3, 0.25, t2, t3]
            preds = []
            for p in va_proba:
                # Apply thresholds: pick class with highest (proba / threshold)
                scores = [p[i] / thresholds[i] for i in range(4)]
                preds.append(np.argmax(scores))
            f1 = f1_score(yva_cls, preds, average='macro')
            if f1 > best_f1:
                best_f1 = f1
                best_thresholds = thresholds[:]
    print(f"\nBest val thresholds: {best_thresholds} (val Macro F1={best_f1:.4f})")

    # Apply to test
    te_proba = clf.predict_proba(Xte)
    tuned_preds = []
    for p in te_proba:
        scores = [p[i] / best_thresholds[i] for i in range(4)]
        tuned_preds.append(np.argmax(scores))
    tuned_preds = np.array(tuned_preds)
    tuned_f1 = f1_score(yte_cls, tuned_preds, average='macro')
    tuned_acc = accuracy_score(yte_cls, tuned_preds)
    print(f"\n=== Threshold-tuned (test) ===")
    print(f"  Macro F1: {tuned_f1:.4f}")
    print(f"  Accuracy: {tuned_acc:.4f}")
    print(classification_report(yte_cls, tuned_preds, target_names=['0 順暢','1 車多','2 壅塞','3 嚴重']))

    # Confusion matrix
    cm = confusion_matrix(yte_cls, tuned_preds)
    print("Confusion matrix (tuned):")
    print(cm)

    # Severe recall
    severe_mask = (yte_cls == 3)
    severe_recall = (tuned_preds[severe_mask] == 3).mean() if severe_mask.sum() > 0 else 0
    print(f"\n嚴重壅塞 (Level 3) Recall: {severe_recall:.4f}")

    # Save best model
    clf.save_model(str(OUT / "section_clf_weighted.cbm"))
    reg.save_model(str(OUT / "section_reg_weighted.cbm"))
    with open(OUT / "section_feat_cols.json", "w") as f:
        json.dump(feat_cols, f)
    with open(OUT / "thresholds.json", "w") as f:
        json.dump({"thresholds": best_thresholds}, f)
    print("\n已儲存加權模型與 threshold")

if __name__ == "__main__":
    main()
