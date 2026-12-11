# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import json
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"

def load_data():
    df = pd.read_parquet(ROOT / "data/processed/section_features.parquet")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df

def prepare(df):
    drop = ["date","corridor_id","section_id","GantryFrom","GantryTo","event_type","event_id",
            "speed_kmh","volume_15m","travel_time_min","heavy_share","congestion_level"]
    y_cls = df["congestion_level"].astype(int).to_numpy()
    feat_cols = json.load(open(OUT / "section_feat_cols.json"))
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    return X, y_cls, feat_cols

def main():
    df = load_data()
    val = df[df["date"].dt.year == 2025].copy()
    test = df[df["date"].dt.year == 2026].copy()

    Xva, yva_cls, feat_cols = prepare(val)
    Xte, yte_cls, _ = prepare(test)

    # Load original model
    clf = CatBoostClassifier()
    clf.load_model(str(OUT / "section_clf.cbm"))
    print("Loaded original model")

    # Baseline
    pred_base = clf.predict(Xte).flatten().astype(int)
    print("\n=== Original (argmax) ===")
    print(f"  Macro F1: {f1_score(yte_cls, pred_base, average='macro'):.4f}")
    print(f"  Accuracy: {accuracy_score(yte_cls, pred_base):.4f}")
    severe_recall = (pred_base[yte_cls==3] == 3).mean()
    print(f"  嚴重壅塞 Recall: {severe_recall:.4f}")

    # Tune thresholds on val
    va_proba = clf.predict_proba(Xva)
    te_proba = clf.predict_proba(Xte)

    best_f1 = 0
    best_thresholds = [0.25]*4
    # Grid search
    for t0 in [0.2, 0.25, 0.3, 0.35]:
        for t1 in [0.15, 0.2, 0.25, 0.3, 0.35]:
            for t2 in [0.1, 0.15, 0.2, 0.25, 0.3]:
                for t3 in [0.05, 0.1, 0.15, 0.2, 0.25]:
                    thresholds = [t0, t1, t2, t3]
                    preds = []
                    for p in va_proba:
                        scores = [p[i] / thresholds[i] for i in range(4)]
                        preds.append(np.argmax(scores))
                    f1 = f1_score(yva_cls, preds, average='macro')
                    if f1 > best_f1:
                        best_f1 = f1
                        best_thresholds = thresholds[:]
    print(f"\nBest val thresholds: {best_thresholds} (val Macro F1={best_f1:.4f})")

    # Apply to test
    tuned_preds = []
    for p in te_proba:
        scores = [p[i] / best_thresholds[i] for i in range(4)]
        tuned_preds.append(np.argmax(scores))
    tuned_preds = np.array(tuned_preds)
    tuned_f1 = f1_score(yte_cls, tuned_preds, average='macro')
    tuned_acc = accuracy_score(yte_cls, tuned_preds)
    tuned_severe = (tuned_preds[yte_cls==3] == 3).mean()
    print(f"\n=== Threshold-tuned (test) ===")
    print(f"  Macro F1: {tuned_f1:.4f}")
    print(f"  Accuracy: {tuned_acc:.4f}")
    print(f"  嚴重壅塞 Recall: {tuned_severe:.4f}")
    print(classification_report(yte_cls, tuned_preds, target_names=['0 順暢','1 車多','2 壅塞','3 嚴重']))

    # Save thresholds
    with open(OUT / "thresholds_tuned.json", "w") as f:
        json.dump({"thresholds": best_thresholds}, f)
    print(f"\n已儲存 thresholds: {best_thresholds}")

if __name__ == "__main__":
    main()
