# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import json
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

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
    feat_cols = json.load(open(OUT / "section_feat_cols.json"))
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    y = df["congestion_level"].astype(int).to_numpy()
    return X, y, feat_cols

def main():
    df = load_data()
    train = df[df["date"].dt.year.isin([2023,2024])].copy().sample(frac=0.3, random_state=42)
    val = df[df["date"].dt.year == 2025].copy()
    test = df[df["date"].dt.year == 2026].copy()

    Xtr, ytr, feat_cols = prepare(train)
    Xva, yva, _ = prepare(val)
    Xte, yte, _ = prepare(test)

    # === Stage 1: Binary (free vs congested) ===
    print("=== Stage 1: Binary (0=free, 1=congested) ===")
    ytr_bin = (ytr > 0).astype(int)
    yva_bin = (yva > 0).astype(int)
    yte_bin = (yte > 0).astype(int)

    clf1 = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.08,
                              loss_function='Logloss', eval_metric='F1',
                              random_seed=42, verbose=50)
    clf1.fit(Xtr, ytr_bin, eval_set=(Xva, yva_bin), early_stopping_rounds=40)

    pred1_val = clf1.predict(Xva).flatten().astype(int)
    pred1_test = clf1.predict(Xte).flatten().astype(int)
    print(f"  Stage1 Val F1: {f1_score(yva_bin, pred1_val):.4f}")
    print(f"  Stage1 Test F1: {f1_score(yte_bin, pred1_test):.4f}")

    # === Stage 2: 3-class on congested samples ===
    print("\n=== Stage 2: 3-class (1/2/3) on congested ===")
    # Train only on congested samples
    mask_tr = ytr > 0
    Xtr2 = Xtr[mask_tr]
    ytr2 = ytr[mask_tr]  # 1,2,3
    # Remap to 0,1,2 for CatBoost
    ytr2_mapped = ytr2 - 1

    mask_va = yva > 0
    Xva2 = Xva[mask_va]
    yva2 = yva[mask_va] - 1

    clf2 = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.08,
                              loss_function='MultiClass', eval_metric='TotalF1',
                              random_seed=42, verbose=50)
    clf2.fit(Xtr2, ytr2_mapped, eval_set=(Xva2, yva2), early_stopping_rounds=40)

    # === Combined prediction ===
    print("\n=== Combined (Two-stage) ===")
    # Test
    pred1 = clf1.predict(Xte).flatten().astype(int)
    # For samples predicted as congested, use stage 2
    final_pred = np.zeros(len(Xte), dtype=int)
    congested_mask = pred1 == 1
    if congested_mask.sum() > 0:
        stage2_preds = clf2.predict(Xte[congested_mask]).flatten().astype(int)
        final_pred[congested_mask] = stage2_preds + 1  # remap back

    macro_f1 = f1_score(yte, final_pred, average='macro')
    acc = accuracy_score(yte, final_pred)
    severe_recall = (final_pred[yte==3] == 3).mean()
    print(f"  Macro F1: {macro_f1:.4f}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  嚴重壅塞 Recall: {severe_recall:.4f}")
    print(classification_report(yte, final_pred, target_names=['0 順暢','1 車多','2 壅塞','3 嚴重']))

    # Compare with single-stage
    print("\n=== Single-stage (original) for comparison ===")
    clf_single = CatBoostClassifier()
    clf_single.load_model(str(OUT / "section_clf.cbm"))
    single_pred = clf_single.predict(Xte).flatten().astype(int)
    print(f"  Macro F1: {f1_score(yte, single_pred, average='macro'):.4f}")
    print(f"  Accuracy: {accuracy_score(yte, single_pred):.4f}")
    print(f"  嚴重壅塞 Recall: {(single_pred[yte==3]==3).mean():.4f}")

    # Save models
    clf1.save_model(str(OUT / "twostage_clf1.cbm"))
    clf2.save_model(str(OUT / "twostage_clf2.cbm"))
    print("\n已儲存 Two-stage 模型")

if __name__ == "__main__":
    main()