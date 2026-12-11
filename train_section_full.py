# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import json
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error, classification_report

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)
FEAT_DIR = ROOT / "data/processed"

def load_year(yr):
    path = FEAT_DIR / f"section_features_{yr}.parquet"
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df

def prepare(df):
    drop = ["date","corridor_id","section_id","GantryFrom","GantryTo","event_type","event_id",
            "speed_kmh","volume_15m","travel_time_min","heavy_share","congestion_level"]
    feat_cols = json.load(open(OUT / "section_feat_cols.json")) if (OUT / "section_feat_cols.json").exists() else None
    if feat_cols is None:
        feat_cols = [c for c in df.columns if c not in drop and c != "congestion_level"]
        feat_cols = [c for c in feat_cols if df[c].dtype != object]
    y_cls = df["congestion_level"].astype(int).to_numpy()
    y_reg = df["speed_kmh"].astype(float).to_numpy()
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    return X, y_cls, y_reg, feat_cols

def main():
    # Load training data (2023-2024)
    print("Loading 2023 + 2024...")
    train = pd.concat([load_year(2023), load_year(2024)], ignore_index=True)
    print(f"  train raw: {len(train)}")
    train = train.sample(frac=0.2, random_state=42).reset_index(drop=True)
    print(f"  train sampled: {len(train)}")

    print("Loading 2025 (val)...")
    val = load_year(2025)
    print(f"  val: {len(val)}")

    print("Loading 2026 (test)...")
    test = load_year(2026)
    print(f"  test: {len(test)}")

    Xtr, ytr_cls, ytr_reg, feat_cols = prepare(train)
    Xva, yva_cls, yva_reg, _ = prepare(val)
    Xte, yte_cls, yte_reg, _ = prepare(test)
    Xva = Xva[feat_cols]; Xte = Xte[feat_cols]

    # Save feat cols
    with open(OUT / "section_feat_cols.json", "w") as f:
        json.dump(feat_cols, f)

    print(f"num features: {len(feat_cols)}")

    # Train classifier
    print("\nTraining classifier...")
    clf = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.08,
                             loss_function='MultiClass', eval_metric='TotalF1',
                             random_seed=42, verbose=50)
    clf.fit(Xtr, ytr_cls, eval_set=(Xva, yva_cls), early_stopping_rounds=40)

    # Train regressor
    print("\nTraining regressor...")
    reg = CatBoostRegressor(iterations=300, depth=6, learning_rate=0.08,
                            loss_function='RMSE', eval_metric='MAE',
                            random_seed=42, verbose=50)
    reg.fit(Xtr, ytr_reg, eval_set=(Xva, yva_reg), early_stopping_rounds=40)

    # Evaluate
    pred_cls = clf.predict(Xte).flatten().astype(int)
    pred_speed = reg.predict(Xte)
    macro_f1 = f1_score(yte_cls, pred_cls, average='macro')
    acc = accuracy_score(yte_cls, pred_cls)
    speed_mae = mean_absolute_error(yte_reg, pred_speed)
    severe_recall = (pred_cls[yte_cls==3] == 3).mean()

    print("\n=== Section-level 2026 (full test) ===")
    print(f"  Macro F1: {macro_f1:.4f}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Speed MAE: {speed_mae:.4f} km/h")
    print(f"  嚴重壅塞 Recall: {severe_recall:.4f}")
    print(classification_report(yte_cls, pred_cls, target_names=['0 順暢','1 車多','2 壅塞','3 嚴重']))

    # Save
    clf.save_model(str(OUT / "section_clf.cbm"))
    reg.save_model(str(OUT / "section_reg.cbm"))
    print("\n已儲存模型")

if __name__ == "__main__":
    main()