# -*- coding: utf-8 -*-
from __future__ import annotations
import gc, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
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

def read_sample_parquet(path, frac, seed=42):
    """Read parquet in row groups, sample each, concatenate."""
    pf = pq.ParquetFile(path)
    chunks = []
    for i in range(pf.num_row_groups):
        table = pf.read_row_group(i)
        chunk = table.to_pandas()
        chunk = chunk.sample(frac=frac, random_state=seed+i)
        chunks.append(chunk)
        del table, chunk
        gc.collect()
    result = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    return result

def main():
    feat_cols = json.load(open(OUT / "section_feat_cols.json")) if (OUT / "section_feat_cols.json").exists() else None

    print("Loading training data (2023+2024, 10% sample)...", flush=True)
    tr23 = read_sample_parquet(FEAT_DIR / "section_features_2023.parquet", 0.1)
    tr23["date"] = pd.to_datetime(tr23["date"]).dt.normalize()
    print(f"  2023: {len(tr23)} sampled", flush=True)

    tr24 = read_sample_parquet(FEAT_DIR / "section_features_2024.parquet", 0.1)
    tr24["date"] = pd.to_datetime(tr24["date"]).dt.normalize()
    print(f"  2024: {len(tr24)} sampled", flush=True)

    train = pd.concat([tr23, tr24], ignore_index=True)
    del tr23, tr24
    gc.collect()
    print(f"  train total: {len(train)}", flush=True)

    if feat_cols is None:
        drop = ["date","corridor_id","section_id","GantryFrom","GantryTo","event_type","event_id",
                "speed_kmh","volume_15m","travel_time_min","heavy_share","congestion_level"]
        feat_cols = [c for c in train.columns if c not in drop and c != "congestion_level"]
        feat_cols = [c for c in feat_cols if train[c].dtype != object]

    Xtr = train[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr_cls = train["congestion_level"].astype(int).to_numpy()
    ytr_reg = train["speed_kmh"].astype(float).to_numpy()
    del train
    gc.collect()
    print(f"  Xtr: {Xtr.shape}", flush=True)

    with open(OUT / "section_feat_cols.json", "w") as f:
        json.dump(feat_cols, f)

    print("Loading 2025 (val, 20% sample)...", flush=True)
    val = read_sample_parquet(FEAT_DIR / "section_features_2025.parquet", 0.2)
    val["date"] = pd.to_datetime(val["date"]).dt.normalize()
    Xva = val[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    yva_cls = val["congestion_level"].astype(int).to_numpy()
    yva_reg = val["speed_kmh"].astype(float).to_numpy()
    del val
    gc.collect()
    print(f"  Xva: {Xva.shape}", flush=True)

    print("Loading 2026 (test, 20% sample)...", flush=True)
    test = read_sample_parquet(FEAT_DIR / "section_features_2026.parquet", 0.2)
    test["date"] = pd.to_datetime(test["date"]).dt.normalize()
    Xte = test[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    yte_cls = test["congestion_level"].astype(int).to_numpy()
    yte_reg = test["speed_kmh"].astype(float).to_numpy()
    del test
    gc.collect()
    print(f"  Xte: {Xte.shape}", flush=True)

    print("\nTraining classifier...", flush=True)
    clf = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.08,
                             loss_function='MultiClass', eval_metric='TotalF1',
                             random_seed=42, verbose=50)
    clf.fit(Xtr, ytr_cls, eval_set=(Xva, yva_cls), early_stopping_rounds=40)

    print("\nTraining regressor...", flush=True)
    reg = CatBoostRegressor(iterations=300, depth=6, learning_rate=0.08,
                            loss_function='RMSE', eval_metric='MAE',
                            random_seed=42, verbose=50)
    reg.fit(Xtr, ytr_reg, eval_set=(Xva, yva_reg), early_stopping_rounds=40)

    pred_cls = clf.predict(Xte).flatten().astype(int)
    pred_speed = reg.predict(Xte)
    macro_f1 = f1_score(yte_cls, pred_cls, average='macro')
    acc = accuracy_score(yte_cls, pred_cls)
    speed_mae = mean_absolute_error(yte_reg, pred_speed)
    severe_recall = (pred_cls[yte_cls==3] == 3).mean()

    print("\n=== Section-level 2026 (sampled test) ===", flush=True)
    print(f"  Macro F1: {macro_f1:.4f}", flush=True)
    print(f"  Accuracy: {acc:.4f}", flush=True)
    print(f"  Speed MAE: {speed_mae:.4f} km/h", flush=True)
    print(f"  嚴重壅塞 Recall: {severe_recall:.4f}", flush=True)
    print(classification_report(yte_cls, pred_cls, target_names=['0 順暢','1 車多','2 壅塞','3 嚴重']), flush=True)

    clf.save_model(str(OUT / "section_clf.cbm"))
    reg.save_model(str(OUT / "section_reg.cbm"))
    print("\n已儲存模型", flush=True)

if __name__ == "__main__":
    main()