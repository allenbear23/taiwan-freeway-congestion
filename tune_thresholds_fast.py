# -*- coding: utf-8 -*-
from __future__ import annotations
import json
import gc, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import json
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"

def read_sample_parquet(path, frac, seed=42):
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

def prepare(df, feat_cols):
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    y = df["congestion_level"].astype(int).to_numpy()
    return X, y

def main():
    feat_cols = json.load(open(OUT / "section_feat_cols.json"))

    print("Loading 2025 (val, 20% sample)...", flush=True)
    val = read_sample_parquet(ROOT / "data/processed/section_features_2025.parquet", 0.2)
    Xva, yva = prepare(val, feat_cols)
    del val
    gc.collect()
    print(f"  Xva: {Xva.shape}", flush=True)

    print("Loading 2026 (test, 20% sample)...", flush=True)
    test = read_sample_parquet(ROOT / "data/processed/section_features_2026.parquet", 0.2)
    Xte, yte = prepare(test, feat_cols)
    del test
    gc.collect()
    print(f"  Xte: {Xte.shape}", flush=True)

    clf = CatBoostClassifier()
    clf.load_model(str(OUT / "section_clf.cbm"))
    print("Loaded model", flush=True)

    pred_base = clf.predict(Xte).flatten().astype(int)
    print(f"\n=== Original (argmax) ===", flush=True)
    print(f"  Macro F1: {f1_score(yte, pred_base, average='macro'):.4f}", flush=True)
    print(f"  Accuracy: {accuracy_score(yte, pred_base):.4f}", flush=True)
    print(f"  嚴重壅塞 Recall: {(pred_base[yte==3]==3).mean():.4f}", flush=True)

    va_proba = clf.predict_proba(Xva)
    te_proba = clf.predict_proba(Xte)

    best_f1 = 0
    best_t2, best_t3 = 0.25, 0.15
    for t2 in np.arange(0.1, 0.4, 0.02):
        for t3 in np.arange(0.05, 0.3, 0.02):
            thresholds = [0.25, 0.25, t2, t3]
            preds = np.argmax(va_proba / np.array(thresholds), axis=1)
            f1 = f1_score(yva, preds, average='macro')
            if f1 > best_f1:
                best_f1 = f1
                best_t2, best_t3 = t2, t3
    print(f"\nBest: t2={best_t2:.2f}, t3={best_t3:.2f} (val Macro F1={best_f1:.4f})", flush=True)

    thresholds = [0.25, 0.25, best_t2, best_t3]
    tuned_preds = np.argmax(te_proba / np.array(thresholds), axis=1)
    tuned_f1 = f1_score(yte, tuned_preds, average='macro')
    tuned_acc = accuracy_score(yte, tuned_preds)
    tuned_severe = (tuned_preds[yte==3] == 3).mean()
    print(f"\n=== Threshold-tuned (test) ===", flush=True)
    print(f"  Macro F1: {tuned_f1:.4f}", flush=True)
    print(f"  Accuracy: {tuned_acc:.4f}", flush=True)
    print(f"  嚴重壅塞 Recall: {tuned_severe:.4f}", flush=True)

    print(f"\n已儲存 thresholds: {thresholds}", flush=True)

if __name__ == "__main__":
    main()