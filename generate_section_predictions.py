# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import json
from catboost import CatBoostRegressor, CatBoostClassifier

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)

feat_cols = json.load(open(OUT / "section_feat_cols.json"))

clf = CatBoostClassifier()
clf.load_model(str(OUT / "section_clf.cbm"))
reg = CatBoostRegressor()
reg.load_model(str(OUT / "section_reg.cbm"))

for yr in [2023, 2024, 2025, 2026]:
    print(f"=== Year {yr} ===", flush=True)
    df = pd.read_parquet(ROOT / "data/processed/section_features.parquet")
    df = df[df["date"].dt.year == yr].copy().reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    print(f"  rows: {len(df)}", flush=True)

    fc = [c for c in feat_cols if c in df.columns]
    X = df[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    n = len(df)
    chunk = 200000
    preds = np.zeros(n, dtype=np.int8)
    proba = np.zeros((n, 4), dtype=np.float32)
    ptime = np.zeros(n, dtype=np.float32)

    for i in range(0, n, chunk):
        sl = slice(i, min(i + chunk, n))
        Xc = X.iloc[sl]
        p = clf.predict_proba(Xc)
        preds[sl] = p.argmax(axis=1).astype(np.int8)
        proba[sl] = p.astype(np.float32)
        ptime[sl] = reg.predict(Xc).astype(np.float32)
        print(f"  chunk {i//chunk+1}/{(n+chunk-1)//chunk}", flush=True)

    out = pd.DataFrame({
        "date": df["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": df["corridor_id"],
        "section_id": df["section_id"],
        "GantryFrom": df["GantryFrom"],
        "GantryTo": df["GantryTo"],
        "km_from": df["km_from"],
        "dist_km": df["dist_km"],
        "time_slot_15m": df["time_slot_15m"],
        "y_pred_class": preds.astype(int),
        "p50": ptime,
    })
    for c in range(4):
        out[f"prob_class_{c}"] = proba[:, c]

    out.to_csv(OUT / f"section_predictions_{yr}.csv", index=False, encoding="utf-8-sig")
    print(f"  saved section_predictions_{yr}.csv: {len(out)} rows", flush=True)
    del df, X, out, proba, ptime, preds
print("ALL DONE")
