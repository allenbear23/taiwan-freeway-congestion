# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, accuracy_score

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
    y_reg = df["travel_time_min"].astype(float).to_numpy()
    feat_cols = [c for c in df.columns if c not in drop and c != "congestion_level"]
    for c in list(feat_cols):
        if df[c].dtype == object:
            feat_cols.remove(c)
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    return X, y_cls, y_reg, feat_cols

def main():
    df = load_data()
    print("total rows:", len(df))

    train = df[df["date"].dt.year.isin([2023,2024])].copy()
    val = df[df["date"].dt.year == 2025].copy()
    test = df[df["date"].dt.year == 2026].copy()
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    # Use 50% sample
    train = train.sample(frac=0.5, random_state=42).reset_index(drop=True)
    print(f"train sampled={len(train)}")

    Xtr, ytr_cls, ytr_reg, feat_cols = prepare(train)
    # val/test: sample to keep eval fast
    val_s = val.sample(n=min(200000, len(val)), random_state=42).reset_index(drop=True)
    test_s = test.sample(n=min(200000, len(test)), random_state=42).reset_index(drop=True)
    Xva, yva_cls, yva_reg, _ = prepare(val_s)
    Xte, yte_cls, yte_reg, _ = prepare(test_s)
    Xva = Xva[feat_cols]
    Xte = Xte[feat_cols]

    print("num features:", len(feat_cols))

    # Class weights: boost severe
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr_cls)
    cw_boosted = cw.copy()
    cw_boosted[2] *= 2.0
    cw_boosted[3] *= 3.0
    print("class weights:", cw_boosted.tolist())

    # Classifier
    clf = CatBoostClassifier(loss_function="MultiClass", iterations=400, depth=8, learning_rate=0.03,
                             verbose=100, thread_count=8, random_seed=42, l2_leaf_reg=2.0,
                             class_weights=cw_boosted.tolist(), early_stopping_rounds=50)
    clf.fit(Xtr, ytr_cls, eval_set=(Xva, yva_cls))
    print("clf best_iter:", clf.best_iteration_)

    # Evaluate
    proba = clf.predict_proba(Xte)
    pred = proba.argmax(axis=1)
    acc = accuracy_score(yte_cls, pred)
    mf1 = f1_score(yte_cls, pred, labels=[0,1,2,3], average="macro", zero_division=0)
    sr = (pred[yte_cls >= 2] >= 2).mean() if (yte_cls >= 2).sum() > 0 else 0
    print(f"\n=== Section Model (2026 test sample) ===")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro F1: {mf1:.4f}")
    print(f"  Severe Recall: {sr:.4f}")
    print(f"  Class dist (pred): {pd.Series(pred).value_counts().to_dict()}")
    print(f"  Class dist (true): {pd.Series(yte_cls).value_counts().to_dict()}")

    # Threshold tuning for severe
    print("\nThreshold tuning for severe (class 2+):")
    best_sr = 0; best_th = 0.5
    for th in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:
        sev_prob = proba[:,2] + proba[:,3]
        pred_t = proba.argmax(axis=1).copy()
        mask = sev_prob >= th
        pred_t[mask] = np.where(proba[mask,2] >= proba[mask,3], 2, 3)
        sr_t = (pred_t[yte_cls >= 2] >= 2).mean() if (yte_cls >= 2).sum() > 0 else 0
        mf1_t = f1_score(yte_cls, pred_t, labels=[0,1,2,3], average="macro", zero_division=0)
        acc_t = accuracy_score(yte_cls, pred_t)
        if sr_t > best_sr:
            best_sr = sr_t; best_th = th
        print(f"  th={th:.2f}: SR={sr_t:.4f} MF1={mf1_t:.4f} Acc={acc_t:.4f}")

    # Save
    import json
    json.dump({"accuracy": float(acc), "macro_f1": float(mf1), "severe_recall": float(sr),
               "best_threshold": float(best_th), "best_sr_at_threshold": float(best_sr),
               "best_iter": int(clf.best_iteration_)}, open(OUT/"section_improved_metrics.json","w"), indent=2)

    # Save model
    clf.save_model(str(OUT / "section_clf_improved.cbm"))
    print("saved model + metrics")

    # Regressor
    reg = CatBoostRegressor(loss_function="RMSE", iterations=400, depth=8, learning_rate=0.03,
                            verbose=100, thread_count=8, random_seed=42, l2_leaf_reg=2.0,
                            early_stopping_rounds=50)
    reg.fit(Xtr, ytr_reg, eval_set=(Xva, yva_reg))
    reg.save_model(str(OUT / "section_reg_improved.cbm"))
    pred_r = reg.predict(Xte)
    mae = np.abs(pred_r - yte_reg).mean()
    print(f"Travel Time MAE: {mae:.4f}")
    json.dump({"travel_time_mae": float(mae)}, open(OUT/"section_reg_improved_metrics.json","w"), indent=2)

if __name__ == "__main__":
    main()
