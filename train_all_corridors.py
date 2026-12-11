# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, log_loss, recall_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import optimize_v2 as o2

OUT = Path("outputs/optimized")
OUT.mkdir(parents=True, exist_ok=True)

def load_split(tag):
    tr = pd.read_parquet(Path("data/processed") / f"v2_train_{tag}.parquet")
    te = pd.read_parquet(Path("data/processed") / f"v2_test_{tag}.parquet")
    tr["date"] = pd.to_datetime(tr["date"]); te["date"] = pd.to_datetime(te["date"])
    return tr, te

def select_features(train, test, cands):
    return o2.select_features(train, test, cands)

BEST_FEATS = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS

def main():
    # Train on 2023-2025, test on 2026
    tr = pd.concat([load_split("2024")[0], load_split("2025")[0], load_split("2026")[0].iloc[:0]], ignore_index=True) if False else None
    # Actually: train 2023-2025
    tr24, _ = load_split("2024")
    tr25, _ = load_split("2025")
    tr26test, _ = load_split("2026")  # test
    # train = 2023-2025
    df_all = pd.read_parquet(Path("data/processed/features_v2_base.parquet"))
    df_all["date"] = pd.to_datetime(df_all["date"])
    # Use prepare-style: train years 2023-2025
    # Rebuild train via v2_train_2026 (train=2023-2025, test=2026)
    tr, te = load_split("2026")
    print(f"train={len(tr)} test={len(te)}")

    feats = select_features(tr, te, BEST_FEATS)
    print(f"features={len(feats)}")

    Xtr = tr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr["congestion_level"].astype(int).to_numpy()
    yte = te["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr["travel_time_min"].astype(float).to_numpy()
    yreg_te = te["travel_time_min"].astype(float).to_numpy()
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr)

    clf = CatBoostClassifier(loss_function="MultiClass", iterations=104, depth=8, learning_rate=0.05,
                             verbose=100, thread_count=8, random_seed=42, class_weights=cw.tolist(), l2_leaf_reg=3.0)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)
    pred = proba.argmax(axis=1)

    reg50 = CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=85, depth=8, learning_rate=0.05,
                              verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=3.0)
    reg90 = CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=118, depth=8, learning_rate=0.05,
                              verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=3.0)
    reg50.fit(Xtr, yreg_tr)
    reg90.fit(Xtr, yreg_tr)
    p50 = np.asarray(reg50.predict(Xte), dtype=float)
    p90 = np.asarray(reg90.predict(Xte), dtype=float)
    p90 = np.maximum(p90, p50)

    mf1 = f1_score(yte, pred, labels=[0,1,2,3], average="macro", zero_division=0)
    sr = recall_score(yte >= 2, pred >= 2, zero_division=0)
    ll = log_loss(yte, proba, labels=[0,1,2,3])
    one_hot = np.eye(4, dtype=float)[yte]
    brier = float(np.mean(np.sum((proba - one_hot)**2, axis=1)))
    p50_mae = float(np.mean(np.abs(yreg_te - p50)))
    p90_cov = float(np.mean(yreg_te <= p90))
    print(f"\n=== Overall 2026 ===")
    print(f"  Macro F1: {mf1:.4f}  Severe Recall: {sr:.4f}  P50 MAE: {p50_mae:.4f}  P90 Cov: {p90_cov:.4f}")

    # Per corridor
    for cor in sorted(te["corridor_id"].unique()):
        mask = te["corridor_id"].to_numpy() == cor
        mf1_c = f1_score(yte[mask], pred[mask], labels=[0,1,2,3], average="macro", zero_division=0)
        sr_c = recall_score(yte[mask] >= 2, pred[mask] >= 2, zero_division=0)
        mae_c = float(np.mean(np.abs(yreg_te[mask] - p50[mask])))
        print(f"  {cor}: n={mask.sum()} macro_f1={mf1_c:.4f} severe_recall={sr_c:.4f} p50_mae={mae_c:.4f}")

    # Save predictions (for website)
    base = pd.DataFrame({
        "date": te["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": te["corridor_id"],
        "time_slot_15m": te["time_slot_15m"],
        "y_true_class": yte,
    })
    outp = base.copy()
    outp["y_pred_class"] = pred
    outp["p50"] = p50
    outp["p90"] = p90
    for c in range(4):
        outp[f"prob_class_{c}"] = proba[:, c]
    outp.to_csv(OUT / "predictions_2026_all_corridors.csv", index=False, encoding="utf-8-sig")
    print("saved predictions_2026_all_corridors.csv")

    # Also save a 2025 version for website demo (train 2023-2024 -> test 2025)
    tr25, te25 = load_split("2025")
    feats25 = select_features(tr25, te25, BEST_FEATS)
    Xtr25 = tr25[feats25].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte25 = te25[feats25].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr25 = tr25["congestion_level"].astype(int).to_numpy()
    yte25 = te25["congestion_level"].astype(int).to_numpy()
    yreg_tr25 = tr25["travel_time_min"].astype(float).to_numpy()
    yreg_te25 = te25["travel_time_min"].astype(float).to_numpy()
    cw25 = compute_class_weight("balanced", classes=np.arange(4), y=ytr25)
    clf25 = CatBoostClassifier(loss_function="MultiClass", iterations=104, depth=8, learning_rate=0.05,
                               verbose=0, thread_count=8, random_seed=42, class_weights=cw25.tolist(), l2_leaf_reg=3.0)
    clf25.fit(Xtr25, ytr25)
    proba25 = clf25.predict_proba(Xte25)
    pred25 = proba25.argmax(axis=1)
    reg50_25 = CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=85, depth=8, learning_rate=0.05,
                                 verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=3.0)
    reg90_25 = CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=118, depth=8, learning_rate=0.05,
                                 verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=3.0)
    reg50_25.fit(Xtr25, yreg_tr25)
    reg90_25.fit(Xtr25, yreg_tr25)
    p50_25 = np.asarray(reg50_25.predict(Xte25), dtype=float)
    p90_25 = np.asarray(reg90_25.predict(Xte25), dtype=float)
    p90_25 = np.maximum(p90_25, p50_25)
    out25 = pd.DataFrame({
        "date": te25["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": te25["corridor_id"],
        "time_slot_15m": te25["time_slot_15m"],
        "y_true_class": yte25,
        "y_pred_class": pred25,
        "p50": p50_25,
        "p90": p90_25,
    })
    for c in range(4):
        out25[f"prob_class_{c}"] = proba25[:, c]
    out25.to_csv(OUT / "predictions_2025_all_corridors.csv", index=False, encoding="utf-8-sig")
    print("saved predictions_2025_all_corridors.csv")
    # metrics
    mf1_25 = f1_score(yte25, pred25, labels=[0,1,2,3], average="macro", zero_division=0)
    print(f"2025 overall macro_f1={mf1_25:.4f}")

if __name__ == "__main__":
    main()
