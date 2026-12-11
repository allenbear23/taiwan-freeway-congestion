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
    tr, te = load_split("2026")
    feats = select_features(tr, te, BEST_FEATS)
    print(f"features={len(feats)} train={len(tr)} test={len(te)}")

    Xtr = tr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr["congestion_level"].astype(int).to_numpy()
    yte = te["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr["travel_time_min"].astype(float).to_numpy()
    yreg_te = te["travel_time_min"].astype(float).to_numpy()
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr)

    # Tune on 2025 validation? Use 2024 val for early stopping (train 2023-2024, val 2025)
    tr25, va25 = load_split("2025")
    feats25 = select_features(tr25, va25, BEST_FEATS)
    # align feats
    feats = [f for f in feats if f in feats25]
    Xtr25 = tr25[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xva25 = va25[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr25 = tr25["congestion_level"].astype(int).to_numpy()
    yva25 = va25["congestion_level"].astype(int).to_numpy()
    yreg_tr25 = tr25["travel_time_min"].astype(float).to_numpy()
    yreg_va25 = va25["travel_time_min"].astype(float).to_numpy()
    cw25 = compute_class_weight("balanced", classes=np.arange(4), y=ytr25)

    # Train final on 2023-2025 with best params from tuning (depth=8, lr=0.05)
    Xtr_full = tr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte_full = te[feats].apply(pd.to_numeric, errors="coerce").astype("float32")

    clf = CatBoostClassifier(loss_function="MultiClass", iterations=104, depth=8, learning_rate=0.05,
                             verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(), l2_leaf_reg=3.0)
    clf.fit(Xtr_full, ytr)
    proba = clf.predict_proba(Xte_full)
    pred = proba.argmax(axis=1)

    reg50 = CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=85, depth=8, learning_rate=0.05,
                              verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=3.0)
    reg90 = CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=118, depth=8, learning_rate=0.05,
                              verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=3.0)
    reg50.fit(Xtr_full, yreg_tr)
    reg90.fit(Xtr_full, yreg_tr)
    p50 = np.asarray(reg50.predict(Xte_full), dtype=float)
    p90 = np.asarray(reg90.predict(Xte_full), dtype=float)
    p90 = np.maximum(p90, p50)

    # Metrics
    from sklearn.metrics import brier_score_loss
    one_hot = np.eye(4, dtype=float)[yte]
    mf1 = f1_score(yte, pred, labels=[0,1,2,3], average="macro", zero_division=0)
    sr = recall_score(yte >= 2, pred >= 2, zero_division=0)
    ll = log_loss(yte, proba, labels=[0,1,2,3])
    brier = float(np.mean(np.sum((proba - one_hot)**2, axis=1)))
    p50_mae = float(np.mean(np.abs(yreg_te - p50)))
    p90_cov = float(np.mean(yreg_te <= p90))
    print(f"\n=== 2026 Validation (CatBoost tuned subset) ===")
    print(f"  n_test={len(te)}")
    print(f"  Macro F1: {mf1:.4f}")
    print(f"  Severe Recall: {sr:.4f}")
    print(f"  Log Loss: {ll:.4f}")
    print(f"  Brier: {brier:.4f}")
    print(f"  P50 MAE: {p50_mae:.4f}")
    print(f"  P90 Coverage: {p90_cov:.4f}")
    print(f"  P90 Mean Width: {float(np.mean(p90-p50)):.4f}")

    # Save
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
    outp.to_csv(OUT / "predictions_2026_catboost.csv", index=False, encoding="utf-8-sig")

    # Per-corridor
    print("\n--- Per-corridor 2026 ---")
    for cor in ["N1_SB", "N5_NB", "N5_SB"]:
        mask = te["corridor_id"].to_numpy() == cor
        mf1_c = f1_score(yte[mask], pred[mask], labels=[0,1,2,3], average="macro", zero_division=0)
        sr_c = recall_score(yte[mask] >= 2, pred[mask] >= 2, zero_division=0)
        mae_c = float(np.mean(np.abs(yreg_te[mask] - p50[mask])))
        print(f"  {cor}: n={mask.sum()} macro_f1={mf1_c:.4f} severe_recall={sr_c:.4f} p50_mae={mae_c:.4f}")

    pd.DataFrame([{"model": "CatBoost_tuned_subset", "test_year": 2026, "n_test": len(te),
                   "macro_f1": mf1, "severe_recall": sr, "log_loss": ll, "brier": brier,
                   "p50_mae": p50_mae, "p90_coverage": p90_cov}]).to_csv(
        OUT / "validation_2026_metrics.csv", index=False, encoding="utf-8-sig")
    print("\nsaved validation_2026_metrics.csv and predictions_2026_catboost.csv")

if __name__ == "__main__":
    main()
