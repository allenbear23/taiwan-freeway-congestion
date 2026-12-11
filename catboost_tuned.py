# -*- coding: utf-8 -*-
"""CatBoost with early stopping on 2024 validation, then final on 2023-2024."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, log_loss, recall_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import optimize_v2 as o2

OUT = Path("outputs/optimized")
OUT.mkdir(parents=True, exist_ok=True)


def load_split(tag):
    tr = pd.read_parquet(Path("data/processed") / f"v2_train_{tag}.parquet")
    te = pd.read_parquet(Path("data/processed") / f"v2_test_{tag}.parquet")
    tr["date"] = pd.to_datetime(tr["date"])
    te["date"] = pd.to_datetime(te["date"])
    return tr, te


def select_features(train, test, cands):
    return o2.select_features(train, test, cands)


def main():
    # Tune on 2023 -> 2024
    tr24, va24 = load_split("2024")
    feats24 = select_features(tr24, va24, o2.FEATURE_SETS["V2"])
    Xtr = tr24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xva = va24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr24["congestion_level"].astype(int).to_numpy()
    yva = va24["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr24["travel_time_min"].astype(float).to_numpy()
    yreg_va = va24["travel_time_min"].astype(float).to_numpy()

    # class weights
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr)

    clf = CatBoostClassifier(
        loss_function="MultiClass", iterations=1000, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(),
        early_stopping_rounds=50,
    )
    clf.fit(Xtr, ytr, eval_set=(Xva, yva))
    best_iter = clf.best_iteration_
    print(f"CatBoost clf best_iter={best_iter}")

    # Fit regressors with early stopping on 2024
    def fit_reg(alpha):
        reg = CatBoostRegressor(
            loss_function=f"Quantile:alpha={alpha}", iterations=1000, depth=6,
            learning_rate=0.05, verbose=0, thread_count=8, random_seed=42,
            early_stopping_rounds=50,
        )
        reg.fit(Xtr, yreg_tr, eval_set=(Xva, yreg_va))
        return reg, reg.best_iteration_

    reg50, bi50 = fit_reg(0.5)
    reg90, bi90 = fit_reg(0.9)
    print(f"CatBoost reg best_iter p50={bi50} p90={bi90}")

    # Final: retrain on 2023-2024 with best iterations
    tr25, te25 = load_split("2025")
    feats25 = select_features(tr25, te25, o2.FEATURE_SETS["V2"])
    Xtr2 = tr25[feats25].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte2 = te25[feats25].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr2 = tr25["congestion_level"].astype(int).to_numpy()
    yte2 = te25["congestion_level"].astype(int).to_numpy()
    yreg2 = tr25["travel_time_min"].astype(float).to_numpy()
    yreg_te2 = te25["travel_time_min"].astype(float).to_numpy()
    cw2 = compute_class_weight("balanced", classes=np.arange(4), y=ytr2)

    clf_final = CatBoostClassifier(
        loss_function="MultiClass", iterations=best_iter, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42, class_weights=cw2.tolist(),
    )
    clf_final.fit(Xtr2, ytr2)
    proba = clf_final.predict_proba(Xte2)
    pred = proba.argmax(axis=1)

    reg50_final = CatBoostRegressor(
        loss_function="Quantile:alpha=0.5", iterations=bi50, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42,
    )
    reg90_final = CatBoostRegressor(
        loss_function="Quantile:alpha=0.9", iterations=bi90, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42,
    )
    reg50_final.fit(Xtr2, yreg2)
    reg90_final.fit(Xtr2, yreg2)
    p50 = np.asarray(reg50_final.predict(Xte2), dtype=float)
    p90 = np.asarray(reg90_final.predict(Xte2), dtype=float)
    p90 = np.maximum(p90, p50)

    m = o2.compute_metrics(yte2, proba, pred, yreg_te2, p50, p90)
    m = o2.fix_severe_precision(m, yte2, pred)
    print("CatBoost tuned (early stopping):")
    for k in ["macro_f1", "severe_recall", "severe_precision", "log_loss", "brier",
              "p50_mae", "p90_coverage", "ece", "p90_pinball"]:
        print(f"  {k}: {m[k]:.4f}")

    # save
    out = pd.DataFrame([{"model": "CatBoost_tuned", **m}])
    out.to_csv(OUT / "catboost_tuned_metrics.csv", index=False, encoding="utf-8-sig")
    print("saved catboost_tuned_metrics.csv")

    # walk-forward 2024
    tr24b, te24b = load_split("2024")
    feats24b = select_features(tr24b, te24b, o2.FEATURE_SETS["V2"])
    Xtr24 = tr24b[feats24b].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte24 = te24b[feats24b].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr24 = tr24b["congestion_level"].astype(int).to_numpy()
    yte24 = te24b["congestion_level"].astype(int).to_numpy()
    yreg24 = tr24b["travel_time_min"].astype(float).to_numpy()
    yreg_te24 = te24b["travel_time_min"].astype(float).to_numpy()
    cw24 = compute_class_weight("balanced", classes=np.arange(4), y=ytr24)

    clf24 = CatBoostClassifier(
        loss_function="MultiClass", iterations=best_iter, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42, class_weights=cw24.tolist(),
    )
    clf24.fit(Xtr24, ytr24)
    proba24 = clf24.predict_proba(Xte24)
    pred24 = proba24.argmax(axis=1)
    reg50_24 = CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=bi50, depth=6,
                                 learning_rate=0.05, verbose=0, thread_count=8, random_seed=42)
    reg90_24 = CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=bi90, depth=6,
                                 learning_rate=0.05, verbose=0, thread_count=8, random_seed=42)
    reg50_24.fit(Xtr24, yreg24)
    reg90_24.fit(Xtr24, yreg24)
    p50_24 = np.asarray(reg50_24.predict(Xte24), dtype=float)
    p90_24 = np.asarray(reg90_24.predict(Xte24), dtype=float)
    p90_24 = np.maximum(p90_24, p50_24)
    m24 = o2.compute_metrics(yte24, proba24, pred24, yreg_te24, p50_24, p90_24)
    m24 = o2.fix_severe_precision(m24, yte24, pred24)
    print("CatBoost tuned (2024 fold):")
    for k in ["macro_f1", "severe_recall", "severe_precision", "log_loss", "brier",
              "p50_mae", "p90_coverage", "ece", "p90_pinball"]:
        print(f"  {k}: {m24[k]:.4f}")

    # save predictions
    base = pd.DataFrame({
        "date": te25["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": te25["corridor_id"],
        "time_slot_15m": te25["time_slot_15m"],
        "y_true_class": yte2,
    })
    outp = base.copy()
    outp["y_pred_class"] = pred
    outp["p50"] = p50
    outp["p90"] = p90
    for c in range(4):
        outp[f"prob_class_{c}"] = proba[:, c]
    outp.to_csv(OUT / "predictions_2025_catboost.csv", index=False, encoding="utf-8-sig")
    print("saved predictions_2025_catboost.csv")


if __name__ == "__main__":
    main()
