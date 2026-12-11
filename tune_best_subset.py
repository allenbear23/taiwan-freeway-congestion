# -*- coding: utf-8 -*-
"""Tune CatBoost on best subset C+CAL+STRUCT+TR with early stopping + hyperparam search."""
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
    tr["date"] = pd.to_datetime(tr["date"])
    te["date"] = pd.to_datetime(te["date"])
    return tr, te


def select_features(train, test, cands):
    return o2.select_features(train, test, cands)


BEST_FEATS = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS


def cls_metrics(y_true, proba, pred):
    one_hot = np.eye(4, dtype=float)[y_true]
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "severe_recall": float(recall_score(y_true >= 2, pred >= 2, zero_division=0)),
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1, 2, 3])),
        "brier": float(np.mean(np.sum((proba - one_hot) ** 2, axis=1))),
    }


def main():
    # Tune on 2023 -> 2024
    tr24, va24 = load_split("2024")
    feats24 = select_features(tr24, va24, BEST_FEATS)
    Xtr = tr24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xva = va24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr24["congestion_level"].astype(int).to_numpy()
    yva = va24["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr24["travel_time_min"].astype(float).to_numpy()
    yreg_va = va24["travel_time_min"].astype(float).to_numpy()
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr)

    # Hyperparameter grid search (manual)
    best = None
    configs = [
        (6, 0.05, 1000, 50),
        (8, 0.05, 1000, 50),
        (6, 0.03, 1500, 80),
        (6, 0.08, 800, 40),
        (5, 0.05, 1000, 50),
    ]
    for depth, lr, iters, es in configs:
        clf = CatBoostClassifier(
            loss_function="MultiClass", iterations=iters, depth=depth, learning_rate=lr,
            verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(),
            early_stopping_rounds=es, l2_leaf_reg=3.0,
        )
        clf.fit(Xtr, ytr, eval_set=(Xva, yva))
        proba_va = clf.predict_proba(Xva)
        pred_va = proba_va.argmax(axis=1)
        mf1 = f1_score(yva, pred_va, labels=[0, 1, 2, 3], average="macro", zero_division=0)
        print(f"depth={depth} lr={lr} iters={iters} es={es} best_iter={clf.best_iteration_} macro_f1_va={mf1:.4f}")
        if best is None or mf1 > best[0]:
            best = (mf1, depth, lr, iters, es, clf.best_iteration_)

    mf1, depth, lr, iters, es, best_iter = best
    print(f"\nBest clf: depth={depth} lr={lr} best_iter={best_iter} macro_f1_va={mf1:.4f}")

    # Regressors early stopping
    def fit_reg(alpha):
        reg = CatBoostRegressor(
            loss_function=f"Quantile:alpha={alpha}", iterations=1000, depth=depth,
            learning_rate=lr, verbose=0, thread_count=8, random_seed=42,
            early_stopping_rounds=es, l2_leaf_reg=3.0,
        )
        reg.fit(Xtr, yreg_tr, eval_set=(Xva, yreg_va))
        return reg, reg.best_iteration_

    reg50, bi50 = fit_reg(0.5)
    reg90, bi90 = fit_reg(0.9)
    print(f"Best reg: p50_iter={bi50} p90_iter={bi90}")

    # Final on 2023-2024
    tr25, te25 = load_split("2025")
    feats25 = select_features(tr25, te25, BEST_FEATS)
    Xtr2 = tr25[feats25].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte2 = te25[feats25].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr2 = tr25["congestion_level"].astype(int).to_numpy()
    yte2 = te25["congestion_level"].astype(int).to_numpy()
    yreg2 = tr25["travel_time_min"].astype(float).to_numpy()
    yreg_te2 = te25["travel_time_min"].astype(float).to_numpy()
    cw2 = compute_class_weight("balanced", classes=np.arange(4), y=ytr2)

    clf_final = CatBoostClassifier(
        loss_function="MultiClass", iterations=best_iter, depth=depth, learning_rate=lr,
        verbose=0, thread_count=8, random_seed=42, class_weights=cw2.tolist(),
        l2_leaf_reg=3.0,
    )
    clf_final.fit(Xtr2, ytr2)
    proba = clf_final.predict_proba(Xte2)
    pred = proba.argmax(axis=1)

    reg50_final = CatBoostRegressor(
        loss_function="Quantile:alpha=0.5", iterations=bi50, depth=depth, learning_rate=lr,
        verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=3.0,
    )
    reg90_final = CatBoostRegressor(
        loss_function="Quantile:alpha=0.9", iterations=bi90, depth=depth, learning_rate=lr,
        verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=3.0,
    )
    reg50_final.fit(Xtr2, yreg2)
    reg90_final.fit(Xtr2, yreg2)
    p50 = np.asarray(reg50_final.predict(Xte2), dtype=float)
    p90 = np.asarray(reg90_final.predict(Xte2), dtype=float)
    p90 = np.maximum(p90, p50)

    m = cls_metrics(yte2, proba, pred)
    m["p50_mae"] = float(np.mean(np.abs(yreg_te2 - p50)))
    m["p90_coverage"] = float(np.mean(yreg_te2 <= p90))
    print("\nTuned best subset CatBoost (2025):")
    for k in ["macro_f1", "severe_recall", "log_loss", "brier", "p50_mae", "p90_coverage"]:
        print(f"  {k}: {m[k]:.4f}")

    # Save
    pd.DataFrame([{"model": "CatBoost_tuned_subset", "depth": depth, "lr": lr,
                   "best_iter": best_iter, "bi50": bi50, "bi90": bi90, **m}]).to_csv(
        OUT / "catboost_tuned_subset_metrics.csv", index=False, encoding="utf-8-sig")

    # Save predictions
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
    outp.to_csv(OUT / "predictions_2025_catboost_subset.csv", index=False, encoding="utf-8-sig")
    print("saved predictions_2025_catboost_subset.csv")


if __name__ == "__main__":
    main()
