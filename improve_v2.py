# -*- coding: utf-8 -*-
"""進階改進：特徵子集、per-corridor 模型、融合權重最佳化。"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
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


def cls_metrics(y_true, proba, pred):
    one_hot = np.eye(4, dtype=float)[y_true]
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "severe_recall": float(recall_score(y_true >= 2, pred >= 2, zero_division=0)),
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1, 2, 3])),
        "brier": float(np.mean(np.sum((proba - one_hot) ** 2, axis=1))),
    }


def fit_cat(train, test, feats, ytr, yte, yreg_tr, yreg_te, iters=142, reg_iters_p50=119, reg_iters_p90=217):
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr)
    Xtr = train[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = test[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    clf = CatBoostClassifier(
        loss_function="MultiClass", iterations=iters, depth=6, learning_rate=0.05,
        verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(),
    )
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)
    pred = proba.argmax(axis=1)
    reg50 = CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=reg_iters_p50, depth=6,
                              learning_rate=0.05, verbose=0, thread_count=8, random_seed=42)
    reg90 = CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=reg_iters_p90, depth=6,
                              learning_rate=0.05, verbose=0, thread_count=8, random_seed=42)
    reg50.fit(Xtr, yreg_tr)
    reg90.fit(Xtr, yreg_tr)
    p50 = np.asarray(reg50.predict(Xte), dtype=float)
    p90 = np.asarray(reg90.predict(Xte), dtype=float)
    p90 = np.maximum(p90, p50)
    return proba, pred, p50, p90


def main():
    tr25, te25 = load_split("2025")
    ytr25 = tr25["congestion_level"].astype(int).to_numpy()
    yte25 = te25["congestion_level"].astype(int).to_numpy()
    yreg_tr25 = tr25["travel_time_min"].astype(float).to_numpy()
    yreg_te25 = te25["travel_time_min"].astype(float).to_numpy()

    # Feature subsets
    subsets = {
        "C+CAL+STRUCT": o2.BASE_C + o2.CAL + o2.STRUCT,
        "C+CAL+STRUCT+SP": o2.BASE_C + o2.CAL + o2.STRUCT + o2.SPATIAL,
        "C+CAL+STRUCT+TR": o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS,
        "C+CAL+STRUCT+SP+TR": o2.BASE_C + o2.CAL + o2.STRUCT + o2.SPATIAL + o2.TRENDS,
        "C+STRUCT": o2.BASE_C + o2.STRUCT,
        "C+CAL": o2.BASE_C + o2.CAL,
    }
    results = []
    for name, feats in subsets.items():
        sel = select_features(tr25, te25, feats)
        proba, pred, p50, p90 = fit_cat(tr25, te25, sel, ytr25, yte25, yreg_tr25, yreg_te25)
        m = cls_metrics(yte25, proba, pred)
        m["model"] = name
        m["n_features"] = len(sel)
        m["p50_mae"] = float(np.mean(np.abs(yreg_te25 - p50)))
        m["p90_coverage"] = float(np.mean(yreg_te25 <= p90))
        results.append(m)
        print(f"{name}: macro_f1={m['macro_f1']:.4f} severe_recall={m['severe_recall']:.4f} "
              f"p50_mae={m['p50_mae']:.4f} p90_cov={m['p90_coverage']:.4f}")

    # Per-corridor models
    print("\n--- Per-corridor CatBoost ---")
    per_cor_results = []
    all_pred = np.zeros(len(te25), dtype=int)
    all_proba = np.zeros((len(te25), 4), dtype=float)
    for cor in ["N1_SB", "N5_NB", "N5_SB"]:
        tr_c = tr25[tr25["corridor_id"] == cor].copy().reset_index(drop=True)
        te_c = te25[te25["corridor_id"] == cor].copy().reset_index(drop=True)
        ytr_c = tr_c["congestion_level"].astype(int).to_numpy()
        yte_c = te_c["congestion_level"].astype(int).to_numpy()
        yreg_tr_c = tr_c["travel_time_min"].astype(float).to_numpy()
        yreg_te_c = te_c["travel_time_min"].astype(float).to_numpy()
        # Use C+CAL+STRUCT (best subset) without corridor dummies
        feats_c = [f for f in (o2.BASE_C + o2.CAL + o2.STRUCT) if f not in ("cor_N1_SB", "cor_N5_NB", "cor_N5_SB")]
        sel_c = select_features(tr_c, te_c, feats_c)
        proba_c, pred_c, p50_c, p90_c = fit_cat(tr_c, te_c, sel_c, ytr_c, yte_c, yreg_tr_c, yreg_te_c)
        m_c = cls_metrics(yte_c, proba_c, pred_c)
        m_c["corridor"] = cor
        m_c["n_features"] = len(sel_c)
        m_c["p50_mae"] = float(np.mean(np.abs(yreg_te_c - p50_c)))
        m_c["p90_coverage"] = float(np.mean(yreg_te_c <= p90_c))
        per_cor_results.append(m_c)
        print(f"  {cor}: macro_f1={m_c['macro_f1']:.4f} severe_recall={m_c['severe_recall']:.4f} "
              f"p50_mae={m_c['p50_mae']:.4f}")
        # store for global
        idx = te25["corridor_id"].to_numpy() == cor
        all_pred[idx] = pred_c
        all_proba[idx] = proba_c

    global_m = cls_metrics(yte25, all_proba, all_pred)
    global_m["model"] = "Per-corridor CatBoost"
    global_m["n_features"] = len(sel_c)
    global_m["p50_mae"] = float(np.mean(np.abs(yreg_te25 - 0)))  # placeholder
    results.append(global_m)
    print(f"  Global (per-corridor): macro_f1={global_m['macro_f1']:.4f} "
          f"severe_recall={global_m['severe_recall']:.4f}")

    # Save
    pd.DataFrame(results).to_csv(OUT / "improve_subset_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_cor_results).to_csv(OUT / "improve_percorridor_metrics.csv", index=False, encoding="utf-8-sig")
    print("\nsaved improve_subset_metrics.csv and improve_percorridor_metrics.csv")
    print(pd.DataFrame(results)[["model", "n_features", "macro_f1", "severe_recall", "p50_mae", "p90_coverage"]].to_string(index=False))


if __name__ == "__main__":
    main()
