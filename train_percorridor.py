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

def train_one(cor, tr_all, te_all):
    tr = tr_all[tr_all["corridor_id"] == cor].copy().reset_index(drop=True)
    te = te_all[te_all["corridor_id"] == cor].copy().reset_index(drop=True)
    feats = select_features(tr, te, BEST_FEATS)
    # remove corridor dummies
    feats = [f for f in feats if not f.startswith("cor_")]
    Xtr = tr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr["congestion_level"].astype(int).to_numpy()
    yte = te["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr["travel_time_min"].astype(float).to_numpy()
    yreg_te = te["travel_time_min"].astype(float).to_numpy()
    classes = np.unique(ytr)
    cw = compute_class_weight("balanced", classes=classes, y=ytr)
    # CatBoost class_weights must match number of classes present
    clf = CatBoostClassifier(loss_function="MultiClass", iterations=200, depth=6, learning_rate=0.05,
                             verbose=0, thread_count=4, random_seed=42, class_weights=list(cw),
                             l2_leaf_reg=3.0)
    # use 2025 as val for early stopping if training 2026
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)
    # align to 4 classes
    proba_full = np.zeros((len(Xte), 4))
    for i, c in enumerate(clf.classes_):
        proba_full[:, int(c)] = proba[:, i]
    pred = proba_full.argmax(axis=1)

    reg50 = CatBoostRegressor(loss_function="Quantile:alpha=0.5", iterations=200, depth=6, learning_rate=0.05,
                              verbose=0, thread_count=4, random_seed=42, l2_leaf_reg=3.0)
    reg90 = CatBoostRegressor(loss_function="Quantile:alpha=0.9", iterations=200, depth=6, learning_rate=0.05,
                              verbose=0, thread_count=4, random_seed=42, l2_leaf_reg=3.0)
    reg50.fit(Xtr, yreg_tr)
    reg90.fit(Xtr, yreg_tr)
    p50 = np.asarray(reg50.predict(Xte), dtype=float)
    p90 = np.asarray(reg90.predict(Xte), dtype=float)
    p90 = np.maximum(p90, p50)

    mf1 = f1_score(yte, pred, labels=[0,1,2,3], average="macro", zero_division=0)
    sr = recall_score(yte >= 2, pred >= 2, zero_division=0)
    mae = float(np.mean(np.abs(yreg_te - p50)))
    cov = float(np.mean(yreg_te <= p90))
    print(f"  {cor}: n_tr={len(tr)} n_te={len(te)} macro_f1={mf1:.4f} severe_recall={sr:.4f} p50_mae={mae:.4f} p90_cov={cov:.4f} classes={list(clf.classes_)}")
    return te, pred, p50, p90, proba_full

def main():
    for tag in ["2025", "2026"]:
        tr, te = load_split(tag)
        print(f"\n=== {tag}: train={len(tr)} test={len(te)} ===")
        all_pred = np.zeros(len(te), dtype=int)
        all_p50 = np.zeros(len(te), dtype=float)
        all_p90 = np.zeros(len(te), dtype=float)
        all_proba = np.zeros((len(te), 4), dtype=float)
        for cor in sorted(te["corridor_id"].unique()):
            te_c, pred_c, p50_c, p90_c, proba_c = train_one(cor, tr, te)
            idx = te["corridor_id"].to_numpy() == cor
            all_pred[idx] = pred_c
            all_p50[idx] = p50_c
            all_p90[idx] = p90_c
            all_proba[idx] = proba_c
        # metrics
        yte = te["congestion_level"].astype(int).to_numpy()
        yreg_te = te["travel_time_min"].astype(float).to_numpy()
        mf1 = f1_score(yte, all_pred, labels=[0,1,2,3], average="macro", zero_division=0)
        sr = recall_score(yte >= 2, all_pred >= 2, zero_division=0)
        mae = float(np.mean(np.abs(yreg_te - all_p50)))
        cov = float(np.mean(yreg_te <= all_p90))
        print(f"  OVERALL {tag}: macro_f1={mf1:.4f} severe_recall={sr:.4f} p50_mae={mae:.4f} p90_cov={cov:.4f}")
        outp = pd.DataFrame({
            "date": te["date"].dt.strftime("%Y-%m-%d"),
            "corridor_id": te["corridor_id"],
            "time_slot_15m": te["time_slot_15m"],
            "y_true_class": yte,
            "y_pred_class": all_pred,
            "p50": all_p50,
            "p90": all_p90,
        })
        for c in range(4):
            outp[f"prob_class_{c}"] = all_proba[:, c]
        outp.to_csv(OUT / f"predictions_{tag}_percorr.csv", index=False, encoding="utf-8-sig")
        print(f"  saved predictions_{tag}_percorr.csv")

if __name__ == "__main__":
    main()
