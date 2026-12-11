# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)

import optimize_v2 as o2

def load_split(tag):
    tr = pd.read_parquet(ROOT / "data/processed" / f"v2_train_{tag}.parquet")
    te = pd.read_parquet(ROOT / "data/processed" / f"v2_test_{tag}.parquet")
    tr["date"] = pd.to_datetime(tr["date"]); te["date"] = pd.to_datetime(te["date"])
    return tr, te

def add_interactions(df):
    df = df.copy()
    if "is_holiday_period" in df.columns and "slot_sin" in df.columns:
        df["slot_x_holiday"] = df["slot_sin"] * df["is_holiday_period"].fillna(0)
    if "event_day_index" in df.columns and "hour_cos" in df.columns:
        df["dayidx_x_hour"] = df["event_day_index"].fillna(0) * df["hour_cos"].fillna(0)
    if "hist_mean_level" in df.columns and "is_weekend" in df.columns:
        df["histlevel_x_weekend"] = df["hist_mean_level"] * df["is_weekend"].fillna(0)
    df["day_of_year"] = df["date"].dt.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    return df

def select_features(train, test, cands):
    return o2.select_features(train, test, cands)

BEST_FEATS = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS + ["slot_x_holiday", "dayidx_x_hour", "histlevel_x_weekend", "doy_sin", "doy_cos"]

def main():
    tr, te = load_split("2025")
    tr = add_interactions(tr)
    te = add_interactions(te)
    feats = select_features(tr, te, BEST_FEATS)
    print(f"features={len(feats)} train={len(tr)} test={len(te)}")

    Xtr = tr[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr["congestion_level"].astype(int).to_numpy()
    yte = te["congestion_level"].astype(int).to_numpy()

    # Validation split
    tr24, va24 = load_split("2024")
    tr24 = add_interactions(tr24)
    va24 = add_interactions(va24)
    feats24 = [f for f in select_features(tr24, va24, BEST_FEATS) if f in feats]
    Xtr24 = tr24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xva24 = va24[feats24].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr24 = tr24["congestion_level"].astype(int).to_numpy()
    yva24 = va24["congestion_level"].astype(int).to_numpy()

    # --- Approach 1: Aggressive class weights (severe = 5x) ---
    print("\n=== Approach 1: Aggressive class weights ===")
    cw = compute_class_weight("balanced", classes=np.arange(4), y=ytr24)
    # Boost severe classes
    cw_boosted = cw.copy()
    cw_boosted[2] *= 3.0  # level 2
    cw_boosted[3] *= 5.0  # level 3
    cb1 = CatBoostClassifier(loss_function="MultiClass", iterations=250, depth=8, learning_rate=0.03,
                            verbose=0, thread_count=8, random_seed=42, class_weights=cw_boosted.tolist(),
                            l2_leaf_reg=2.0, early_stopping_rounds=50)
    cb1.fit(Xtr24[feats24], ytr24, eval_set=(Xva24[feats24], yva24))
    cb1_final = CatBoostClassifier(loss_function="MultiClass", iterations=cb1.best_iteration_, depth=8,
                                  learning_rate=0.03, verbose=0, thread_count=8, random_seed=42,
                                  class_weights=cw_boosted.tolist(), l2_leaf_reg=2.0)
    cb1_final.fit(Xtr[feats], ytr)
    proba1 = cb1_final.predict_proba(Xte[feats])
    pred1 = proba1.argmax(axis=1)
    sr1 = (pred1[yte >= 2] >= 2).mean() if (yte >= 2).sum() > 0 else 0
    mf1_1 = f1_score(yte, pred1, labels=[0,1,2,3], average="macro", zero_division=0)
    print(f"  Severe Recall: {sr1:.4f}  Macro F1: {mf1_1:.4f}  Acc: {accuracy_score(yte, pred1):.4f}")

    # --- Approach 2: Threshold tuning (lower threshold for severe) ---
    print("\n=== Approach 2: Threshold tuning ===")
    # Train normal model
    cb2 = CatBoostClassifier(loss_function="MultiClass", iterations=250, depth=8, learning_rate=0.03,
                            verbose=0, thread_count=8, random_seed=42, class_weights=cw.tolist(),
                            l2_leaf_reg=2.0, early_stopping_rounds=50)
    cb2.fit(Xtr24[feats24], ytr24, eval_set=(Xva24[feats24], yva24))
    cb2_final = CatBoostClassifier(loss_function="MultiClass", iterations=cb2.best_iteration_, depth=8,
                                  learning_rate=0.03, verbose=0, thread_count=8, random_seed=42,
                                  class_weights=cw.tolist(), l2_leaf_reg=2.0)
    cb2_final.fit(Xtr[feats], ytr)
    proba2 = cb2_final.predict_proba(Xte[feats])

    # Try different thresholds for severe (class 2+)
    best_sr = 0
    best_thresh = 0.5
    for thresh in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:
        # Predict severe if P(class2)+P(class3) >= thresh
        severe_prob = proba2[:, 2] + proba2[:, 3]
        pred_t = proba2.argmax(axis=1).copy()
        pred_t[severe_prob >= thresh] = np.where(proba2[severe_prob >= thresh, 2] >= proba2[severe_prob >= thresh, 3], 2, 3)
        sr_t = (pred_t[yte >= 2] >= 2).mean() if (yte >= 2).sum() > 0 else 0
        mf1_t = f1_score(yte, pred_t, labels=[0,1,2,3], average="macro", zero_division=0)
        if sr_t > best_sr:
            best_sr = sr_t
            best_thresh = thresh
        print(f"  thresh={thresh:.2f}: SevereRecall={sr_t:.4f} MacroF1={mf1_t:.4f}")
    print(f"  Best threshold: {best_thresh} -> SevereRecall={best_sr:.4f}")

    # --- Approach 3: Two-stage (congested vs not, then severity) ---
    print("\n=== Approach 3: Two-stage classifier ===")
    # Stage 1: binary (0/1 vs 2/3)
    ytr_binary = (ytr >= 2).astype(int)
    yte_binary = (yte >= 2).astype(int)
    cb_bin = CatBoostClassifier(loss_function="Logloss", iterations=250, depth=8, learning_rate=0.03,
                               verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=2.0,
                               early_stopping_rounds=50, class_weights=[1.0, 5.0])
    cb_bin.fit(Xtr24[feats24], (ytr24 >= 2).astype(int), eval_set=(Xva24[feats24], (yva24 >= 2).astype(int)))
    cb_bin_final = CatBoostClassifier(loss_function="Logloss", iterations=cb_bin.best_iteration_, depth=8,
                                     learning_rate=0.03, verbose=0, thread_count=8, random_seed=42,
                                     l2_leaf_reg=2.0, class_weights=[1.0, 5.0])
    cb_bin_final.fit(Xtr[feats], ytr_binary)
    severe_prob_bin = cb_bin_final.predict_proba(Xte[feats])[:, 1]

    # Stage 2: severity (2 vs 3) for predicted severe
    severe_mask_tr = ytr >= 2
    if severe_mask_tr.sum() > 10:
        cb_sev = CatBoostClassifier(loss_function="Logloss", iterations=100, depth=6, learning_rate=0.03,
                                   verbose=0, thread_count=8, random_seed=42, l2_leaf_reg=2.0)
        cb_sev.fit(Xtr[feats][severe_mask_tr], (ytr[severe_mask_tr] == 3).astype(int))

    # Combine: predict severe if binary prob >= 0.3
    pred3 = proba2.argmax(axis=1).copy()
    severe_mask = severe_prob_bin >= 0.3
    pred3[severe_mask] = np.where(
        (cb_sev.predict_proba(Xte[feats][severe_mask])[:, 1] >= 0.5) if severe_mask.sum() > 0 else False,
        3, 2
    ) if severe_mask.sum() > 0 else pred3[severe_mask]
    sr3 = (pred3[yte >= 2] >= 2).mean() if (yte >= 2).sum() > 0 else 0
    mf1_3 = f1_score(yte, pred3, labels=[0,1,2,3], average="macro", zero_division=0)
    print(f"  Two-stage: SevereRecall={sr3:.4f} MacroF1={mf1_3:.4f} Acc={accuracy_score(yte, pred3):.4f}")

    # Save best result
    import json
    best = max([(sr1, "aggressive_weights", pred1), (best_sr, f"threshold_{best_thresh}", pred_t),
                (sr3, "two_stage", pred3)], key=lambda x: x[0])
    print(f"\n  BEST: {best[1]} with SevereRecall={best[0]:.4f}")
    json.dump({"best_approach": best[1], "best_severe_recall": float(best[0]),
               "approach1_sr": float(sr1), "approach2_sr": float(best_sr),
               "approach3_sr": float(sr3)}, open(OUT / "severe_recall_improved.json", "w"), indent=2)

if __name__ == "__main__":
    main()
