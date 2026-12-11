# -*- coding: utf-8 -*-
"""為指定日期產生預測（day-ahead），供網站「今天/未來」使用。"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import optimize_v2 as o2
from src import features_v2 as f2
from src import model_features as mf

ROOT = Path(".").resolve()
OUT = ROOT / "outputs" / "optimized"
OUT.mkdir(parents=True, exist_ok=True)

CORRIDORS = ["N1_NB", "N1_SB", "N3_NB", "N3_SB", "N5_NB", "N5_SB"]
SLOTS = list(range(96))


def build_panel(target_date):
    rows = []
    for cor in CORRIDORS:
        for slot in SLOTS:
            rows.append({
                "date": pd.Timestamp(target_date),
                "corridor_id": cor,
                "time_slot_15m": slot,
                # dummy targets (not used as features)
                "speed_kmh": 60.0,
                "volume_15m": 1000.0,
                "travel_time_min": 30.0,
                "heavy_share": 0.1,
                "congestion_level": 1.0,
            })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def main(target_date=None):
    if target_date is None:
        target_date = pd.Timestamp.today().normalize()
    else:
        target_date = pd.Timestamp(target_date).normalize()
    print(f"Predicting for {target_date.date()}")

    # Load training data for historical features
    tr_all = pd.read_parquet(ROOT / "data" / "processed" / "v2_train_2026.parquet")
    tr_all["date"] = pd.to_datetime(tr_all["date"])

    # Build panel for target date
    panel = build_panel(target_date)

    # Load external data
    calendar, calendar_status = mf.load_calendar(ROOT)
    events = mf.build_events(calendar, not calendar.empty)
    weather_old, weather_old_status = mf.load_weather(ROOT)
    trends_old, trends_old_status, trend_keywords = mf.load_trends(ROOT)
    policy, policy_status, policy_cols = mf.load_policy(ROOT)
    static, source_status = mf.build_static_features(
        panel, events, not calendar.empty, weather_old, weather_old_status,
        trends_old, trends_old_status, policy)

    weather_ext, weather_ext_status = f2.load_weather_ext(ROOT)
    wx, wx_status = f2.build_weather_features(panel, weather_ext, weather_ext_status)
    cal = f2.build_calendar_features(panel, calendar, events)
    trends_all, trends_all_status = f2.load_trends_all(ROOT)
    tr = f2.build_trends_features(panel, trends_all)

    full = panel.copy()
    for col in static.columns:
        if col in full.columns:
            continue
        full[col] = static[col].to_numpy()
    cal_new = cal.drop(columns=[c for c in cal.columns if c in full.columns and c != "date"], errors="ignore")
    tr_new = tr.drop(columns=[c for c in tr.columns if c in full.columns and c != "date"], errors="ignore")
    for df in (wx, cal_new, tr_new):
        if df.empty:
            continue
        keys = ["date", "corridor_id"] if "corridor_id" in df.columns else ["date"]
        full = full.merge(df, on=keys, how="left", validate="many_to_one")

    # Historical features from training data
    # add_historical_features expects train/test; use training data as train, future as test
    train_for_hist = tr_all.copy()
    test_for_hist = full.copy()
    train_for_hist, test_for_hist = f2.add_historical_features(train_for_hist, test_for_hist)

    # Now predict per corridor
    # Load models? We'll train quickly on 2023-2025 (cached) - instead, use saved? No saved model.
    # Train per-corridor on the fly using 2023-2025 data (fast enough)
    BEST_FEATS = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS

    all_rows = []
    for cor in CORRIDORS:
        tr_c = tr_all[tr_all["corridor_id"] == cor].copy()
        te_c = test_for_hist[test_for_hist["corridor_id"] == cor].copy()
        feats = o2.select_features(tr_c, te_c, BEST_FEATS)
        feats = [f for f in feats if not f.startswith("cor_")]
        Xtr = tr_c[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
        Xte = te_c[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
        ytr = tr_c["congestion_level"].astype(int).to_numpy()
        yreg_tr = tr_c["travel_time_min"].astype(float).to_numpy()
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(ytr)
        cw = compute_class_weight("balanced", classes=classes, y=ytr)

        clf = CatBoostClassifier(loss_function="MultiClass", iterations=200, depth=6, learning_rate=0.05,
                                 verbose=0, thread_count=4, random_seed=42, class_weights=list(cw), l2_leaf_reg=3.0)
        clf.fit(Xtr, ytr)
        proba = clf.predict_proba(Xte)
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

        for i, slot in enumerate(SLOTS):
            row = te_c.iloc[i]
            all_rows.append({
                "date": target_date.strftime("%Y-%m-%d"),
                "corridor_id": cor,
                "time_slot_15m": slot,
                "y_pred_class": int(pred[i]),
                "p50": float(p50[i]),
                "p90": float(p90[i]),
                "prob_class_0": float(proba_full[i, 0]),
                "prob_class_1": float(proba_full[i, 1]),
                "prob_class_2": float(proba_full[i, 2]),
                "prob_class_3": float(proba_full[i, 3]),
            })
        print(f"  {cor}: done")

    out_df = pd.DataFrame(all_rows)
    out_path = OUT / f"predictions_future_{target_date.strftime('%Y%m%d')}.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path}")
    return out_df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, default=None)
    args = ap.parse_args()
    main(args.date)
