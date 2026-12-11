# -*- coding: utf-8 -*-
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, CatBoostClassifier

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)

from src import features_v2 as f2
from src import model_features as mf

feat_cols = json.load(open(OUT / "section_feat_cols.json"))

def build_panel(target_date):
    ref = pd.read_parquet(ROOT / "data/processed/section_panel.parquet")
    sections = ref[["corridor_id","section_id","GantryFrom","GantryTo","km_from","dist_km"]].drop_duplicates()
    rows = []
    for _, s in sections.iterrows():
        for slot in range(96):
            rows.append({
                "date": pd.Timestamp(target_date),
                "corridor_id": s["corridor_id"],
                "section_id": s["section_id"],
                "GantryFrom": s["GantryFrom"],
                "GantryTo": s["GantryTo"],
                "km_from": s["km_from"],
                "dist_km": s["dist_km"],
                "time_slot_15m": slot,
                "speed_kmh": 60.0,
                "volume_15m": 1000.0,
                "travel_time_min": 5.0,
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
    print(f"Section predict for {target_date.date()}")

    panel = build_panel(target_date)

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
        if col in full.columns: continue
        full[col] = static[col].to_numpy()
    cal_new = cal.drop(columns=[c for c in cal.columns if c in full.columns and c != "date"], errors="ignore")
    tr_new = tr.drop(columns=[c for c in tr.columns if c in full.columns and c != "date"], errors="ignore")
    for df in (wx, cal_new, tr_new):
        if df.empty: continue
        keys = ["date", "corridor_id"] if "corridor_id" in df.columns else ["date"]
        full = full.merge(df, on=keys, how="left", validate="many_to_one")

    # hist features from training
    train = pd.read_parquet(ROOT / "data/processed/section_features_2024.parquet")
    train["date"] = pd.to_datetime(train["date"])
    train_hist = train[train["date"].dt.year.isin([2023,2024])]
    hist = train_hist.groupby(["corridor_id","section_id","time_slot_15m"]).agg(
        hist_sec_speed_mean=("speed_kmh","mean"),
        hist_sec_speed_p10=("speed_kmh", lambda s: s.quantile(0.10)),
        hist_sec_speed_p90=("speed_kmh", lambda s: s.quantile(0.90)),
        hist_sec_volume_mean=("volume_15m","mean"),
        hist_sec_travel_mean=("travel_time_min","mean"),
    ).reset_index()
    full = full.merge(hist, on=["corridor_id","section_id","time_slot_15m"], how="left", validate="many_to_one")
    for c in ["hist_sec_speed_mean","hist_sec_speed_p10","hist_sec_speed_p90","hist_sec_volume_mean","hist_sec_travel_mean"]:
        full[c] = full[c].fillna(full[c].mean())

    full["section_km"] = full["km_from"]
    full["section_dist"] = full["dist_km"]

    # Use only available feature cols
    fc = [c for c in feat_cols if c in full.columns]
    # Fill missing numeric cols with 0
    for c in feat_cols:
        if c not in full.columns:
            full[c] = 0.0

    clf = CatBoostClassifier()
    clf.load_model(str(OUT / "section_clf.cbm"))
    reg = CatBoostRegressor()
    reg.load_model(str(OUT / "section_reg.cbm"))

    X = full[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype("float32")
    proba = clf.predict_proba(X)
    pred = proba.argmax(axis=1)
    pred_speed = reg.predict(X)
    # 旅行時間 (min) = 距離 / 車速 * 60
    pred_time = full["dist_km"].to_numpy() / np.clip(pred_speed, 1.0, None) * 60.0

    out = pd.DataFrame({
        "date": full["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": full["corridor_id"],
        "section_id": full["section_id"],
        "GantryFrom": full["GantryFrom"],
        "GantryTo": full["GantryTo"],
        "km_from": full["km_from"],
        "dist_km": full["dist_km"],
        "time_slot_15m": full["time_slot_15m"],
        "y_pred_class": pred,
        "p50": pred_time,
        "pred_speed": pred_speed,
    })
    for c in range(4):
        out[f"prob_class_{c}"] = proba[:, c]
    out_path = OUT / f"section_predictions_future_{target_date.strftime('%Y%m%d')}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path}: {len(out)} rows")
    print(out["y_pred_class"].value_counts().to_dict())

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, default=None)
    args = ap.parse_args()
    main(args.date)
