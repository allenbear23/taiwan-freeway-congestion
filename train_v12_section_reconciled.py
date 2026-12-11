# -*- coding: utf-8 -*-
"""V12 全線 314 路段升級管線：V9 農曆/日照/長連假特徵 + V11 前 30 日自由流漂移校正 + 走廊階層對帳（Hierarchical Reconciliation）。

涵蓋全台灣國道 1、3、5 號雙向共 314 個門架路段：
  1. 從 2022–2025 四年 section_features 計算嚴格防洩漏之各路段歷史剖面（(section_id, is_holiday, hour)
     與 (section_id, weekday, hour)）。
  2. 分走廊（6 條走廊）訓練 LightGBM 路段車速與 log1p 旅行時間模型（原生 categorical section_id + V9 農曆/日照/雙向預期/長連假特徵）。
  3. 套用 V11 零洩漏「目標日前 30 天（d-30..d-1）02:00–05:00」逐路段自由流漂移校正。
  4. 套用 V12 階層對帳：將每個 (date, corridor_id, time_slot_15m) 下全線路段加總旅行時間，
     等比例對齊至 V11 走廊模型（predictions_2026_v9_v7_aligned.csv）的高精度總時間，
     使「全線」與「任意自選起終點交流道區間」同步受惠！

輸出：
  - outputs/optimized/section_predictions_2026_v12.csv（供 app.py 直接載入）
  - outputs/final_report/v12_section_reconciled_metrics_2026.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from research_v9_5year_expansion import build_rich_calendar_table  # noqa: E402

OUT_OPT = ROOT / "outputs" / "optimized"
OUT_REP = ROOT / "outputs" / "final_report"
V11_COR_PATH = OUT_REP / "v9_5year" / "predictions_2026_v9_v7_aligned.csv"

COLS_KEEP = [
    "date", "corridor_id", "section_id", "GantryFrom", "GantryTo",
    "km_from", "dist_km", "time_slot_15m", "speed_kmh", "travel_time_min", "congestion_level",
]


def load_2022_2025_section_train(cal_tbl: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """載入 2022–2025 四年全部資料：
    - 用 100% 全量四年資料計算精確的路段歷史剖面（hol×hour, wkd×hour）與訓練自由流基準
    - 訓練集保留 100% 連假視窗日 + 每月均勻抽樣平日/週末（確保記憶體與訓練速度兼顧且無偏向）
    """
    prof_hol_acc = []
    prof_wkd_acc = []
    ff_acc = []
    train_parts = []
    rng = np.random.default_rng(42)

    hol_dates = set(cal_tbl.loc[(cal_tbl["is_holiday_period"] == 1) | (cal_tbl["is_window_start"] == 1) | (cal_tbl["is_window_end"] == 1), "date"])

    for yr in (2022, 2023, 2024, 2025):
        fp = ROOT / "data/processed" / f"section_features_{yr}.parquet"
        df = pd.read_parquet(fp, columns=COLS_KEEP)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["hour_int"] = (df["time_slot_15m"] // 4).astype(int)
        df["is_hol"] = df["date"].isin(hol_dates).astype(int)
        df["wd"] = df["date"].dt.weekday.astype(int)

        # Accumulate full-year section stats (sum & count for exact multi-year pooling)
        prof_hol_acc.append(df.groupby(["section_id", "is_hol", "hour_int"], as_index=False).agg(
            cnt=("travel_time_min", "count"), tt_s=("travel_time_min", "sum"), spd_s=("speed_kmh", "sum")
        ))
        prof_wkd_acc.append(df.groupby(["section_id", "wd", "hour_int"], as_index=False).agg(
            cnt=("travel_time_min", "count"), tt_s=("travel_time_min", "sum"), spd_s=("speed_kmh", "sum")
        ))
        ff_sub = df[df["time_slot_15m"].between(8, 20)]
        ff_acc.append(ff_sub.groupby("section_id", as_index=False)["travel_time_min"].median())

        # Select training days: ALL holiday window days + ~65 sampled non-holiday days per year
        u_dates = sorted(df["date"].unique())
        keep_hol = [d for d in u_dates if d in hol_dates]
        non_hol = [d for d in u_dates if d not in hol_dates]
        pick_non = list(rng.choice(non_hol, size=min(65, len(non_hol)), replace=False))
        keep_days = set(keep_hol + pick_non)
        part = df[df["date"].isin(keep_days)].drop(columns=["is_hol", "wd"]).copy()
        train_parts.append(part)
        print(f"  Loaded {yr}: full={len(df):,} rows -> train_days={len(keep_days)} ({len(keep_hol)} hol + {len(pick_non)} non-hol)", flush=True)

    p_hol = pd.concat(prof_hol_acc, ignore_index=True).groupby(["section_id", "is_hol", "hour_int"], as_index=False).sum()
    p_hol["sec_hol_tt"] = p_hol["tt_s"] / np.maximum(p_hol["cnt"], 1)
    p_hol["sec_hol_spd"] = p_hol["spd_s"] / np.maximum(p_hol["cnt"], 1)

    p_wkd = pd.concat(prof_wkd_acc, ignore_index=True).groupby(["section_id", "wd", "hour_int"], as_index=False).sum()
    p_wkd["sec_wkd_tt"] = p_wkd["tt_s"] / np.maximum(p_wkd["cnt"], 1)
    p_wkd["sec_wkd_spd"] = p_wkd["spd_s"] / np.maximum(p_wkd["cnt"], 1)

    ff_tr = pd.concat(ff_acc, ignore_index=True).groupby("section_id", as_index=False)["travel_time_min"].median().rename(columns={"travel_time_min": "ff_tr_sec"})
    tr_df = pd.concat(train_parts, ignore_index=True)
    return tr_df, p_hol[["section_id", "is_hol", "hour_int", "sec_hol_tt", "sec_hol_spd"]], p_wkd[["section_id", "wd", "hour_int", "sec_wkd_tt", "sec_wkd_spd"]], ff_tr


def compute_past30_section_freeflow_2026() -> pd.DataFrame:
    """從 section_features_2026.parquet 全年計算嚴格過去 30 天（shift(1), <= D-1）逐路段凌晨自由流中位數。"""
    s26 = pd.read_parquet(ROOT / "data/processed/section_features_2026.parquet",
                          columns=["date", "section_id", "time_slot_15m", "travel_time_min"])
    s26["date"] = pd.to_datetime(s26["date"]).dt.normalize()
    ff = s26[s26["time_slot_15m"].between(8, 20)].groupby(["date", "section_id"], as_index=False)["travel_time_min"].median()
    ff = ff.sort_values(["section_id", "date"])
    ff["ff_past30_sec"] = ff.groupby("section_id")["travel_time_min"].transform(
        lambda s: s.shift(1).rolling(30, min_periods=5).median()
    )
    return ff[["date", "section_id", "ff_past30_sec"]]


def add_slot_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df
    sl = d["time_slot_15m"].astype(float)
    hr = sl // 4.0
    smin = sl * 15.0
    d["slot_sin"] = np.sin(2 * np.pi * sl / 96.0)
    d["slot_cos"] = np.cos(2 * np.pi * sl / 96.0)
    d["hour_sin"] = np.sin(2 * np.pi * hr / 24.0)
    d["hour_cos"] = np.cos(2 * np.pi * hr / 24.0)
    d["is_daylight"] = ((smin >= d["sunrise_min"]) & (smin <= d["sunset_min"])).astype(float)
    d["min_to_sunset"] = (d["sunset_min"] - smin).clip(-360.0, 600.0)
    return d


def main():
    t0 = time.perf_counter()
    print("=== Step 1: Preparing Calendar & 2022-2025 Section Profiles ===", flush=True)
    te26_dates = sorted(pd.to_datetime(pd.read_csv(V11_COR_PATH, usecols=["date"])["date"]).dt.normalize().unique())
    all_dates = pd.Series(pd.date_range("2022-01-01", "2026-12-31"))
    cal_tbl = build_rich_calendar_table(all_dates)

    tr_df, p_hol, p_wkd, ff_tr = load_2022_2025_section_train(cal_tbl)

    # Load 2026 test sections (exact 47 benchmark dates)
    te_raw = pd.read_parquet(ROOT / "data/processed/section_features_2026.parquet", columns=COLS_KEEP)
    te_raw["date"] = pd.to_datetime(te_raw["date"]).dt.normalize()
    te_df = te_raw[te_raw["date"].isin(te26_dates)].copy().reset_index(drop=True)
    te_df["hour_int"] = (te_df["time_slot_15m"] // 4).astype(int)
    print(f"  2026 test sections: {len(te_df):,} rows ({te_df['date'].nunique()} days, {te_df['section_id'].nunique()} sections)", flush=True)

    # Merge calendar + section historical profiles
    def enrich(d: pd.DataFrame) -> pd.DataFrame:
        x = d.merge(cal_tbl, on="date", how="left")
        x["is_hol_k"] = x["is_holiday_period"].astype(int)
        x["wd_k"] = x["weekday"].astype(int)
        x = x.merge(p_hol, left_on=["section_id", "is_hol_k", "hour_int"],
                    right_on=["section_id", "is_hol", "hour_int"], how="left")
        x = x.merge(p_wkd, left_on=["section_id", "wd_k", "hour_int"],
                    right_on=["section_id", "wd", "hour_int"], how="left")
        x = x.drop(columns=["is_hol_k", "wd_k", "is_hol", "wd"])
        x = add_slot_features(x)
        return x

    tr_df = enrich(tr_df)
    te_df = enrich(te_df)

    # Past-30d section free-flow drift for 2026 (strictly <= D-1!)
    ff26 = compute_past30_section_freeflow_2026()
    te_df = te_df.merge(ff26, on=["date", "section_id"], how="left").merge(ff_tr, on="section_id", how="left")
    te_df["sec_drift_ratio"] = (te_df["ff_past30_sec"] / te_df["ff_tr_sec"].clip(lower=0.05)).clip(0.85, 1.15).fillna(1.0)

    drop_cols = {
        "date", "corridor_id", "section_id", "GantryFrom", "GantryTo",
        "speed_kmh", "travel_time_min", "congestion_level",
        "hour_int", "sunrise_min", "sunset_min", "ff_past30_sec", "ff_tr_sec", "sec_drift_ratio",
    }
    base_feat_cols = [c for c in tr_df.columns if c not in drop_cols]

    print(f"\n=== Step 2: Training Per-Corridor V12 Section Models ({len(base_feat_cols)+1} features) ===", flush=True)
    te_df["pred_tt_v12_raw"] = 0.0
    te_df["pred_spd_v12_raw"] = 0.0

    for cor in sorted(te_df["corridor_id"].unique()):
        tc = time.perf_counter()
        mtr = tr_df["corridor_id"].to_numpy() == cor
        mte = te_df["corridor_id"].to_numpy() == cor
        tr_c = tr_df.loc[mtr].copy()
        te_c = te_df.loc[mte].copy()

        # Encode section_id as integer category
        sec_cats = sorted(tr_c["section_id"].unique())
        sec_map = {s: i for i, s in enumerate(sec_cats)}
        tr_c["sec_cat"] = tr_c["section_id"].map(sec_map).fillna(-1).astype(int)
        te_c["sec_cat"] = te_c["section_id"].map(sec_map).fillna(-1).astype(int)

        fcols = ["sec_cat"] + base_feat_cols
        Xtr = tr_c[fcols].astype("float32")
        Xte = te_c[fcols].astype("float32")
        y_log = np.log1p(np.maximum(tr_c["travel_time_min"].to_numpy(dtype=float), 0.0))
        sw = np.where(tr_c["ev_春節"] == 1, 3.0, np.where(tr_c["is_holiday_period"] == 1, 2.0, 1.0))

        reg_l1 = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=400, learning_rate=0.05,
            num_leaves=63, min_child_samples=40, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=3.0, random_state=42, n_jobs=-1, verbose=-1,
        ).fit(Xtr, y_log, sample_weight=sw, categorical_feature=["sec_cat"])
        reg_l2 = lgb.LGBMRegressor(
            objective="regression", n_estimators=400, learning_rate=0.05,
            num_leaves=63, min_child_samples=40, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=3.0, random_state=43, n_jobs=-1, verbose=-1,
        ).fit(Xtr, y_log, sample_weight=sw, categorical_feature=["sec_cat"])

        p_tt = 0.6 * np.expm1(reg_l1.predict(Xte)) + 0.4 * np.expm1(reg_l2.predict(Xte))
        p_tt = np.maximum(p_tt, 0.05)
        te_df.loc[mte, "pred_tt_v12_raw"] = p_tt
        te_df.loc[mte, "pred_spd_v12_raw"] = np.clip(te_c["dist_km"].to_numpy() * 60.0 / p_tt, 5.0, 115.0)
        print(f"  {cor}: train={len(tr_c):,} test={len(te_c):,} sec_tt_MAE={np.mean(np.abs(te_c['travel_time_min']-p_tt)):.3f}m ({time.perf_counter()-tc:.1f}s)", flush=True)

    # --- Step 3: V11 Section Free-Flow Drift Alignment + V12 Corridor Hierarchical Reconciliation ---
    print("\n=== Step 3: Applying 30-Day Section Free-Flow Alignment + V11 Corridor Reconciliation ===", flush=True)
    te_df["pred_tt_v12_ff"] = np.maximum(te_df["pred_tt_v12_raw"] * te_df["sec_drift_ratio"], 0.05)

    # Corridor-level sum of section predictions vs V11 Corridor P50 target
    v11_cor = pd.read_csv(V11_COR_PATH)
    v11_cor["date"] = pd.to_datetime(v11_cor["date"]).dt.normalize()
    sec_sum = te_df.groupby(["date", "corridor_id", "time_slot_15m"], as_index=False)["pred_tt_v12_ff"].sum().rename(
        columns={"pred_tt_v12_ff": "sec_sum_tt"}
    )
    rec = sec_sum.merge(v11_cor[["date", "corridor_id", "time_slot_15m", "p50_cor"]],
                        on=["date", "corridor_id", "time_slot_15m"], how="left")
    rec["recon_k"] = (rec["p50_cor"] / rec["sec_sum_tt"].clip(lower=1.0)).clip(0.75, 1.35).fillna(1.0)
    te_df = te_df.merge(rec[["date", "corridor_id", "time_slot_15m", "recon_k"]],
                        on=["date", "corridor_id", "time_slot_15m"], how="left")

    te_df["pred_tt_v12_rec"] = np.maximum(te_df["pred_tt_v12_ff"] * te_df["recon_k"], 0.05)
    te_df["pred_spd_v12_rec"] = np.clip(te_df["dist_km"] * 60.0 / te_df["pred_tt_v12_rec"], 5.0, 115.0)
    v_rec = te_df["pred_spd_v12_rec"].to_numpy()
    te_df["y_pred_class_v12"] = np.where(v_rec >= 80, 0, np.where(v_rec >= 60, 1, np.where(v_rec >= 40, 2, 3))).astype(int)

    # --- Step 4: Compare Old section_predictions_2026.csv vs V12 vs V12 Reconciled ---
    print("\n=== Step 4: 2026 Holdout Validation (Old Section Model vs V12 vs V12 Reconciled) ===", flush=True)
    old_sec = pd.read_csv(OUT_OPT / "section_predictions_2026.csv")
    old_sec["date"] = pd.to_datetime(old_sec["date"]).dt.normalize()
    # Remember old section_predictions_2026.csv stored speed (km/h) in p50!
    old_sec["old_spd"] = pd.to_numeric(old_sec["p50"], errors="coerce").clip(5.0, 120.0)
    old_sec["old_tt"] = old_sec["dist_km"] * 60.0 / old_sec["old_spd"]

    cmp = te_df.merge(
        old_sec[["date", "corridor_id", "section_id", "time_slot_15m", "old_tt", "old_spd"]],
        on=["date", "corridor_id", "section_id", "time_slot_15m"], how="inner"
    )
    rows = []

    def eval_level(scope_name, df_s):
        for mname, tcol, scol in (
            ("Old_Section_Model", "old_tt", "old_spd"),
            ("V12_Section_Raw", "pred_tt_v12_raw", "pred_spd_v12_raw"),
            ("V12_Section+FF30d", "pred_tt_v12_ff", "pred_spd_v12_raw"),
            ("V12_Section+FF30d+Reconciled", "pred_tt_v12_rec", "pred_spd_v12_rec"),
        ):
            tt_mae = float(np.mean(np.abs(df_s["travel_time_min"] - df_s[tcol])))
            tt_mape = float(np.mean(np.abs(df_s["travel_time_min"] - df_s[tcol]) / np.maximum(df_s["travel_time_min"], 0.1)) * 100)
            spd_pred = np.clip(df_s["dist_km"] * 60.0 / df_s[tcol], 5.0, 115.0)
            spd_mae = float(np.mean(np.abs(df_s["speed_kmh"] - spd_pred)))
            rows.append({"scope": scope_name, "model": mname, "tt_mae_min": tt_mae, "tt_mape_pct": tt_mape, "spd_mae_kmh": spd_mae})

    eval_level("ALL_314_SECTIONS_OVERALL", cmp)
    eval_level("ALL_314_SECTIONS_HOLIDAY", cmp[cmp["is_holiday_period"] == 1])

    # Arbitrary Multi-Interchange Trip Evaluation (real user queries!)
    trips = [
        ("國1南 台北→新竹 (25K-95K)", "N1_SB", 25, 95),
        ("國1南 台中→高雄 (178K-370K)", "N1_SB", 178, 370),
        ("國3南 基隆→屏東全線 (0K-427K)", "N3_SB", 0, 427),
        ("國3北 新竹→台北 (100K-20K)", "N3_NB", 20, 100),
        ("國5北 頭城→南港全線 (0K-31K)", "N5_NB", 0, 31),
        ("國5南 南港→頭城全線 (0K-31K)", "N5_SB", 0, 31),
    ]
    for tname, cor, klo, khi in trips:
        sub = cmp[(cmp["corridor_id"] == cor) & (cmp["km_from"] >= klo - 1) & (cmp["km_from"] <= khi)]
        g = sub.groupby(["date", "time_slot_15m"], as_index=False).agg(
            actual=("travel_time_min", "sum"),
            old=("old_tt", "sum"),
            v12_ff=("pred_tt_v12_ff", "sum"),
            v12_rec=("pred_tt_v12_rec", "sum"),
        )
        for mname, col in (("Old_Section_Model", "old"), ("V12_Section+FF30d", "v12_ff"), ("V12_Section+FF30d+Reconciled", "v12_rec")):
            mae = float(np.mean(np.abs(g["actual"] - g[col])))
            mape = float(np.mean(np.abs(g["actual"] - g[col]) / np.maximum(g["actual"], 1.0)) * 100)
            rows.append({"scope": f"TRIP: {tname}", "model": mname, "tt_mae_min": mae, "tt_mape_pct": mape, "spd_mae_kmh": np.nan})

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_REP / "v12_section_reconciled_metrics_2026.csv", index=False, encoding="utf-8-sig")
    print(df_res.to_string(index=False))

    # Save V12 Reconciled Section Predictions for app.py!
    out_csv = te_df[[
        "date", "corridor_id", "section_id", "GantryFrom", "GantryTo",
        "km_from", "dist_km", "time_slot_15m",
        "y_pred_class_v12", "pred_tt_v12_rec", "pred_spd_v12_rec",
    ]].rename(columns={
        "y_pred_class_v12": "y_pred_class",
        "pred_tt_v12_rec": "p50",
        "pred_spd_v12_rec": "pred_speed",
    })
    out_csv["date"] = out_csv["date"].dt.strftime("%Y-%m-%d")
    out_csv["p50"] = out_csv["p50"].round(3)
    out_csv["pred_speed"] = out_csv["pred_speed"].round(1)
    out_csv.to_csv(OUT_OPT / "section_predictions_2026_v12.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved {OUT_OPT / 'section_predictions_2026_v12.csv'} ({len(out_csv):,} rows) in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
