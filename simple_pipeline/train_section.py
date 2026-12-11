# -*- coding: utf-8 -*-
"""極簡單任務（僅旅行時間、無分類器）全線 314 路段 LightGBM 管線（simple_v1）。

設計原則：
  1. 25 個零共線特徵：共用 simple_pipeline/features.py 的 22 個去重核心特徵（CLEAN_FEATURES）
     + 路段空間特徵（sec_cat, km_from, dist_km）。
  2. 100% 2022–2025 四年全量計算嚴格 Leave-One-Date-Out（LODO）+ Empirical Bayes 平滑歷史旅行時間剖面
     （hist_hol_tt, hist_wkd_tt, hist_ev_day_tt）；訓練集保留全部連假視窗日 + 每年 55 個抽樣非連假日。
  3. 每條走廊（6 條走廊）訓練單一 LightGBM（regression_l1, log1p(travel_time_min)），零分類器、零階層對帳。
  4. 套用嚴格零洩漏（<= D-1, shift(1)）過去 30 天逐路段凌晨 02:00–05:00 自由流漂移校正；
     由預測旅行時間直接推算 pred_speed = clip(dist_km * 60 / p50, 5, 115) 與 UI 燈號 y_pred_class。

輸出（僅寫入 outputs/simple_v1/section/）：
  - section_predictions_2026_simple.csv
  - metrics_section_simple_2026.csv
  - feature_weights_section_simple.csv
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simple_pipeline.features import (  # noqa: E402
    CLEAN_FEATURES,
    FEATURE_GROUPS,
    FEATURE_ZH,
    add_slot_trig,
    build_clean_calendar_table,
)

OUT_DIR = ROOT / "outputs" / "simple_v1" / "section"
OLD_SEC_PATH = ROOT / "outputs" / "optimized" / "section_predictions_2026.csv"
V12_MET_PATH = ROOT / "outputs" / "final_report" / "v12_section_reconciled_metrics_2026.csv"
TEST26_BENCH_PATH = ROOT / "data" / "processed" / "v2_test_2026.parquet"

COLS_KEEP = [
    "date", "corridor_id", "section_id", "GantryFrom", "GantryTo",
    "km_from", "dist_km", "time_slot_15m", "speed_kmh", "travel_time_min",
]

SECTION_EXTRA_ZH = {
    "sec_cat": "路段編碼（類別特徵）",
    "km_from": "路段起點里程（km）",
    "dist_km": "路段長度（km）",
}

NON_HOL_DAYS_PER_YEAR = 75
COR_PURE_PATH = ROOT / "outputs" / "simple_v1" / "corridor" / "predictions_2026_corridor_simple.csv"


def load_2022_2025_train_and_profiles(
    cal_tbl: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float], float, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """載入 2022–2025 四年資料：
    - 使用 100% 四年全量累計各路段歷史旅行時間充分統計量（count, sum）與 02:00–05:00 自由流中位數。
    - 訓練集保留全部連假視窗日（event_code > 0）+ 每年均勻抽樣 55 個非連假日。
    """
    cal_key = cal_tbl[["date", "is_holiday_period", "weekday", "event_code", "event_day_index"]].copy()
    cal_key["_hol"] = cal_key["is_holiday_period"].astype(np.int8)
    cal_key["_wkd"] = cal_key["weekday"].astype(np.int8)
    cal_key["_ev"] = cal_key["event_code"].astype(np.int8)
    cal_key["_evd"] = cal_key["event_day_index"].astype(np.int8)
    cal_map = cal_key[["date", "_hol", "_wkd", "_ev", "_evd"]]

    hol_window_dates = set(cal_tbl.loc[cal_tbl["event_code"] > 0, "date"])

    ent_acc = []
    hol_acc = []
    wkd_acc = []
    evd_acc = []
    ff_acc = []
    train_parts = []
    rng = np.random.default_rng(42)

    for yr in (2022, 2023, 2024, 2025):
        fp = ROOT / "data" / "processed" / f"section_features_{yr}.parquet"
        df = pd.read_parquet(fp, columns=COLS_KEEP)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.merge(cal_map, on="date", how="left")
        df["_hr"] = (df["time_slot_15m"] // 4).astype(np.int8)

        # 100% full-year sufficient statistics for exact 4-year pooling
        ent_acc.append(
            df.groupby("section_id", as_index=False, sort=False)["travel_time_min"].agg(cnt="count", s="sum")
        )
        hol_acc.append(
            df.groupby(["section_id", "_hol", "time_slot_15m"], as_index=False, sort=False)["travel_time_min"].agg(
                cnt="count", s="sum"
            )
        )
        wkd_acc.append(
            df.groupby(["section_id", "_wkd", "time_slot_15m"], as_index=False, sort=False)["travel_time_min"].agg(
                cnt="count", s="sum"
            )
        )
        evd_acc.append(
            df.groupby(["section_id", "_ev", "_evd", "_hr"], as_index=False, sort=False)["travel_time_min"].agg(
                cnt="count", s="sum"
            )
        )

        ff_sub = df[df["time_slot_15m"].between(8, 20)]
        ff_yr = ff_sub.groupby("section_id", as_index=False, sort=False)["travel_time_min"].median()
        ff_acc.append(ff_yr)
        ff_yr_map = dict(zip(ff_yr["section_id"], ff_yr["travel_time_min"]))

        # Training subset: ALL holiday window days + sampled non-holiday days/year
        u_dates = sorted(df["date"].unique())
        keep_hol = [d for d in u_dates if d in hol_window_dates]
        non_hol = [d for d in u_dates if d not in hol_window_dates]
        pick_non = list(rng.choice(non_hol, size=min(NON_HOL_DAYS_PER_YEAR, len(non_hol)), replace=False))
        keep_days = set(keep_hol + pick_non)
        part = df[df["date"].isin(keep_days)].drop(columns=["_hol", "_wkd", "_ev", "_evd", "_hr"]).copy()
        ff_fallback = (part["dist_km"] * 60.0 / 95.0).clip(lower=0.05)
        part["ff_yr_sec"] = part["section_id"].map(ff_yr_map).fillna(ff_fallback).clip(lower=0.05).astype(np.float32)
        train_parts.append(part)
        print(
            f"  Loaded {yr}: full={len(df):,} -> train_days={len(keep_days)} "
            f"({len(keep_hol)} hol-win + {len(pick_non)} non-hol)",
            flush=True,
        )

    ent_all = pd.concat(ent_acc, ignore_index=True).groupby("section_id", as_index=False, sort=False).sum()
    global_prior = float(ent_all["s"].sum() / max(ent_all["cnt"].sum(), 1))
    ent_prior = dict(zip(ent_all["section_id"], ent_all["s"] / np.maximum(ent_all["cnt"], 1)))

    agg_hol = (
        pd.concat(hol_acc, ignore_index=True)
        .groupby(["section_id", "_hol", "time_slot_15m"], as_index=False, sort=False)
        .sum()
    )
    agg_wkd = (
        pd.concat(wkd_acc, ignore_index=True)
        .groupby(["section_id", "_wkd", "time_slot_15m"], as_index=False, sort=False)
        .sum()
    )
    agg_evd = (
        pd.concat(evd_acc, ignore_index=True)
        .groupby(["section_id", "_ev", "_evd", "_hr"], as_index=False, sort=False)
        .sum()
    )

    ff_tr = (
        pd.concat(ff_acc, ignore_index=True)
        .groupby("section_id", as_index=False, sort=False)["travel_time_min"]
        .median()
        .rename(columns={"travel_time_min": "ff_tr_sec"})
    )

    tr_df = pd.concat(train_parts, ignore_index=True)
    return tr_df, ent_prior, global_prior, agg_hol, agg_wkd, agg_evd, ff_tr


def attach_lodo_section_profiles(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    ent_prior: dict[str, float],
    global_prior: float,
    agg_hol: pd.DataFrame,
    agg_wkd: pd.DataFrame,
    agg_evd: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """套用 4 年全量統計的嚴格 Leave-One-Date-Out（LODO）+ Empirical Bayes 平滑至 train/test。"""
    for d in (tr_df, te_df):
        d["_hr"] = (d["time_slot_15m"] // 4).astype(np.int8)
        d["_hol"] = d["is_holiday_period"].astype(np.int8)
        d["_wkd"] = d["weekday"].astype(np.int8)
        d["_ev"] = d["event_code"].astype(np.int8)
        d["_evd"] = d["event_day_index"].astype(np.int8)

    p_tr = tr_df["section_id"].map(ent_prior).fillna(global_prior).to_numpy(dtype=np.float64)
    p_te = te_df["section_id"].map(ent_prior).fillna(global_prior).to_numpy(dtype=np.float64)

    # 1. hist_hol_tt & 2. hist_wkd_tt (per-day contribution at exact 15m slot)
    day_slot = (
        tr_df.groupby(["date", "section_id", "time_slot_15m"], as_index=False, sort=False)["travel_time_min"]
        .agg(d_cnt="count", d_sum="sum")
    )
    tr_ds = tr_df[["date", "section_id", "time_slot_15m"]].merge(
        day_slot, on=["date", "section_id", "time_slot_15m"], how="left"
    )
    d_cnt_slot = tr_ds["d_cnt"].fillna(0).to_numpy(dtype=np.float64)
    d_sum_slot = tr_ds["d_sum"].fillna(0).to_numpy(dtype=np.float64)

    for col_out, gkeys, agg_df, m_sm in (
        ("hist_hol_tt", ["section_id", "_hol", "time_slot_15m"], agg_hol, 8.0),
        ("hist_wkd_tt", ["section_id", "_wkd", "time_slot_15m"], agg_wkd, 8.0),
    ):
        tr_m = tr_df[gkeys].merge(agg_df, on=gkeys, how="left")
        te_m = te_df[gkeys].merge(agg_df, on=gkeys, how="left")

        c_tr = np.maximum(tr_m["cnt"].fillna(0).to_numpy(dtype=np.float64) - d_cnt_slot, 0.0)
        s_tr = np.maximum(tr_m["s"].fillna(0).to_numpy(dtype=np.float64) - d_sum_slot, 0.0)
        tr_df[col_out] = ((s_tr + m_sm * p_tr) / (c_tr + m_sm)).astype(np.float32)

        c_te = te_m["cnt"].fillna(0).to_numpy(dtype=np.float64)
        s_te = te_m["s"].fillna(0).to_numpy(dtype=np.float64)
        te_df[col_out] = ((s_te + m_sm * p_te) / (c_te + m_sm)).astype(np.float32)

    # 3. hist_ev_day_tt (per-day contribution at hour granularity)
    gkeys_ev = ["section_id", "_ev", "_evd", "_hr"]
    day_hr = (
        tr_df.groupby(["date", "section_id", "_hr"], as_index=False, sort=False)["travel_time_min"]
        .agg(d_cnt="count", d_sum="sum")
    )
    tr_dh = tr_df[["date", "section_id", "_hr"]].merge(day_hr, on=["date", "section_id", "_hr"], how="left")
    tr_ev = tr_df[gkeys_ev].merge(agg_evd, on=gkeys_ev, how="left")
    te_ev = te_df[gkeys_ev].merge(agg_evd, on=gkeys_ev, how="left")

    m_ev = 6.0
    c_tr = np.maximum(
        tr_ev["cnt"].fillna(0).to_numpy(dtype=np.float64) - tr_dh["d_cnt"].fillna(0).to_numpy(dtype=np.float64), 0.0
    )
    s_tr = np.maximum(
        tr_ev["s"].fillna(0).to_numpy(dtype=np.float64) - tr_dh["d_sum"].fillna(0).to_numpy(dtype=np.float64), 0.0
    )
    tr_df["hist_ev_day_tt"] = ((s_tr + m_ev * p_tr) / (c_tr + m_ev)).astype(np.float32)

    c_te = te_ev["cnt"].fillna(0).to_numpy(dtype=np.float64)
    s_te = te_ev["s"].fillna(0).to_numpy(dtype=np.float64)
    te_df["hist_ev_day_tt"] = ((s_te + m_ev * p_te) / (c_te + m_ev)).astype(np.float32)

    drop_tmp = ["_hr", "_hol", "_wkd", "_ev", "_evd"]
    tr_df.drop(columns=drop_tmp, inplace=True)
    te_df.drop(columns=drop_tmp, inplace=True)
    return tr_df, te_df


def compute_past30_section_freeflow_2026() -> pd.DataFrame:
    """從 section_features_2026.parquet 全年計算嚴格過去 30 天（shift(1), <= D-1）逐路段 02:00–05:00 自由流中位數。"""
    s26 = pd.read_parquet(
        ROOT / "data" / "processed" / "section_features_2026.parquet",
        columns=["date", "section_id", "time_slot_15m", "travel_time_min"],
    )
    s26["date"] = pd.to_datetime(s26["date"]).dt.normalize()
    ff = (
        s26[s26["time_slot_15m"].between(8, 20)]
        .groupby(["date", "section_id"], as_index=False, sort=False)["travel_time_min"]
        .median()
    )
    ff = ff.sort_values(["section_id", "date"])
    ff["ff_past30_sec"] = ff.groupby("section_id")["travel_time_min"].transform(
        lambda s: s.shift(1).rolling(30, min_periods=5).median()
    )
    return ff[["date", "section_id", "ff_past30_sec"]]


def feature_group_of(feat: str) -> str:
    if feat in ("sec_cat", "km_from", "dist_km"):
        return "路段空間屬性"
    for grp, cols in FEATURE_GROUPS.items():
        if feat in cols:
            return grp
    return "其他"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Building Clean Calendar & Loading 2022-2025 Section Profiles ===", flush=True)
    cal_tbl = build_clean_calendar_table("2022-01-01", "2026-12-31")
    bench_dates = sorted(
        pd.to_datetime(pd.read_parquet(TEST26_BENCH_PATH, columns=["date"])["date"]).dt.normalize().unique()
    )
    print(f"  2026 Holdout benchmark dates: {len(bench_dates)} ({bench_dates[0].date()} .. {bench_dates[-1].date()})", flush=True)

    tr_df, ent_prior, global_prior, agg_hol, agg_wkd, agg_evd, ff_tr = load_2022_2025_train_and_profiles(cal_tbl)

    # Load 2026 holdout sections (exact 47 benchmark dates)
    te_raw = pd.read_parquet(ROOT / "data" / "processed" / "section_features_2026.parquet", columns=COLS_KEEP)
    te_raw["date"] = pd.to_datetime(te_raw["date"]).dt.normalize()
    te_df = te_raw[te_raw["date"].isin(bench_dates)].copy().reset_index(drop=True)
    del te_raw
    print(
        f"  2026 Holdout sections: {len(te_df):,} rows "
        f"({te_df['date'].nunique()} days, {te_df['section_id'].nunique()} sections)",
        flush=True,
    )

    # Merge clean calendar + slot trig (0 historical travel-time features!)
    tr_df = add_slot_trig(tr_df.merge(cal_tbl, on="date", how="left"))
    te_df = add_slot_trig(te_df.merge(cal_tbl, on="date", how="left"))

    # Past-30-Day per-section free-flow baseline (strictly <= D-1, shift(1))
    ff26 = compute_past30_section_freeflow_2026()
    te_df = te_df.merge(ff26, on=["date", "section_id"], how="left").merge(ff_tr, on="section_id", how="left")
    te_ff_fallback = (te_df["dist_km"] * 60.0 / 95.0).clip(lower=0.05)
    te_df["ff_tr_sec"] = te_df["ff_tr_sec"].fillna(te_ff_fallback).clip(lower=0.05)
    te_df["ff_base_sec"] = te_df["ff_past30_sec"].fillna(te_df["ff_tr_sec"]).fillna(te_ff_fallback).clip(lower=0.05)

    feat_cols = ["sec_cat", "km_from", "dist_km"] + CLEAN_FEATURES
    print(f"\n=== Step 2: Training Pure-Cause Log-Congestion-Ratio LightGBM ({len(feat_cols)} features, 0 hist) ===", flush=True)
    te_df["pred_tt_raw"] = 0.0
    te_df["pred_tt_ff"] = 0.0
    gain_by_corridor: dict[str, np.ndarray] = {}
    split_by_corridor: dict[str, np.ndarray] = {}

    for cor in sorted(te_df["corridor_id"].unique()):
        tc = time.perf_counter()
        mtr = tr_df["corridor_id"].to_numpy() == cor
        mte = te_df["corridor_id"].to_numpy() == cor
        tr_c = tr_df.loc[mtr].copy()
        te_c = te_df.loc[mte].copy()

        sec_cats = sorted(tr_c["section_id"].unique())
        sec_map = {s: i for i, s in enumerate(sec_cats)}
        tr_c["sec_cat"] = tr_c["section_id"].map(sec_map).fillna(-1).astype(np.int32)
        te_c["sec_cat"] = te_c["section_id"].map(sec_map).fillna(-1).astype(np.int32)

        Xtr = tr_c[feat_cols].astype(np.float32)
        Xte = te_c[feat_cols].astype(np.float32)
        # Predict log congestion ratio: log(travel_time_min / ff_yr_sec)
        # Every section (0.8 km .. 15 km) is on the exact same congestion scale!
        ff_tr_c = np.nan_to_num(tr_c["ff_yr_sec"].to_numpy(dtype=np.float64), nan=1.0)
        ff_tr_c = np.maximum(ff_tr_c, 0.05)
        y_ratio = np.log(np.clip(np.nan_to_num(tr_c["travel_time_min"].to_numpy(dtype=np.float64), nan=ff_tr_c) / ff_tr_c, 0.5, 10.0))
        sw = np.where(tr_c["event_code"] == 1, 3.0, np.where(tr_c["is_holiday_period"] == 1, 2.0, 1.0))

        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=95,
            min_child_samples=35,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=3.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(Xtr, y_ratio, sample_weight=sw, categorical_feature=["sec_cat", "event_code"])

        pred_mult = np.exp(np.clip(model.predict(Xte), -0.35, 2.3))
        p_tt_raw = np.maximum(te_c["ff_tr_sec"].to_numpy(dtype=np.float64) * pred_mult, 0.05)
        p_tt_ff = np.maximum(te_c["ff_base_sec"].to_numpy(dtype=np.float64) * pred_mult, 0.05)
        assert np.isfinite(p_tt_ff).all(), f"Non-finite predictions in {cor}"
        te_df.loc[mte, "pred_tt_raw"] = p_tt_raw
        te_df.loc[mte, "pred_tt_ff"] = p_tt_ff

        gains = model.booster_.feature_importance(importance_type="gain").astype(np.float64)
        splits = model.booster_.feature_importance(importance_type="split").astype(np.float64)
        gain_by_corridor[cor] = gains
        split_by_corridor[cor] = splits

        raw_mae = float(np.mean(np.abs(te_c["travel_time_min"].to_numpy() - p_tt_raw)))
        ff_mae = float(np.mean(np.abs(te_c["travel_time_min"].to_numpy() - p_tt_ff)))
        print(
            f"  {cor}: train={len(tr_c):,} test={len(te_c):,} "
            f"raw_MAE={raw_mae:.3f}m -> LogRatio+FF30d_MAE={ff_mae:.3f}m ({time.perf_counter()-tc:.1f}s)",
            flush=True,
        )

    # Excess-delay reconciliation toward Pure Cause Corridor model (keeps free-flow fixed!)
    te_df["p50"] = te_df["pred_tt_ff"].copy()
    if COR_PURE_PATH.exists():
        cor_p = pd.read_csv(COR_PURE_PATH, usecols=["date", "corridor_id", "time_slot_15m", "p50_d1"])
        cor_p["date"] = pd.to_datetime(cor_p["date"]).dt.normalize()
        te_df = te_df.merge(cor_p, on=["date", "corridor_id", "time_slot_15m"], how="left")
        te_df["_excess"] = np.maximum(te_df["pred_tt_ff"] - te_df["ff_base_sec"], 0.0)
        grp_sum = te_df.groupby(["date", "corridor_id", "time_slot_15m"], sort=False).agg(
            _sum_ff=("ff_base_sec", "sum"),
            _sum_ex=("_excess", "sum"),
        ).reset_index()
        te_df = te_df.merge(grp_sum, on=["date", "corridor_id", "time_slot_15m"], how="left")
        target_ex = np.maximum(te_df["p50_d1"] - te_df["_sum_ff"], 0.0)
        scale = np.where(te_df["_sum_ex"] > 1.0, np.clip(target_ex / te_df["_sum_ex"], 0.65, 1.45), 1.0)
        te_df["pred_tt_rec"] = np.maximum(te_df["ff_base_sec"] + te_df["_excess"] * scale, 0.05)
        # Use Excess-Delay Reconciled as final p50 (strictly causal: uses only D-1 corridor forecast & past-30d free-flow)
        te_df["p50"] = te_df["pred_tt_rec"]
        te_df.drop(columns=["p50_d1", "_excess", "_sum_ff", "_sum_ex"], inplace=True)

    te_df["pred_speed"] = np.clip(te_df["dist_km"] * 60.0 / te_df["p50"], 5.0, 115.0)
    v = te_df["pred_speed"].to_numpy()
    te_df["y_pred_class"] = np.where(v >= 80, 0, np.where(v >= 60, 1, np.where(v >= 40, 2, 3))).astype(int)

    # --- Step 3: Save Feature Weights ---
    total_gain = np.sum(list(gain_by_corridor.values()), axis=0)
    total_split = np.sum(list(split_by_corridor.values()), axis=0)
    # Normalize per corridor first so each corridor has equal weight in mean_gain_pct
    cor_pcts = [g / max(g.sum(), 1e-12) * 100.0 for g in gain_by_corridor.values()]
    mean_gain_pct = np.mean(cor_pcts, axis=0)
    fw_rows = []
    for i, f in enumerate(feat_cols):
        row = {
            "feature": f,
            "feature_zh": FEATURE_ZH.get(f, SECTION_EXTRA_ZH.get(f, f)),
            "group": feature_group_of(f),
            "gain_pct": float(total_gain[i] / max(total_gain.sum(), 1e-12) * 100.0),
            "mean_corridor_gain_pct": float(mean_gain_pct[i]),
            "total_gain": float(total_gain[i]),
            "total_split": int(total_split[i]),
        }
        for cor in sorted(gain_by_corridor):
            g = gain_by_corridor[cor]
            row[f"{cor}_gain_pct"] = float(g[i] / max(g.sum(), 1e-12) * 100.0)
        fw_rows.append(row)
    fw_df = pd.DataFrame(fw_rows).sort_values("gain_pct", ascending=False).reset_index(drop=True)
    fw_path = OUT_DIR / "feature_weights_section_simple.csv"
    fw_df.to_csv(fw_path, index=False, encoding="utf-8-sig")

    # --- Step 4: Evaluate Strictly Out-of-Sample on 2026 Holdout vs Old_Section_Model & V12 ---
    print("\n=== Step 3: 2026 Holdout Evaluation (Simple vs Old_Section_Model vs V12) ===", flush=True)
    old_sec = pd.read_csv(OLD_SEC_PATH)
    old_sec["date"] = pd.to_datetime(old_sec["date"]).dt.normalize()
    old_sec["old_spd"] = pd.to_numeric(old_sec["p50"], errors="coerce").clip(5.0, 120.0)
    old_sec["old_tt"] = old_sec["dist_km"] * 60.0 / old_sec["old_spd"]

    cmp = te_df.merge(
        old_sec[["date", "corridor_id", "section_id", "time_slot_15m", "old_tt", "old_spd"]],
        on=["date", "corridor_id", "section_id", "time_slot_15m"],
        how="inner",
    )

    v12_met = pd.read_csv(V12_MET_PATH) if V12_MET_PATH.exists() else pd.DataFrame()

    rows = []

    def eval_level(scope_name: str, df_s: pd.DataFrame) -> None:
        for mname, tcol in (
            ("Old_Section_Model", "old_tt"),
            ("Simple_LogRatio+FF30d", "pred_tt_ff"),
            ("Simple_LogRatio+ExcessRec", "p50"),
        ):
            tt_mae = float(np.mean(np.abs(df_s["travel_time_min"] - df_s[tcol])))
            tt_mape = float(
                np.mean(np.abs(df_s["travel_time_min"] - df_s[tcol]) / np.maximum(df_s["travel_time_min"], 0.1)) * 100.0
            )
            spd_pred = np.clip(df_s["dist_km"] * 60.0 / df_s[tcol], 5.0, 115.0)
            spd_mae = float(np.mean(np.abs(df_s["speed_kmh"] - spd_pred)))
            rows.append(
                {
                    "scope": scope_name,
                    "model": mname,
                    "tt_mae_min": tt_mae,
                    "tt_mape_pct": tt_mape,
                    "spd_mae_kmh": spd_mae,
                }
            )
        if not v12_met.empty:
            sub_v12 = v12_met[
                (v12_met["scope"] == scope_name)
                & (v12_met["model"].isin(["V12_Section+FF30d", "V12_Section+FF30d+Reconciled"]))
            ]
            for _, r in sub_v12.iterrows():
                rows.append(
                    {
                        "scope": scope_name,
                        "model": r["model"],
                        "tt_mae_min": float(r["tt_mae_min"]),
                        "tt_mape_pct": float(r["tt_mape_pct"]),
                        "spd_mae_kmh": float(r["spd_mae_kmh"]) if pd.notna(r["spd_mae_kmh"]) else np.nan,
                    }
                )

    eval_level("ALL_314_SECTIONS_OVERALL", cmp)
    eval_level("ALL_314_SECTIONS_HOLIDAY", cmp[cmp["is_holiday_period"] == 1])

    trips = [
        ("國1南 台北→新竹 (25K-95K)", "N1_SB", 25, 95),
        ("國1南 台中→高雄 (178K-370K)", "N1_SB", 178, 370),
        ("國3南 基隆→屏東全線 (0K-427K)", "N3_SB", 0, 427),
        ("國3北 新竹→台北 (100K-20K)", "N3_NB", 20, 100),
        ("國5北 頭城→南港全線 (0K-31K)", "N5_NB", 0, 31),
        ("國5南 南港→頭城全線 (0K-31K)", "N5_SB", 0, 31),
    ]
    for tname, cor, klo, khi in trips:
        scope = f"TRIP: {tname}"
        sub = cmp[(cmp["corridor_id"] == cor) & (cmp["km_from"] >= klo - 1) & (cmp["km_from"] <= khi)]
        g = sub.groupby(["date", "time_slot_15m"], as_index=False, sort=False).agg(
            actual=("travel_time_min", "sum"),
            old=("old_tt", "sum"),
            simple_raw=("pred_tt_raw", "sum"),
            simple_ff=("p50", "sum"),
        )
        for mname, col in (
            ("Old_Section_Model", "old"),
            ("Simple_LGBM_Raw", "simple_raw"),
            ("Simple_LGBM+FF30d", "simple_ff"),
        ):
            mae = float(np.mean(np.abs(g["actual"] - g[col])))
            mape = float(np.mean(np.abs(g["actual"] - g[col]) / np.maximum(g["actual"], 1.0)) * 100.0)
            rows.append(
                {
                    "scope": scope,
                    "model": mname,
                    "tt_mae_min": mae,
                    "tt_mape_pct": mape,
                    "spd_mae_kmh": np.nan,
                }
            )
        if not v12_met.empty:
            sub_v12 = v12_met[
                (v12_met["scope"] == scope)
                & (v12_met["model"].isin(["V12_Section+FF30d", "V12_Section+FF30d+Reconciled"]))
            ]
            for _, r in sub_v12.iterrows():
                rows.append(
                    {
                        "scope": scope,
                        "model": r["model"],
                        "tt_mae_min": float(r["tt_mae_min"]),
                        "tt_mape_pct": float(r["tt_mape_pct"]),
                        "spd_mae_kmh": np.nan,
                    }
                )

    df_res = pd.DataFrame(rows)
    met_path = OUT_DIR / "metrics_section_simple_2026.csv"
    df_res.to_csv(met_path, index=False, encoding="utf-8-sig")
    print(df_res.to_string(index=False))

    # --- Step 5: Save Exact app.py Schema Predictions ---
    out_csv = te_df[
        [
            "date", "corridor_id", "section_id", "GantryFrom", "GantryTo",
            "km_from", "dist_km", "time_slot_15m", "y_pred_class", "p50", "pred_speed",
        ]
    ].copy()
    out_csv["date"] = out_csv["date"].dt.strftime("%Y-%m-%d")
    out_csv["p50"] = out_csv["p50"].round(3)
    out_csv["pred_speed"] = out_csv["pred_speed"].round(1)
    pred_path = OUT_DIR / "section_predictions_2026_simple.csv"
    out_csv.to_csv(pred_path, index=False, encoding="utf-8-sig")

    elapsed = time.perf_counter() - t0
    print(f"\nSaved outputs to {OUT_DIR}:", flush=True)
    print(f"  - {pred_path.name} ({len(out_csv):,} rows)", flush=True)
    print(f"  - {met_path.name} ({len(df_res)} rows)", flush=True)
    print(f"  - {fw_path.name} ({len(fw_df)} features)", flush=True)
    print(f"Total runtime: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
