# -*- coding: utf-8 -*-
"""V8 未見連假泛化實驗（Leave-One-Holiday-Type-Out, LOHO）與非連假日驗證。

核心研究問題：
  「面對 6 大表定連假以外的新增連假、未見連假或一般週末／非連假日，模型表現如何？」

實驗設計（嚴格防洩漏、覆蓋全線 6 走廊 N1/N3/N5 雙向）：
  1. TISVCLOUD 2022 春節 M05A 歷史檔可達性探測（5 秒 HTTP HEAD，不下載大檔）。
  2. Leave-One-Holiday-Type-Out (LOHO) 未見連假實驗（2026 外部測試集）：
     - 建立「完全連假名稱無關（Holiday-Agnostic）」通用物理與日曆模型：
       * 禁用：所有 `ev_春節/228/清明/端午/中秋/國慶` one-hot、`event_code`、
               農曆節日特徵 (`G1_LUNAR`)、以及任何按 `event_type` 統計之歷史剖面。
       * 僅用：通用連假結構 (`is_holiday_period`, `event_total_days`, `event_day_index`,
               `days_to_event_end`, `holiday_progress`, `is_departure_window`,
               `is_return_window`, `leave_leverage`, `departure_x_south`, `return_x_north`,
               `is_window_start`, `is_window_end`, `is_long_weekend`, `makeup_week_flag`)、
               通用日曆 (`weekday`, `is_weekend`, `is_day_off_det`, `slot_sin/cos`,
               `hour_sin/cos`, `day_of_year_sin/cos`, `month`)、
               天文日照 (`G2_SOLAR`)、雙向預期心理 (`G3_ANTICIP`)、
               通用 D-1 交管規則 (`G4_POLICY`)、以及**不含 `event_type` 且嚴格在 LOHO 訓練集
               以 Leave-One-Date-Out (LODO) 重算**之通用走廊歷史統計 (`gen_hist_*`)。
     - 對 2026 四個非春節連假 (`228`, `清明`, `端午`, `中秋`) 逐一執行：
       * 從 2023–2025 訓練資料中**完全移除該連假的所有列（0 筆過去樣本）**；
       * 僅用通用特徵訓練分走廊 LGB + CatBoost（4 類走廊含 Ordinal）模型；
       * 在 2026 該**100% 未見連假**上評測，與 `Hist_Baseline` 及 `V7_Grand` 比較。
  3. 2026 非連假日（`is_holiday_period == 0`，共 25 天 / 14,400 列）評測：
     - 比較 `Hist_Baseline` vs `Generic_AllDay (無連假名稱)` vs `V7_Grand`。

輸出：
  - outputs/final_report/v8_loho/loho_results_2026.csv
  - outputs/final_report/v8_loho/non_holiday_2026.csv
  - outputs/final_report/v8_loho/tisvcloud_head_check.json
  - outputs/final_report/figures/fig9_unseen_holiday_generalization.png (300 DPI)
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import optimize_v2 as o2  # noqa: E402
from research_v4_full_benchmark import (  # noqa: E402
    CLASS_LABELS, COR_DUMMIES, align_proba, eval_metrics, predict_hist_baseline,
)
from research_v5_factors import (  # noqa: E402
    FACTOR_GROUPS, _build_date_lookup, enrich_v5_factors,
)

OUT_REPORT = ROOT / "outputs" / "final_report"
OUT_V8 = OUT_REPORT / "v8_loho"
FIGS = OUT_REPORT / "figures"
OUT_V8.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

UNSEEN_HOLIDAYS = ["228", "清明", "端午", "中秋"]

GENERIC_BASE_FEATURES = [
    # Generic time & cyclical
    "slot_sin", "slot_cos", "hour_sin", "hour_cos",
    "weekday", "is_weekend", "is_friday", "is_sunday", "is_monday",
    "is_day_off_det", "day_of_year_sin", "day_of_year_cos", "month",
    # Generic holiday structure (NO event_code, NO ev_* one-hots)
    "is_holiday_period", "event_total_days", "event_day_index",
    "days_to_event_end", "days_to_event_start", "days_since_event_end",
    "holiday_progress", "is_window_start", "is_window_end",
    "is_departure_window", "is_return_window",
    "departure_x_south", "return_x_north",
    "leave_leverage", "is_long_weekend", "makeup_week_flag",
] + FACTOR_GROUPS["G2_SOLAR"] + FACTOR_GROUPS["G3_ANTICIP"] + FACTOR_GROUPS["G4_POLICY"]


def probe_tisvcloud_head(url: str, timeout: float = 5.0) -> dict:
    """Quick HTTP HEAD check (no download) to test historical tar.gz reachability."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            elapsed = time.perf_counter() - t0
            cl = resp.headers.get("Content-Length")
            lm = resp.headers.get("Last-Modified")
            return {
                "url": url,
                "reachable": True,
                "status": int(resp.status),
                "content_length_bytes": int(cl) if cl and cl.isdigit() else None,
                "content_length_mb": round(int(cl) / (1024 * 1024), 2) if cl and cl.isdigit() else None,
                "last_modified": lm,
                "elapsed_sec": round(elapsed, 3),
                "error": None,
            }
    except urllib.error.HTTPError as e:
        return {
            "url": url,
            "reachable": False,
            "status": int(e.code),
            "content_length_bytes": None,
            "content_length_mb": None,
            "last_modified": None,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "error": f"HTTPError {e.code}: {e.reason}",
        }
    except Exception as e:
        return {
            "url": url,
            "reachable": False,
            "status": None,
            "content_length_bytes": None,
            "content_length_mb": None,
            "last_modified": None,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "error": f"{type(e).__name__}: {e}",
        }


def add_generic_lodo_hist_features(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Compute strictly holiday-name-agnostic corridor historical features via LODO.

    Uses NO `event_type` and NO `event_code`.
    - Base corridor × 15m slot prior (LODO on train, full train on test)
    - Generic corridor × 15m slot × is_holiday_period (Empirical Bayes smoothed to slot prior)
    - Generic corridor × hour × (is_holiday_period, is_departure_window, is_return_window)
    - Generic corridor × hour × (is_holiday_period, is_last_day_before_work, is_penultimate_holiday)
    """
    tr = train.copy()
    te = test.copy()

    for d in (tr, te):
        d["_hour"] = (pd.to_numeric(d["time_slot_15m"], errors="coerce").fillna(0).astype(int) // 4)
        d["_hol"] = pd.to_numeric(d["is_holiday_period"], errors="coerce").fillna(0).astype(int)
        d["_dep"] = pd.to_numeric(d["is_departure_window"], errors="coerce").fillna(0).astype(int)
        d["_ret"] = pd.to_numeric(d["is_return_window"], errors="coerce").fillna(0).astype(int)
        d["_last"] = pd.to_numeric(d["is_last_day_before_work"], errors="coerce").fillna(0).astype(int)
        d["_penult"] = pd.to_numeric(d["is_penultimate_holiday"], errors="coerce").fillna(0).astype(int)
        d["_sev"] = (pd.to_numeric(d["congestion_level"], errors="coerce").fillna(0) >= 2).astype(float)
        d["_spd"] = pd.to_numeric(d["speed_kmh"], errors="coerce")
        d["_lvl"] = pd.to_numeric(d["congestion_level"], errors="coerce")
        d["_tt"] = pd.to_numeric(d["travel_time_min"], errors="coerce")

    cor_means = tr.groupby("corridor_id", sort=False).agg(
        _c_spd=("_spd", "mean"),
        _c_lvl=("_lvl", "mean"),
        _c_sev=("_sev", "mean"),
        _c_tt=("_tt", "mean"),
    )

    def _lodo_group(gkeys: list[str], prefix: str, m_smooth: float, prior_cols: dict[str, str]):
        agg_all = tr.groupby(gkeys, sort=False).agg(
            cnt=("_tt", "count"),
            spd_s=("_spd", "sum"),
            lvl_s=("_lvl", "sum"),
            sev_s=("_sev", "sum"),
            tt_s=("_tt", "sum"),
        ).reset_index()
        agg_day = tr.groupby(["date"] + gkeys, sort=False).agg(
            d_cnt=("_tt", "count"),
            d_spd=("_spd", "sum"),
            d_lvl=("_lvl", "sum"),
            d_sev=("_sev", "sum"),
            d_tt=("_tt", "sum"),
        ).reset_index()

        tr_m = tr[gkeys + ["date"]].merge(agg_all, on=gkeys, how="left").merge(
            agg_day, on=["date"] + gkeys, how="left"
        )
        te_m = te[gkeys].merge(agg_all, on=gkeys, how="left")

        cols_added = []
        for short, scol, dcol in (
            ("speed", "spd_s", "d_spd"),
            ("level", "lvl_s", "d_lvl"),
            ("severe_rate", "sev_s", "d_sev"),
            ("travel", "tt_s", "d_tt"),
        ):
            pcol = prior_cols[short]
            p_tr = tr[pcol].to_numpy(dtype=float)
            p_te = te[pcol].to_numpy(dtype=float)

            c_tr = (tr_m["cnt"].fillna(0) - tr_m["d_cnt"].fillna(0)).to_numpy(dtype=float)
            s_tr = (tr_m[scol].fillna(0) - tr_m[dcol].fillna(0)).to_numpy(dtype=float)
            v_tr = (s_tr + m_smooth * p_tr) / np.maximum(c_tr + m_smooth, 1e-8)

            c_te = te_m["cnt"].fillna(0).to_numpy(dtype=float)
            s_te = te_m[scol].fillna(0).to_numpy(dtype=float)
            v_te = (s_te + m_smooth * p_te) / np.maximum(c_te + m_smooth, 1e-8)

            cname = f"{prefix}_{short}"
            tr[cname] = v_tr
            te[cname] = v_te
            cols_added.append(cname)
        return cols_added

    # Attach corridor-level fallback priors
    for d in (tr, te):
        for short, ccol in (
            ("speed", "_c_spd"),
            ("level", "_c_lvl"),
            ("severe_rate", "_c_sev"),
            ("travel", "_c_tt"),
        ):
            d[f"_p0_{short}"] = d["corridor_id"].map(cor_means[ccol]).to_numpy(dtype=float)

    p0 = {s: f"_p0_{s}" for s in ("speed", "level", "severe_rate", "travel")}
    new_cols: list[str] = []

    # 1. Generic corridor × 15m slot (completely agnostic to holiday or event_type)
    new_cols += _lodo_group(["corridor_id", "time_slot_15m"], "gen_hist_slot", 4.0, p0)
    p1 = {s: f"gen_hist_slot_{s}" for s in ("speed", "level", "severe_rate", "travel")}

    # 2. Generic corridor × 15m slot × is_holiday_period
    new_cols += _lodo_group(["corridor_id", "time_slot_15m", "_hol"], "gen_hist_hol", 6.0, p1)

    # 3. Generic corridor × hour × (is_holiday_period, is_departure_window, is_return_window)
    new_cols += _lodo_group(["corridor_id", "_hol", "_dep", "_ret", "_hour"], "gen_prof_depret", 8.0, p1)

    # 4. Generic corridor × hour × (is_holiday_period, is_last_day_before_work, is_penultimate_holiday)
    new_cols += _lodo_group(["corridor_id", "_hol", "_last", "_penult", "_hour"], "gen_prof_retrole", 8.0, p1)

    # Surge ratios vs generic corridor-slot baseline
    for d in (tr, te):
        base_tt = np.maximum(d["gen_hist_slot_travel"].to_numpy(dtype=float), 1.0)
        d["gen_surge_hol"] = d["gen_hist_hol_travel"].to_numpy(dtype=float) / base_tt
        d["gen_surge_depret"] = d["gen_prof_depret_travel"].to_numpy(dtype=float) / base_tt
        d["gen_surge_retrole"] = d["gen_prof_retrole_travel"].to_numpy(dtype=float) / base_tt
    new_cols += ["gen_surge_hol", "gen_surge_depret", "gen_surge_retrole"]

    drop_tmp = [
        "_hour", "_hol", "_dep", "_ret", "_last", "_penult", "_sev", "_spd", "_lvl", "_tt",
        "_p0_speed", "_p0_level", "_p0_severe_rate", "_p0_travel",
    ]
    tr = tr.drop(columns=drop_tmp)
    te = te.drop(columns=drop_tmp)
    return tr, te, new_cols


def fit_predict_generic_corridor(tr_c: pd.DataFrame, te_c: pd.DataFrame, feats: list[str]):
    """Train holiday-agnostic LGB + CatBoost (+ Ordinal for >=3 classes) per corridor."""
    fc = [
        f for f in feats
        if f not in COR_DUMMIES and f in tr_c.columns and f in te_c.columns
        and float(pd.to_numeric(tr_c[f], errors="coerce").std(skipna=True) or 0.0) > 1e-8
    ]
    Xtr = tr_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr_c["congestion_level"].astype(int).to_numpy()
    y_log = np.log1p(np.maximum(tr_c["travel_time_min"].astype(float).to_numpy(), 0.0))

    classes = np.unique(ytr)
    n_cls = len(classes)
    cw = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

    # Generic holiday weighting only (NO ev_春節 or any holiday-specific weight)
    is_hol = pd.to_numeric(tr_c["is_holiday_period"], errors="coerce").fillna(0).to_numpy()
    sw_reg = np.where(is_hol == 1, 1.8, 1.0)

    min_child = 15
    l2_reg = 3.0
    depth_cb = 6

    # 1. Classification: LGB + CatBoost (+ Ordinal for N5)
    lgb_cp = dict(
        objective="binary" if n_cls == 2 else "multiclass",
        n_estimators=280, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_lambda=l2_reg,
        random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight="balanced",
    )
    if n_cls > 2:
        lgb_cp["num_class"] = n_cls
    p_lgb = align_proba(lgb.LGBMClassifier(**lgb_cp).fit(Xtr, ytr).predict_proba(Xte), classes)

    cb_c = CatBoostClassifier(
        loss_function="Logloss" if n_cls == 2 else "MultiClass",
        iterations=280, depth=depth_cb, learning_rate=0.04, l2_leaf_reg=l2_reg + 1.0,
        random_seed=config.RANDOM_STATE, verbose=0, thread_count=6, class_weights=cw,
    ).fit(Xtr, ytr)
    p_cb = align_proba(cb_c.predict_proba(Xte), cb_c.classes_)

    if n_cls >= 3:
        cum = np.zeros((len(Xte), 3), dtype=float)
        for ki, th in enumerate((1, 2, 3)):
            yk = (ytr >= th).astype(int)
            if yk.sum() < 10:
                continue
            ml = lgb.LGBMClassifier(
                objective="binary", n_estimators=240, learning_rate=0.04, num_leaves=31,
                min_child_samples=min_child, subsample=0.85, subsample_freq=1,
                colsample_bytree=0.75, reg_lambda=l2_reg, random_state=42 + th,
                n_jobs=-1, verbose=-1, class_weight="balanced",
            ).fit(Xtr, yk)
            mc = CatBoostClassifier(
                loss_function="Logloss", iterations=240, depth=depth_cb, learning_rate=0.04,
                l2_leaf_reg=l2_reg + 1.0, random_seed=42 + th, verbose=0, thread_count=6,
                auto_class_weights="Balanced",
            ).fit(Xtr, yk)
            cum[:, ki] = 0.5 * ml.predict_proba(Xte)[:, 1] + 0.5 * mc.predict_proba(Xte)[:, 1]
        cum[:, 1] = np.minimum(cum[:, 1], cum[:, 0])
        cum[:, 2] = np.minimum(cum[:, 2], cum[:, 1])
        p_ord = np.column_stack([
            np.clip(1.0 - cum[:, 0], 0, 1),
            np.clip(cum[:, 0] - cum[:, 1], 0, 1),
            np.clip(cum[:, 1] - cum[:, 2], 0, 1),
            np.clip(cum[:, 2], 0, 1),
        ])
        p_ord /= np.maximum(p_ord.sum(axis=1, keepdims=True), 1e-8)
        proba = 0.35 * p_lgb + 0.35 * p_cb + 0.30 * p_ord
    else:
        proba = 0.5 * p_lgb + 0.5 * p_cb

    # 2. Regression: log1p Q50 + RMSE blend (LGB + CatBoost) + P90
    lgb_rp = dict(
        n_estimators=320, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_lambda=l2_reg,
        random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    l50 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.5, **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    lrm = np.expm1(lgb.LGBMRegressor(objective="regression", **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    l90 = np.expm1(lgb.LGBMRegressor(objective="quantile", alpha=0.9, **lgb_rp).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))

    c50 = np.expm1(CatBoostRegressor(
        loss_function="Quantile:alpha=0.5", iterations=300, depth=depth_cb,
        learning_rate=0.04, l2_leaf_reg=l2_reg + 1.0, random_seed=42,
        verbose=0, thread_count=6,
    ).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    crm = np.expm1(CatBoostRegressor(
        loss_function="RMSE", iterations=300, depth=depth_cb,
        learning_rate=0.04, l2_leaf_reg=l2_reg + 1.0, random_seed=42,
        verbose=0, thread_count=6,
    ).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))
    c90 = np.expm1(CatBoostRegressor(
        loss_function="Quantile:alpha=0.9", iterations=300, depth=depth_cb,
        learning_rate=0.04, l2_leaf_reg=l2_reg + 1.0, random_seed=42,
        verbose=0, thread_count=6,
    ).fit(Xtr, y_log, sample_weight=sw_reg).predict(Xte))

    p50 = 0.30 * l50 + 0.30 * c50 + 0.20 * lrm + 0.20 * crm
    p90 = np.maximum(0.5 * l90 + 0.5 * c90, p50)
    return proba, p50, p90


def run_generic_all_corridors(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]):
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    proba = np.zeros((n, 4), dtype=float)
    p50 = np.zeros(n, dtype=float)
    p90 = np.zeros(n, dtype=float)
    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        p, q50, q90 = fit_predict_generic_corridor(
            tr.loc[m_tr].reset_index(drop=True),
            te.loc[m_te].reset_index(drop=True),
            feats,
        )
        proba[m_te] = p
        p50[m_te] = q50
        p90[m_te] = q90
    return proba, proba.argmax(axis=1), p50, p90


def compute_slice_metrics(
    df_sub: pd.DataFrame, proba: np.ndarray, pred: np.ndarray, p50: np.ndarray, p90: np.ndarray
) -> dict:
    yc = df_sub["congestion_level"].astype(int).to_numpy()
    yr = df_sub["travel_time_min"].astype(float).to_numpy()
    m_n5 = df_sub["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
    m = eval_metrics(yc, proba, pred, yr, p50, p90)
    return {
        "n_rows": int(len(df_sub)),
        "n_days": int(df_sub["date"].nunique()),
        "macro_f1": m["macro_f1"],
        "severe_recall": m["severe_recall"],
        "severe_precision": m["severe_precision"],
        "p50_mae": m["p50_mae"],
        "p50_mape_pct": m["p50_mape_pct"],
        "n5_mae": float(np.mean(np.abs(yr[m_n5] - p50[m_n5]))),
        "p90_coverage": m["p90_coverage"],
    }


def make_fig9(df_loho: pd.DataFrame, df_nonhol: pd.DataFrame):
    """Generate 300-DPI Traditional Chinese Figure 9 comparing Hist_Baseline vs LOHO-Unseen vs V7_Grand."""
    cats = UNSEEN_HOLIDAYS + ["非連假\n(25日)"]

    def _get(df, col_key, key_val, model_name, metric):
        sub = df[(df[col_key] == key_val) & (df["model"] == model_name)]
        return float(sub[metric].iloc[0]) if len(sub) else np.nan

    models_spec = [
        ("Hist_Baseline", "歷史同期基準 (Hist_Baseline)", "#CBD5E1"),
        ("LOHO_Unseen", "LOHO 未見連假泛化模型 (0筆歷史)", "#2563EB"),
        ("V7_Grand", "V7 完整模型 (含連假歷史)", "#0F172A"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))
    x = np.arange(len(cats))
    w = 0.25

    # Panel A: Macro F1
    for idx, (mkey, mlbl, color) in enumerate(models_spec):
        vals = []
        for h in UNSEEN_HOLIDAYS:
            vals.append(_get(df_loho, "holiday", h, mkey, "macro_f1"))
        # Non-holiday slot: use Generic_AllDay for middle bar if present
        nh_key = "Generic_AllDay" if mkey == "LOHO_Unseen" else mkey
        vals.append(_get(df_nonhol, "slice", "Non_Holiday_25d", nh_key, "macro_f1"))

        bars = axes[0].bar(x + (idx - 1) * w, vals, width=w, label=mlbl, color=color, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                axes[0].text(
                    b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold" if idx == 1 else "normal",
                    color="#1E3A8A" if idx == 1 else "#0F172A",
                )

    axes[0].axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=10)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Macro F1（越高越好）", fontsize=10.5)
    axes[0].set_title("(a) 壅塞等級分類：Macro F1（未見連假 vs 非連假）", fontsize=11.5, fontweight="bold")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: N5 P50 MAE (min)
    colors_b = ["#CBD5E1", "#10B981", "#0F172A"]
    for idx, (mkey, mlbl, _) in enumerate(models_spec):
        vals = []
        for h in UNSEEN_HOLIDAYS:
            vals.append(_get(df_loho, "holiday", h, mkey, "n5_mae"))
        nh_key = "Generic_AllDay" if mkey == "LOHO_Unseen" else mkey
        vals.append(_get(df_nonhol, "slice", "Non_Holiday_25d", nh_key, "n5_mae"))

        bars = axes[1].bar(x + (idx - 1) * w, vals, width=w, label=mlbl, color=colors_b[idx], edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                axes[1].text(
                    b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold" if idx == 1 else "normal",
                    color="#065F46" if idx == 1 else "#0F172A",
                )

    axes[1].axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats, fontsize=10)
    ymax_b = max(
        df_loho["n5_mae"].max(),
        df_nonhol["n5_mae"].max(),
    ) * 1.24
    axes[1].set_ylim(0, max(ymax_b, 6.8))
    axes[1].set_ylabel("國5 P50 MAE（分鐘，越低越好）", fontsize=10.5)
    axes[1].set_title("(b) 國道5號旅行時間誤差：P50 MAE（分鐘）", fontsize=11.5, fontweight="bold")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "圖 9：未見連假泛化實驗（Leave-One-Holiday-Out）與非連假日評測（2026 外部測試集）",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_fig = FIGS / "fig9_unseen_holiday_generalization.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_fig}", flush=True)


def main():
    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Quick 5-second HTTP HEAD check on 2022 CNY M05A tar.gz
    # ------------------------------------------------------------------
    url_2022 = "https://tisvcloud.freeway.gov.tw/history/TDCS/M05A/M05A_20220205.tar.gz"
    head_res = probe_tisvcloud_head(url_2022, timeout=5.0)
    (OUT_V8 / "tisvcloud_head_check.json").write_text(
        json.dumps(head_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== 1. TISVCLOUD 2022 CNY M05A HEAD Check ===", flush=True)
    print(json.dumps(head_res, ensure_ascii=False), flush=True)

    # ------------------------------------------------------------------
    # 2. Load 2026 Split + Enrich with Generic V5 Factors (Solar, Anticip, Policy)
    # ------------------------------------------------------------------
    tr26_raw, te26_raw = o2.load_split("2026")
    tr26_raw = tr26_raw.sort_values(["date", "corridor_id", "time_slot_15m"]).reset_index(drop=True)
    te26_raw = te26_raw.sort_values(["date", "corridor_id", "time_slot_15m"]).reset_index(drop=True)

    all_dates = pd.concat([tr26_raw["date"], te26_raw["date"]], ignore_index=True)
    date_lkp = _build_date_lookup(all_dates)
    tr26 = enrich_v5_factors(tr26_raw, date_lkp)
    te26 = enrich_v5_factors(te26_raw, date_lkp)

    # Load V7 Grand predictions (aligned identically)
    v7 = pd.read_csv(OUT_REPORT / "predictions_2026_v7_grand.csv")
    v7["date"] = pd.to_datetime(v7["date"])
    v7 = v7.sort_values(["date", "corridor_id", "time_slot_15m"]).reset_index(drop=True)
    assert len(v7) == len(te26), f"Row mismatch: v7={len(v7)} vs te26={len(te26)}"
    assert (v7["date"] == te26["date"]).all()
    assert (v7["corridor_id"] == te26["corridor_id"]).all()
    assert (v7["time_slot_15m"] == te26["time_slot_15m"]).all()

    P_v7 = v7[["prob_v7_c0", "prob_v7_c1", "prob_v7_c2", "prob_v7_c3"]].to_numpy(dtype=float)
    pred_v7 = v7["pred_v7_cls"].to_numpy(dtype=int)
    p50_v7 = v7["p50_v7"].to_numpy(dtype=float)
    p90_v7 = v7["p90_v7"].to_numpy(dtype=float)

    # Standard Historical Baseline on 2026
    P_hb, pred_hb, p50_hb, p90_hb = predict_hist_baseline(tr26, te26)

    # Verify ZERO holiday-name leakage in GENERIC_BASE_FEATURES
    forbidden = {"event_code", "ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋", "ev_國慶"} | set(FACTOR_GROUPS["G1_LUNAR"])
    assert not (set(GENERIC_BASE_FEATURES) & forbidden), "Forbidden holiday-specific feature detected!"

    # ------------------------------------------------------------------
    # 3. Leave-One-Holiday-Type-Out (LOHO) Experiment on 2026
    # ------------------------------------------------------------------
    print("\n=== 2. Leave-One-Holiday-Out (LOHO) Generalization Experiment (2026) ===", flush=True)
    loho_rows = []
    for hol in UNSEEN_HOLIDAYS:
        ev_col = f"ev_{hol}"
        tr_loho_raw = tr26.loc[tr26[ev_col].fillna(0) == 0].reset_index(drop=True)
        m_te_hol = te26[ev_col].fillna(0).to_numpy() == 1
        te_hol_raw = te26.loc[m_te_hol].reset_index(drop=True)

        removed_rows = len(tr26) - len(tr_loho_raw)
        tr_loho, te_hol, gen_hist_cols = add_generic_lodo_hist_features(tr_loho_raw, te_hol_raw)
        generic_feats = [f for f in GENERIC_BASE_FEATURES if f in tr_loho.columns] + gen_hist_cols

        t_f = time.perf_counter()
        P_loho, pred_loho, p50_loho, p90_loho = run_generic_all_corridors(tr_loho, te_hol, generic_feats)
        dt_f = time.perf_counter() - t_f

        # Evaluate Hist_Baseline, LOHO_Unseen, V7_Grand on the exact same 2026 holiday slice
        for mname, P_m, pr_m, q50_m, q90_m in (
            ("Hist_Baseline", P_hb[m_te_hol], pred_hb[m_te_hol], p50_hb[m_te_hol], p90_hb[m_te_hol]),
            ("LOHO_Unseen", P_loho, pred_loho, p50_loho, p90_loho),
            ("V7_Grand", P_v7[m_te_hol], pred_v7[m_te_hol], p50_v7[m_te_hol], p90_v7[m_te_hol]),
        ):
            met = compute_slice_metrics(te_hol, P_m, pr_m, q50_m, q90_m)
            loho_rows.append({
                "holiday": hol,
                "model": mname,
                "train_rows_used": len(tr_loho) if mname == "LOHO_Unseen" else len(tr26),
                "train_rows_removed": removed_rows if mname == "LOHO_Unseen" else 0,
                "n_features": len(generic_feats) if mname == "LOHO_Unseen" else np.nan,
                **met,
            })

        # Print per-holiday comparison
        sub_h = [r for r in loho_rows if r["holiday"] == hol]
        print(f"\n  [{hol}] (removed {removed_rows} train rows, {len(generic_feats)} generic feats, {dt_f:.1f}s):", flush=True)
        for r in sub_h:
            print(
                f"    {r['model']:<15} | F1={r['macro_f1']:.4f} SevRec={r['severe_recall']:.4f} "
                f"SevPrec={r['severe_precision']:.4f} MAE={r['p50_mae']:.2f} "
                f"MAPE={r['p50_mape_pct']:.2f}% N5_MAE={r['n5_mae']:.2f} P90={r['p90_coverage']:.3f}",
                flush=True,
            )

    # Add 4-holiday Macro Average rows
    df_loho = pd.DataFrame(loho_rows)
    avg_rows = []
    for mname in ("Hist_Baseline", "LOHO_Unseen", "V7_Grand"):
        sub = df_loho[df_loho["model"] == mname]
        avg_rows.append({
            "holiday": "4連假平均",
            "model": mname,
            "train_rows_used": int(sub["train_rows_used"].mean()),
            "train_rows_removed": int(sub["train_rows_removed"].mean()),
            "n_features": sub["n_features"].mean(),
            "n_rows": int(sub["n_rows"].sum()),
            "n_days": int(sub["n_days"].sum()),
            "macro_f1": float(sub["macro_f1"].mean()),
            "severe_recall": float(sub["severe_recall"].mean()),
            "severe_precision": float(sub["severe_precision"].mean()),
            "p50_mae": float(sub["p50_mae"].mean()),
            "p50_mape_pct": float(sub["p50_mape_pct"].mean()),
            "n5_mae": float(sub["n5_mae"].mean()),
            "p90_coverage": float(sub["p90_coverage"].mean()),
        })
    df_loho_full = pd.concat([df_loho, pd.DataFrame(avg_rows)], ignore_index=True)
    df_loho_full.to_csv(OUT_V8 / "loho_results_2026.csv", index=False, encoding="utf-8-sig")

    print("\n  [4-Holiday Macro Average (228, 清明, 端午, 中秋)]:", flush=True)
    for r in avg_rows:
        print(
            f"    {r['model']:<15} | F1={r['macro_f1']:.4f} SevRec={r['severe_recall']:.4f} "
            f"SevPrec={r['severe_precision']:.4f} MAE={r['p50_mae']:.2f} "
            f"MAPE={r['p50_mape_pct']:.2f}% N5_MAE={r['n5_mae']:.2f} P90={r['p90_coverage']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. 2026 Non-Holiday Days (is_holiday_period == 0, 25 days)
    # ------------------------------------------------------------------
    print("\n=== 3. 2026 Non-Holiday Days (is_holiday_period == 0, 25 days) ===", flush=True)
    m_nh = te26["is_holiday_period"].fillna(0).to_numpy() == 0
    te_nh_raw = te26.loc[m_nh].reset_index(drop=True)

    # Also evaluate the Holiday-Agnostic Generic Model trained on all 2023-2025 (no holiday names)
    tr_gen_all, te_nh_gen, gen_hist_cols_nh = add_generic_lodo_hist_features(tr26, te_nh_raw)
    generic_feats_nh = [f for f in GENERIC_BASE_FEATURES if f in tr_gen_all.columns] + gen_hist_cols_nh
    P_gnh, pred_gnh, p50_gnh, p90_gnh = run_generic_all_corridors(tr_gen_all, te_nh_gen, generic_feats_nh)

    nh_rows = []
    # Overall 25 non-holiday days + Weekend vs Weekday breakdown
    slices_nh = [
        ("Non_Holiday_25d", np.ones(len(te_nh_raw), dtype=bool)),
        ("Non_Holiday_Weekend", te_nh_raw["is_weekend"].fillna(0).to_numpy() == 1),
        ("Non_Holiday_Weekday", te_nh_raw["is_weekend"].fillna(0).to_numpy() == 0),
    ]
    for sname, smask in slices_nh:
        if smask.sum() == 0:
            continue
        sub_df = te_nh_raw.loc[smask].reset_index(drop=True)
        for mname, P_m, pr_m, q50_m, q90_m in (
            ("Hist_Baseline", P_hb[m_nh][smask], pred_hb[m_nh][smask], p50_hb[m_nh][smask], p90_hb[m_nh][smask]),
            ("Generic_AllDay", P_gnh[smask], pred_gnh[smask], p50_gnh[smask], p90_gnh[smask]),
            ("V7_Grand", P_v7[m_nh][smask], pred_v7[m_nh][smask], p50_v7[m_nh][smask], p90_v7[m_nh][smask]),
        ):
            met = compute_slice_metrics(sub_df, P_m, pr_m, q50_m, q90_m)
            nh_rows.append({"slice": sname, "model": mname, **met})

    df_nh = pd.DataFrame(nh_rows)
    df_nh.to_csv(OUT_V8 / "non_holiday_2026.csv", index=False, encoding="utf-8-sig")
    print(
        df_nh[[
            "slice", "model", "n_days", "macro_f1", "severe_recall",
            "severe_precision", "p50_mae", "p50_mape_pct", "n5_mae", "p90_coverage",
        ]].to_string(index=False),
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Generate Figure 9
    # ------------------------------------------------------------------
    make_fig9(df_loho, df_nh)

    print(f"\nAll V8 LOHO experiments completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
