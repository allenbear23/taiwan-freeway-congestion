# -*- coding: utf-8 -*-
"""V4 研究階段一：特徵工程（補回確定性日曆/SPATIAL/交互特徵）與迴歸目標函數比較（2025 val）。

防洩漏原則：
  - 所有探索與架構選擇僅在 2025 validation (train 2023-2024, val 2025) 進行，
    完全不看 2026 holdout。
  - 特徵清單限制為 2025 與 2026 皆有資料的欄位（schema-aligned）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import optimize_v2 as o2  # noqa: E402

OUT = ROOT / "outputs" / "final_report"
OUT.mkdir(parents=True, exist_ok=True)

CLASS_LABELS = [0, 1, 2, 3]
COR_DUMMIES = {"cor_N1_SB", "cor_N5_NB", "cor_N5_SB", "cor_N1_NB", "cor_N3_NB", "cor_N3_SB"}


def add_v4_features(df: pd.DataFrame) -> pd.DataFrame:
    """純確定性/D-1 特徵工程（2023-2026 皆 0% 缺失，無任何當日洩漏）。"""
    d = df.copy()
    is_hol = pd.to_numeric(d["is_holiday_period"], errors="coerce").fillna(0)
    is_wknd = pd.to_numeric(d["is_weekend"], errors="coerce").fillna(0)
    makeup = pd.to_numeric(d.get("makeup_week_flag", 0), errors="coerce").fillna(0)

    # 1. 確定性放假日（補回 2026 缺失的 is_day_off，與 2023-2025 一致率 >98%）
    d["is_day_off_det"] = (((is_wknd == 1) | (is_hol == 1)) & (makeup != 1)).astype(float)

    # 2. 歷史瓶頸與旅行時間結構特徵（全部來自 train-only 歷史統計）
    h_spd = pd.to_numeric(d["hist_mean_speed"], errors="coerce").fillna(85.0)
    h_sev = pd.to_numeric(d["hist_severe_rate"], errors="coerce").fillna(0.0)
    h_lvl = pd.to_numeric(d["hist_mean_level"], errors="coerce").fillna(0.0)
    h_tt = pd.to_numeric(d["hist_mean_travel"], errors="coerce")
    h_p90 = pd.to_numeric(d["hist_p90_travel"], errors="coerce")
    h_smin = pd.to_numeric(d["hist_sec_speed_min"], errors="coerce")

    d["hist_travel_spread"] = (h_p90 - h_tt).clip(lower=0.0)
    d["hist_travel_p90_ratio"] = h_p90 / h_tt.clip(lower=1.0)
    d["hist_speed_min_ratio"] = h_smin / h_spd.clip(lower=1.0)
    d["hist_nonsevere_cong"] = (h_lvl - 2.0 * h_sev).clip(lower=0.0)

    # 3. 連假 × 歷史風險 / 時段交互項
    d["hol_x_hist_sev"] = is_hol * h_sev
    d["hol_x_hist_lvl"] = is_hol * h_lvl
    d["hol_x_hist_tt"] = is_hol * h_tt.fillna(0.0)
    d["hol_x_slot_sin"] = is_hol * pd.to_numeric(d["slot_sin"], errors="coerce").fillna(0.0)
    d["hol_x_slot_cos"] = is_hol * pd.to_numeric(d["slot_cos"], errors="coerce").fillna(0.0)
    d["dayoff_x_hist_sev"] = d["is_day_off_det"] * h_sev
    d["dep_x_slot_sin"] = pd.to_numeric(d["is_departure_window"], errors="coerce").fillna(0.0) * pd.to_numeric(d["slot_sin"], errors="coerce").fillna(0.0)
    d["ret_x_slot_sin"] = pd.to_numeric(d["is_return_window"], errors="coerce").fillna(0.0) * pd.to_numeric(d["slot_sin"], errors="coerce").fillna(0.0)
    d["dep_x_hist_sev"] = pd.to_numeric(d["is_departure_window"], errors="coerce").fillna(0.0) * h_sev
    d["ret_x_hist_sev"] = pd.to_numeric(d["is_return_window"], errors="coerce").fillna(0.0) * h_sev
    return d


V4_INTERACT_COLS = [
    "is_day_off_det", "hist_travel_spread", "hist_travel_p90_ratio",
    "hist_speed_min_ratio", "hist_nonsevere_cong",
    "hol_x_hist_sev", "hol_x_hist_lvl", "hol_x_hist_tt",
    "hol_x_slot_sin", "hol_x_slot_cos", "dayoff_x_hist_sev",
    "dep_x_slot_sin", "ret_x_slot_sin", "dep_x_hist_sev", "ret_x_hist_sev",
]


def get_schema_safe_base(tr25, te25, tr26, te26, candidates):
    out = []
    for f in candidates:
        if f in COR_DUMMIES:
            continue
        ok = True
        for df_i in (tr25, te25, tr26, te26):
            if f not in df_i.columns or pd.to_numeric(df_i[f], errors="coerce").notna().sum() < 50:
                ok = False
                break
        if ok:
            out.append(f)
    return out


def align_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    full = np.zeros((len(proba), 4), dtype=float)
    for i, c in enumerate(classes):
        full[:, int(c)] = proba[:, i]
    s = full.sum(axis=1, keepdims=True)
    return np.divide(full, np.where(s > 0, s, 1.0))


def eval_per_corr_lgb(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], reg_mode: str = "log1p") -> dict:
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    proba_all = np.zeros((n, 4), dtype=float)
    p50_all = np.zeros(n, dtype=float)
    p90_all = np.zeros(n, dtype=float)

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c = tr.loc[m_tr]
        te_c = te.loc[m_te]
        fc = [f for f in feats if float(pd.to_numeric(tr_c[f], errors="coerce").std(skipna=True) or 0) > 1e-8]

        Xtr = tr_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
        Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
        ytr = tr_c["congestion_level"].astype(int).to_numpy()
        yreg_tr = tr_c["travel_time_min"].astype(float).to_numpy()
        anchor_tr = pd.to_numeric(tr_c["hist_mean_travel"], errors="coerce").fillna(np.median(yreg_tr)).to_numpy(dtype=float)
        anchor_te = pd.to_numeric(te_c["hist_mean_travel"], errors="coerce").fillna(np.median(yreg_tr)).to_numpy(dtype=float)

        classes = np.unique(ytr)
        clf_p = dict(
            objective="binary" if len(classes) == 2 else "multiclass",
            n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=25,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
            random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight="balanced",
        )
        if len(classes) > 2:
            clf_p["num_class"] = len(classes)
        clf = lgb.LGBMClassifier(**clf_p).fit(Xtr, ytr)
        proba_all[m_te] = align_proba(clf.predict_proba(Xte), clf.classes_)

        if reg_mode == "raw":
            yt = yreg_tr
        elif reg_mode == "log1p":
            yt = np.log1p(np.maximum(yreg_tr, 0.0))
        elif reg_mode == "residual":
            yt = yreg_tr - anchor_tr
        elif reg_mode == "log_ratio":
            yt = np.log(np.maximum(yreg_tr, 1.0) / np.maximum(anchor_tr, 1.0))
        else:
            raise ValueError(reg_mode)

        reg_p = dict(
            objective="quantile", n_estimators=350, learning_rate=0.04,
            num_leaves=31, min_child_samples=25, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=3.0, random_state=config.RANDOM_STATE,
            n_jobs=-1, verbose=-1,
        )
        r50 = lgb.LGBMRegressor(**reg_p, alpha=0.5).fit(Xtr, yt).predict(Xte)
        r90 = lgb.LGBMRegressor(**reg_p, alpha=0.9).fit(Xtr, yt).predict(Xte)
        if reg_mode == "raw":
            p50, p90 = r50, r90
        elif reg_mode == "log1p":
            p50, p90 = np.expm1(r50), np.expm1(r90)
        elif reg_mode == "residual":
            p50, p90 = r50 + anchor_te, r90 + anchor_te
        elif reg_mode == "log_ratio":
            p50, p90 = np.exp(r50) * anchor_te, np.exp(r90) * anchor_te

        p50 = np.maximum(p50, 1.0)
        p90 = np.maximum(p90, p50)
        p50_all[m_te] = p50
        p90_all[m_te] = p90

    y_cls = te["congestion_level"].astype(int).to_numpy()
    y_reg = te["travel_time_min"].astype(float).to_numpy()
    pred = proba_all.argmax(axis=1)
    p_norm = np.clip(proba_all, 1e-7, 1.0)
    p_norm = p_norm / p_norm.sum(axis=1, keepdims=True)
    return {
        "n_feats": len(feats),
        "macro_f1": float(f1_score(y_cls, pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "severe_recall": float(recall_score(y_cls >= 2, pred >= 2, zero_division=0)),
        "severe_precision": float(precision_score(y_cls >= 2, pred >= 2, zero_division=0)),
        "log_loss": float(log_loss(y_cls, p_norm, labels=CLASS_LABELS)),
        "p50_mae": float(np.mean(np.abs(y_reg - p50_all))),
        "p50_mape_pct": float(np.mean(np.abs(y_reg - p50_all) / np.maximum(y_reg, 1.0)) * 100.0),
        "p90_coverage": float(np.mean(y_reg <= p90_all)),
        "p90_width": float(np.mean(p90_all - p50_all)),
    }


def main():
    t0 = time.perf_counter()
    tr25, te25 = o2.load_split("2025")
    tr26, te26 = o2.load_split("2026")
    tr25, te25 = add_v4_features(tr25), add_v4_features(te25)
    tr26, te26 = add_v4_features(tr26), add_v4_features(te26)

    f1 = get_schema_safe_base(tr25, te25, tr26, te26, o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS)
    f2 = get_schema_safe_base(tr25, te25, tr26, te26, o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS + o2.SPATIAL)
    f3 = get_schema_safe_base(tr25, te25, tr26, te26, o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS + o2.SPATIAL + V4_INTERACT_COLS)

    rows = []
    experiments = [
        ("F1_V3Safe", f1, "log1p"),
        ("F2_V3Safe+SPATIAL", f2, "log1p"),
        ("F3_V3Safe+SPATIAL+Interact", f3, "log1p"),
        ("F3_reg_raw", f3, "raw"),
        ("F3_reg_residual", f3, "residual"),
        ("F3_reg_log_ratio", f3, "log_ratio"),
    ]
    for name, feats, rmode in experiments:
        t = time.perf_counter()
        m = eval_per_corr_lgb(tr25, te25, feats, reg_mode=rmode)
        row = {"exp": name, "reg_mode": rmode, "sec": round(time.perf_counter() - t, 1), **m}
        rows.append(row)
        print(f"  {name:<27} ({rmode:<9}): F1={m['macro_f1']:.4f} SevRec={m['severe_recall']:.4f} "
              f"SevPrec={m['severe_precision']:.4f} MAE={m['p50_mae']:.2f} MAPE={m['p50_mape_pct']:.2f}% "
              f"P90Cov={m['p90_coverage']:.3f} ({row['sec']}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "v4_ablation_fe_reg.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved {OUT / 'v4_ablation_fe_reg.csv'} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
