# -*- coding: utf-8 -*-
"""Conformalized Quantile Regression (CQR) for P90 travel time."""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

OUT = Path("outputs/optimized/conformal")
OUT.mkdir(parents=True, exist_ok=True)
REG_BASE = {
    "objective": "quantile", "n_estimators": 400, "learning_rate": 0.05,
    "num_leaves": 31, "min_child_samples": 20, "subsample": 0.9, "subsample_freq": 1,
    "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": 42, "n_jobs": 8, "verbose": -1,
}


def load_split(tag):
    tr = pd.read_parquet(Path("data/processed") / f"v2_train_{tag}.parquet")
    te = pd.read_parquet(Path("data/processed") / f"v2_test_{tag}.parquet")
    tr["date"] = pd.to_datetime(tr["date"])
    te["date"] = pd.to_datetime(te["date"])
    return tr, te


def select_features(train, test, cands):
    out = []
    for f in cands:
        if f not in train.columns or f not in test.columns:
            continue
        tr = pd.to_numeric(train[f], errors="coerce")
        te = pd.to_numeric(test[f], errors="coerce")
        if tr.notna().sum() < 50 or te.notna().sum() < 50:
            continue
        if float(tr.std(skipna=True) or 0) < 1e-8:
            continue
        out.append(f)
    return out


def fit_q(train, features, alpha):
    X = train[features].apply(pd.to_numeric, errors="coerce").astype("float32")
    y = train["travel_time_min"].astype(float)
    reg = lgb.LGBMRegressor(**{**REG_BASE, "alpha": alpha})
    reg.fit(X, y)
    return reg


def predict_q(reg, test, features):
    X = test[features].apply(pd.to_numeric, errors="coerce").astype("float32")
    return np.asarray(reg.predict(X), dtype=float)


def metrics(y, p50, p90):
    pinball = float(np.mean(np.where(y >= p90, 0.1 * (y - p90), 0.9 * (p90 - y))))
    return {
        "p50_mae": float(np.mean(np.abs(y - p50))),
        "p90_cov": float(np.mean(y <= p90)),
        "mean_width": float(np.mean(p90 - p50)),
        "pinball": pinball,
    }


def main():
    import optimize_v2 as o2
    cands = o2.FEATURE_SETS["V2"]

    rows = []
    # Variant 1: train on 2023, calibrate on 2024, test on 2025
    tr24, te24 = load_split("2024")  # train 2023, test 2024
    feats24 = select_features(tr24, te24, cands)
    reg_p90_23 = fit_q(tr24, feats24, 0.9)
    reg_p50_23 = fit_q(tr24, feats24, 0.5)
    p90_cal = predict_q(reg_p90_23, te24, feats24)
    p50_cal = predict_q(reg_p50_23, te24, feats24)
    y_cal = te24["travel_time_min"].to_numpy(dtype=float)
    E = y_cal - p90_cal
    Q = float(np.quantile(E, 0.9))
    # final model on 2023 only for 2025 test
    tr25, te25 = load_split("2025")  # train 2023-2024, test 2025
    # retrain on 2023 only
    tr23 = tr25[tr25["date"].dt.year == 2023].copy().reset_index(drop=True)
    feats23 = select_features(tr23, te25, cands)
    reg_p90_23b = fit_q(tr23, feats23, 0.9)
    reg_p50_23b = fit_q(tr23, feats23, 0.5)
    p90_uncal = predict_q(reg_p90_23b, te25, feats23)
    p50 = predict_q(reg_p50_23b, te25, feats23)
    p90_cal_adj = p90_uncal + Q
    p90_cal_adj = np.maximum(p90_cal_adj, p50)
    y_te = te25["travel_time_min"].to_numpy(dtype=float)
    m_uncal = metrics(y_te, p50, p90_uncal)
    m_cal = metrics(y_te, p50, p90_cal_adj)
    rows.append({
        "variant": "V1 clean (train 2023, cal 2024, test 2025)",
        "n_train": len(tr23), "n_cal": len(te24), "n_test": len(te25),
        "p90_cov_uncal": m_uncal["p90_cov"], "p90_cov_cal": m_cal["p90_cov"],
        "p50_mae": m_cal["p50_mae"], "mean_width": m_cal["mean_width"],
        "pinball_cal": m_cal["pinball"],
    })
    pred1 = pd.DataFrame({
        "date": te25["date"].dt.strftime("%Y-%m-%d"),
        "corridor_id": te25["corridor_id"],
        "time_slot_15m": te25["time_slot_15m"],
        "y_true": y_te,
        "p50": p50,
        "p90_uncal": p90_uncal,
        "p90_cal": p90_cal_adj,
    })
    pred1.to_csv(OUT / "predictions_conformal_v1.csv", index=False, encoding="utf-8-sig")

    # Variant 2: train on 2023-2024, calibrate Q from 2023->2024, test 2025
    feats25 = select_features(tr25, te25, cands)
    reg_p90_full = fit_q(tr25, feats25, 0.9)
    reg_p50_full = fit_q(tr25, feats25, 0.5)
    p90_uncal2 = predict_q(reg_p90_full, te25, feats25)
    p50_2 = predict_q(reg_p50_full, te25, feats25)
    p90_cal_adj2 = p90_uncal2 + Q
    p90_cal_adj2 = np.maximum(p90_cal_adj2, p50_2)
    m_uncal2 = metrics(y_te, p50_2, p90_uncal2)
    m_cal2 = metrics(y_te, p50_2, p90_cal_adj2)
    rows.append({
        "variant": "V2 practical (train 2023-2024, cal Q from 2024, test 2025)",
        "n_train": len(tr25), "n_cal": len(te24), "n_test": len(te25),
        "p90_cov_uncal": m_uncal2["p90_cov"], "p90_cov_cal": m_cal2["p90_cov"],
        "p50_mae": m_cal2["p50_mae"], "mean_width": m_cal2["mean_width"],
        "pinball_cal": m_cal2["pinball"],
    })

    pd.DataFrame(rows).to_csv(OUT / "conformal_metrics.csv", index=False, encoding="utf-8-sig")
    # report
    lines = ["# Conformal P90 Report\n", "Conformalized quantile regression for P90 travel time.\n",
             "| Variant | n_train | n_cal | n_test | 未校準覆蓋率 | 校準後覆蓋率 | P50 MAE | 平均區間寬度 | Pinball |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['n_train']} | {r['n_cal']} | {r['n_test']} | "
                     f"{r['p90_cov_uncal']:.4f} | {r['p90_cov_cal']:.4f} | {r['p50_mae']:.4f} | "
                     f"{r['mean_width']:.4f} | {r['pinball_cal']:.4f} |")
    lines.append(f"\n校準調整量 Q (alpha=0.1): {Q:.4f} 分鐘")
    (OUT / "conformal_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Q={Q:.4f}")


if __name__ == "__main__":
    main()
