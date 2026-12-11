# -*- coding: utf-8 -*-
"""Nowcast evaluation: short-horizon congestion prediction using same-day traffic lags."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import optimize_v2 as ov2  # noqa: E402

OUT = Path("outputs/optimized/nowcast")
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 2, 4]  # 15/30/60 min
CLASS_LABELS = [0, 1, 2, 3]

CLF_PARAMS = {
    "objective": "multiclass", "num_class": 4, "n_estimators": 400,
    "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
    "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.8,
    "reg_lambda": 1.0, "random_state": 42, "n_jobs": 8, "verbose": -1,
}
REG_PARAMS = {
    "objective": "quantile", "n_estimators": 400, "learning_rate": 0.05,
    "num_leaves": 31, "min_child_samples": 20, "subsample": 0.9, "subsample_freq": 1,
    "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": 42, "n_jobs": 8, "verbose": -1,
}


def load_lags():
    df = pd.read_parquet(Path("data/processed") / "features_v2_lags.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


def lag_feature_cols(df):
    base = ov2.BASE_C + ov2.WX + ov2.CAL + ov2.SPATIAL + ov2.TRENDS + ov2.STRUCT
    lag_like = [c for c in df.columns if c.startswith(("lag_", "roll_", "diff_", "prev_day_", "prev_week_"))]
    now_like = ["speed_now", "volume_now", "heavy_now", "travel_now", "level_now"]
    now_like = [c for c in now_like if c in df.columns]
    return list(dict.fromkeys(base + lag_like + now_like))


def build_horizon(df, H):
    frames = []
    for _, sub in df.groupby(["corridor_id", "date"], sort=False):
        sub = sub.sort_values("time_slot_15m").reset_index(drop=True)
        n = len(sub)
        if n <= H:
            continue
        feat = sub.iloc[:-H].copy().reset_index(drop=True)
        tgt = sub.iloc[H:].reset_index(drop=True)
        feat["congestion_level"] = tgt["congestion_level"].to_numpy()
        feat["travel_time_min"] = tgt["travel_time_min"].to_numpy()
        feat["target_slot"] = tgt["time_slot_15m"].to_numpy()
        frames.append(feat)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out


def main():
    t0 = time.perf_counter()
    df = load_lags()
    candidates = lag_feature_cols(df)

    rows = []
    pred_h4 = None

    for H in HORIZONS:
        print(f"[H={H}] building horizon dataset ...")
        data = build_horizon(df, H)
        train = data[data["date"].dt.year.isin([2023, 2024])].reset_index(drop=True)
        test = data[data["date"].dt.year == 2025].reset_index(drop=True)
        print(f"  n_train={len(train)} n_test={len(test)}")

        feats = ov2.select_features(train, test, candidates)
        print(f"  n_features={len(feats)}")

        res = ov2.fit_predict_lgb(train, test, feats, CLF_PARAMS, REG_PARAMS, class_weight=None)
        m = ov2.compute_metrics(
            test["congestion_level"].to_numpy(dtype=int), res["proba"], res["pred"],
            test["travel_time_min"].to_numpy(dtype=float), res["p50"], res["p90"])
        m = ov2.fix_severe_precision(m, test["congestion_level"].to_numpy(dtype=int), res["pred"])

        row = {
            "horizon": H,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "macro_f1": m["macro_f1"],
            "severe_recall": m["severe_recall"],
            "log_loss": m["log_loss"],
            "brier": m["brier"],
            "p50_mae": m["p50_mae"],
            "p90_coverage": m["p90_coverage"],
            "ordinal_mae": m["ordinal_mae"],
            "p90_pinball": m["p90_pinball"],
        }
        rows.append(row)
        print(f"  macro_f1={m['macro_f1']:.4f} severe_recall={m['severe_recall']:.4f} "
              f"log_loss={m['log_loss']:.4f} brier={m['brier']:.4f} p50_mae={m['p50_mae']:.4f} "
              f"p90_cov={m['p90_coverage']:.4f} ord_mae={m['ordinal_mae']:.4f} pinball={m['p90_pinball']:.4f}")

        if H == 4:
            base_pred = pd.DataFrame({
                "date": test["date"].dt.strftime("%Y-%m-%d"),
                "corridor_id": test["corridor_id"].to_numpy(),
                "time_slot_15m": test["time_slot_15m"].to_numpy(),
                "target_slot": test["target_slot"].to_numpy(),
                "y_true_class": test["congestion_level"].astype(int).to_numpy(),
            })
            out_pred = base_pred.copy()
            out_pred["y_pred_class"] = res["pred"]
            out_pred["p50"] = res["p50"]
            out_pred["p90"] = res["p90"]
            for cls in CLASS_LABELS:
                out_pred[f"prob_class_{cls}"] = res["proba"][:, cls]
            out_pred.to_csv(OUT / "predictions_nowcast_h4.csv", index=False, encoding="utf-8-sig")
            pred_h4 = out_pred

    metrics_df = pd.DataFrame(rows, columns=["horizon", "n_train", "n_test", "macro_f1", "severe_recall",
                                            "log_loss", "brier", "p50_mae", "p90_coverage",
                                            "ordinal_mae", "p90_pinball"])
    metrics_df.to_csv(OUT / "nowcast_metrics.csv", index=False, encoding="utf-8-sig")

    # report
    lines = ["# Nowcast Evaluation Report", "", "Short-horizon congestion prediction using same-day traffic lags.", ""]
    lines.append("| horizon (slots) | n_train | n_test | macro_f1 | severe_recall | log_loss | brier | p50_mae | p90_coverage | ordinal_mae | p90_pinball |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['horizon']} ({r['horizon']*15}min) | {r['n_train']} | {r['n_test']} | "
                     f"{r['macro_f1']:.4f} | {r['severe_recall']:.4f} | {r['log_loss']:.4f} | "
                     f"{r['brier']:.4f} | {r['p50_mae']:.4f} | {r['p90_coverage']:.4f} | "
                     f"{r['ordinal_mae']:.4f} | {r['p90_pinball']:.4f} |")
    lines.append("")
    lines.append(f"Elapsed: {time.perf_counter()-t0:.1f}s")
    (OUT / "nowcast_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n=== NOWCAST METRICS ===")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
