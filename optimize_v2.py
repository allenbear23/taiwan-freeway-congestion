# -*- coding: utf-8 -*-
"""第二版最佳化管線：更多原因變數 + 超參數搜尋 + 消融 + 最終模型。

輸出
----
outputs/optimized/
  ablation_metrics.csv, tuning_results.csv, final_metrics.csv
  predictions_2025_v2.csv, feature_importance_v2.csv, summary.json
  optimization_report.md (由 make_report_v2.py 產生)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, recall_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config  # noqa: E402
from src import features_v2 as f2  # noqa: E402

OUT = Path("outputs/optimized")
OUT.mkdir(parents=True, exist_ok=True)

CLASS_LABELS = [0, 1, 2, 3]
QUANTILES = (0.5, 0.9)

A_BASE = ["hist_mean_speed", "hist_mean_level", "hist_severe_rate"]
B_TIME = ["slot_sin", "slot_cos", "hour_sin", "hour_cos", "weekday", "is_weekend",
          "event_day_index", "is_holiday_period"]
C_EXTRA = ["leave_leverage", "makeup_week_flag", "event_total_days", "days_to_event_end",
           "min_to_hov_release", "min_to_free_toll_end",
           "tpe_precip_d1", "precip_scissors_d1", "temp_diff_d1",
           "ylp_precip_prev_weekend", "hist_mean_heavy_share", "search_anxiety_d1"]
BASE_C = A_BASE + B_TIME + ["ylp_precip_d1"] + C_EXTRA

WX = ["cor_precip_sum_d1", "cor_precip_max_d1", "cor_rain_hours_d1", "cor_humidity_mean_d1",
      "cor_wind_max_d1", "cor_visibility_min_d1", "cor_temp_mean_d1", "cor_cloud_mean_d1",
      "cor_precip_d2", "cor_precip_3d", "cor_precip_change",
      "precip_scissors_tpe_ylp_d1", "temp_diff_tpe_ylp_d1", "humidity_diff_tpe_ylp_d1",
      "precip_scissors_tpe_hsc_d1", "precip_scissors_ylp_sua_d1", "tpe_temp_anomaly_d1",
      "tpe_precip_sum_d1", "tpe_precip_max_d1", "tpe_rain_hours_d1", "tpe_humidity_mean_d1",
      "tpe_wind_max_d1", "tpe_visibility_min_d1",
      "ylp_precip_sum_d1", "ylp_precip_max_d1", "ylp_rain_hours_d1", "ylp_humidity_mean_d1",
      "ylp_wind_max_d1", "ylp_visibility_min_d1",
      "hsc_precip_sum_d1", "hsc_precip_max_d1", "hsc_rain_hours_d1", "hsc_humidity_mean_d1",
      "hsc_wind_max_d1", "hsc_visibility_min_d1",
      "sua_precip_sum_d1", "sua_precip_max_d1", "sua_rain_hours_d1", "sua_wind_max_d1",
      "sua_visibility_min_d1", "tpe_rain_streak_d1", "ylp_rain_streak_d1", "hsc_rain_streak_d1"]
CAL = ["event_code", "days_to_event_start", "days_since_event_end", "is_window_start",
       "is_window_end", "is_departure_window", "is_return_window", "holiday_progress",
       "is_long_weekend", "is_school_break", "school_break_progress", "is_friday",
       "is_sunday", "is_monday", "is_month_start", "is_month_end", "is_payday",
       "day_of_year_sin", "day_of_year_cos", "month", "week_of_year", "is_day_off",
       "yi_marriage", "yi_ritual", "yi_travel", "is_summer_break", "is_winter_break",
       "departure_x_south", "return_x_north",
       "ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋", "ev_國慶"]
SPATIAL = ["hist_sec_speed_min", "hist_sec_speed_std", "hist_sec_slow_share",
           "hist_sec_gradient", "hist_sec_bottleneck_pos", "hist_sec_volume_cv",
           "hist_mean_volume", "hist_p90_volume", "hist_mean_travel", "hist_p90_travel"]
TRENDS = ["search_anxiety_roll7_d1", "search_anxiety_delta_d1", "trend_weather_d1",
          "trend_hov_d1", "trend_tunnel_d1", "trend_freeway5_d1", "trend_jam_d1",
          "trend_freeway_d1", "trend_return_d1", "trend_trip_d1",
          "trend_extra_mean_d1", "trend_extra_delta_d1"]
STRUCT = ["cor_N1_SB", "cor_N5_NB", "cor_N5_SB", "n_sections"]

FEATURE_SETS = {
    "C": BASE_C,
    "C+WX": BASE_C + WX,
    "C+CAL": BASE_C + CAL,
    "C+SP": BASE_C + SPATIAL,
    "C+TR": BASE_C + TRENDS,
    "C+STRUCT": BASE_C + STRUCT,
    "V2": BASE_C + WX + CAL + SPATIAL + TRENDS + STRUCT,
}

DEFAULT_PARAMS = {
    "objective": "multiclass", "num_class": 4, "n_estimators": 400,
    "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
    "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.8,
    "reg_lambda": 1.0, "random_state": config.RANDOM_STATE, "n_jobs": -1, "verbose": -1,
}
REG_BASE = {
    "objective": "quantile", "n_estimators": 400, "learning_rate": 0.05,
    "num_leaves": 31, "min_child_samples": 20, "subsample": 0.9, "subsample_freq": 1,
    "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": config.RANDOM_STATE,
    "n_jobs": -1, "verbose": -1,
}


def load_split(tag: str):
    tr = pd.read_parquet(Path("data/processed") / f"v2_train_{tag}.parquet")
    te = pd.read_parquet(Path("data/processed") / f"v2_test_{tag}.parquet")
    tr["date"] = pd.to_datetime(tr["date"])
    te["date"] = pd.to_datetime(te["date"])
    return tr, te


def select_features(train: pd.DataFrame, test: pd.DataFrame, candidates: list[str]) -> list[str]:
    out = []
    for f in candidates:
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


def _proba_to_matrix(proba, classes):
    mat = np.zeros((len(proba), len(CLASS_LABELS)), dtype=float)
    for i, cls in enumerate(classes):
        mat[:, int(cls)] = proba[:, i]
    return mat


def fit_predict_lgb(train, test, features, params, reg_params, class_weight=None,
                    n_estimators=None):
    Xtr = train[features].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = test[features].apply(pd.to_numeric, errors="coerce").astype("float32")
    y_cls_tr = train["congestion_level"].astype(int)
    y_cls_te = test["congestion_level"].astype(int)
    y_reg_tr = train["travel_time_min"].astype(float)
    y_reg_te = test["travel_time_min"].astype(float)

    clf_params = dict(params)
    if n_estimators is not None:
        clf_params["n_estimators"] = int(n_estimators)
    clf = lgb.LGBMClassifier(**clf_params, class_weight=class_weight)
    clf.fit(Xtr, y_cls_tr)
    proba = _proba_to_matrix(clf.predict_proba(Xte), clf.classes_)
    pred = proba.argmax(axis=1)

    reg_params = dict(reg_params)
    if n_estimators is not None:
        reg_params["n_estimators"] = int(n_estimators)
    p50 = None
    p90 = None
    for alpha in QUANTILES:
        rp = dict(reg_params, alpha=alpha)
        reg = lgb.LGBMRegressor(**rp)
        reg.fit(Xtr, y_reg_tr)
        pred_q = np.asarray(reg.predict(Xte), dtype=float)
        if alpha == 0.5:
            p50 = pred_q
        else:
            p90 = pred_q
    p90 = np.maximum(p90, p50)
    return {
        "proba": proba, "pred": pred, "p50": p50, "p90": p90,
        "clf": clf, "Xtr": Xtr, "Xte": Xte,
        "y_cls_tr": y_cls_tr, "y_cls_te": y_cls_te,
        "y_reg_tr": y_reg_tr, "y_reg_te": y_reg_te,
    }


def compute_metrics(y_true_cls, proba, pred, y_reg, p50, p90):
    one_hot = np.eye(len(CLASS_LABELS), dtype=float)[y_true_cls]
    # ECE (top-1)
    conf = proba.max(axis=1)
    correct = (pred == y_true_cls).astype(float)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    n = len(y_true_cls)
    for i in range(len(bins) - 1):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.sum() == 0:
            continue
        ece += mask.sum() / n * abs(correct[mask].mean() - conf[mask].mean())
    alpha = 0.9
    err = y_reg - p90
    pinball = float(np.mean(np.where(err >= 0, alpha * err, (alpha - 1) * err)))
    return {
        "macro_f1": float(f1_score(y_true_cls, pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "severe_recall": float(recall_score(y_true_cls >= 2, pred >= 2, zero_division=0)),
        "severe_precision": 0.0,
        "log_loss": float(log_loss(y_true_cls, proba, labels=CLASS_LABELS)),
        "brier": float(np.mean(np.sum((proba - one_hot) ** 2, axis=1))),
        "p50_mae": float(np.mean(np.abs(y_reg - p50))),
        "p90_coverage": float(np.mean(y_reg <= p90)),
        "ordinal_mae": float(np.mean(np.abs(pred - y_true_cls))),
        "ece": float(ece),
        "p90_pinball": float(pinball),
    }


def fix_severe_precision(metrics, y_true_cls, pred):
    from sklearn.metrics import precision_score
    metrics["severe_precision"] = float(precision_score(y_true_cls >= 2, pred >= 2, zero_division=0))
    return metrics


def per_corridor_metrics(test, y_true_cls, pred, y_reg, p50):
    rows = []
    for cor in sorted(test["corridor_id"].unique()):
        m = test["corridor_id"].to_numpy() == cor
        rows.append({
            "corridor_id": cor,
            "n": int(m.sum()),
            "macro_f1": float(f1_score(y_true_cls[m], pred[m], labels=CLASS_LABELS, average="macro", zero_division=0)),
            "severe_recall": float(recall_score(y_true_cls[m] >= 2, pred[m] >= 2, zero_division=0)),
            "p50_mae": float(np.mean(np.abs(y_reg[m] - p50[m]))),
        })
    return rows


def run_ablation(train, test, features, params, reg_params, cw=None, tag=""):
    feats = select_features(train, test, features)
    if len(feats) == 0:
        return None, None, feats
    res = fit_predict_lgb(train, test, feats, params, reg_params, class_weight=cw)
    m = compute_metrics(test["congestion_level"].to_numpy(dtype=int), res["proba"], res["pred"],
                        test["travel_time_min"].to_numpy(dtype=float), res["p50"], res["p90"])
    m = fix_severe_precision(m, test["congestion_level"].to_numpy(dtype=int), res["pred"])
    return m, res, feats


def tune_hyperparams(train, val, feature_set, n_trials=20):
    features = select_features(train, val, feature_set)
    Xtr = train[features].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xval = val[features].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = train["congestion_level"].astype(int)
    yval = val["congestion_level"].astype(int)
    yreg_tr = train["travel_time_min"].astype(float)
    yreg_val = val["travel_time_min"].astype(float)

    rng = np.random.default_rng(config.RANDOM_STATE)
    trials = []
    best = None
    for i in range(n_trials):
        params = {
            "objective": "multiclass", "num_class": 4, "n_estimators": 1000,
            "learning_rate": float(rng.choice([0.03, 0.05, 0.08])),
            "num_leaves": int(rng.choice([15, 31, 63])),
            "min_child_samples": int(rng.choice([20, 40, 60])),
            "subsample": float(rng.choice([0.8, 0.9, 1.0])),
            "subsample_freq": 1,
            "colsample_bytree": float(rng.choice([0.6, 0.8, 1.0])),
            "reg_lambda": float(rng.choice([0.5, 1.0, 5.0])),
            "random_state": config.RANDOM_STATE, "n_jobs": -1, "verbose": -1,
        }
        cw_mode = rng.choice(["none", "balanced", "severe"])
        if cw_mode == "none":
            cw = None
        elif cw_mode == "balanced":
            cw_arr = compute_class_weight("balanced", classes=np.arange(4), y=ytr.to_numpy())
            cw = {i: float(w) for i, w in enumerate(cw_arr)}
        else:
            cw = {0: 1.0, 1: 1.2, 2: 1.5, 3: 2.0}

        clf = lgb.LGBMClassifier(**params, class_weight=cw)
        clf.fit(Xtr, ytr, eval_set=[(Xval, yval)], eval_metric="multi_logloss",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        proba = _proba_to_matrix(clf.predict_proba(Xval), clf.classes_)
        pred = proba.argmax(axis=1)
        m = {
            "macro_f1": float(f1_score(yval, pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
            "severe_recall": float(recall_score(yval >= 2, pred >= 2, zero_division=0)),
            "log_loss": float(log_loss(yval, proba, labels=CLASS_LABELS)),
        }
        score = 0.4 * m["macro_f1"] + 0.3 * m["severe_recall"] + 0.2 * (1 - min(m["log_loss"], 1.5) / 1.5)
        trials.append({
            "trial": i, "score": score, "best_iteration": int(clf.best_iteration_ or params["n_estimators"]),
            "cw_mode": cw_mode, **params, **m,
        })
        if best is None or score > best["score"]:
            best = {"params": params, "cw": cw, "score": score,
                    "best_iteration": int(clf.best_iteration_ or params["n_estimators"]),
                    "cw_mode": cw_mode, "metrics": m}
        print(f"  trial {i+1}/{n_trials}: score={score:.4f} "
              f"macro_f1={m['macro_f1']:.4f} severe_recall={m['severe_recall']:.4f} "
              f"log_loss={m['log_loss']:.4f} best_iter={clf.best_iteration_}")
    pd.DataFrame(trials).to_csv(OUT / "tuning_results.csv", index=False, encoding="utf-8-sig")
    return best, features


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["prepare", "ablation", "tune", "final", "all"])
    args = parser.parse_args(argv)

    t0 = time.perf_counter()

    if args.stage in ("prepare", "all"):
        # splits already prepared by prepare_v2_splits.py; verify.
        for tag in ("2024", "2025"):
            p = Path("data/processed") / f"v2_train_{tag}.parquet"
            if not p.exists():
                raise FileNotFoundError(f"缺少 {p}，先跑 prepare_v2_splits.py")
        print("splits OK")

    # ---- Ablation ----
    ablation_rows = []
    if args.stage in ("ablation", "all"):
        for tag in ("2025", "2024"):
            tr, te = load_split(tag)
            train_years = "2023" if tag == "2024" else "2023-2024"
            test_years = "2024" if tag == "2024" else "2025"
            for name, feats in FEATURE_SETS.items():
                print(f"[ablation {tag}] {name} ...")
                m, res, sel = run_ablation(tr, te, feats, DEFAULT_PARAMS, REG_BASE, cw=None, tag=name)
                if m is None:
                    print(f"  skipped (no usable features)")
                    continue
                row = {"fold": tag, "feature_set": name, "n_features": len(sel)}
                row.update(m)
                ablation_rows.append(row)
                print(f"  macro_f1={m['macro_f1']:.4f} severe_recall={m['severe_recall']:.4f} "
                      f"p50_mae={m['p50_mae']:.4f} p90_cov={m['p90_coverage']:.4f}")
        pd.DataFrame(ablation_rows).to_csv(OUT / "ablation_metrics.csv", index=False, encoding="utf-8-sig")
        print(f"ablation 完成 ({time.perf_counter()-t0:.1f}s)")

    # ---- Tuning ----
    best = None
    if args.stage in ("tune", "all"):
        tr, va = load_split("2024")
        print("[tune] 2023 train / 2024 val, 20 trials ...")
        best, feats = tune_hyperparams(tr, va, FEATURE_SETS["V2"], n_trials=20)
        print(f"best score={best['score']:.4f} best_iter={best['best_iteration']}")
        # save best params
        (OUT / "best_params.json").write_text(json.dumps({
            "params": best["params"], "cw_mode": best["cw_mode"],
            "best_iteration": best["best_iteration"], "score": best["score"],
            "n_features": len(feats),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Final ----
    final_rows = []
    if args.stage in ("final", "all"):
        # load best params if available
        bp_path = OUT / "best_params.json"
        if bp_path.exists():
            bp = json.loads(bp_path.read_text(encoding="utf-8"))
            best_params = bp["params"]
            best_iter = bp["best_iteration"]
            cw_mode = bp["cw_mode"]
            if cw_mode == "none":
                cw = None
            elif cw_mode == "balanced":
                tr_tmp, _ = load_split("2025")
                ytr = tr_tmp["congestion_level"].astype(int)
                cw_arr = compute_class_weight("balanced", classes=np.arange(4), y=ytr.to_numpy())
                cw = {i: float(w) for i, w in enumerate(cw_arr)}
            else:
                cw = {0: 1.0, 1: 1.2, 2: 1.5, 3: 2.0}
        else:
            best_params = dict(DEFAULT_PARAMS, n_estimators=400)
            best_iter = 400
            cw = None

        # baseline C with default params (for direct comparison)
        tr25, te25 = load_split("2025")
        m_c, res_c, feats_c = run_ablation(tr25, te25, BASE_C, DEFAULT_PARAMS, REG_BASE, cw=None)
        final_rows.append({"model": "C (original)", **m_c})

        # v2 with tuned params
        feats_v2 = select_features(tr25, te25, FEATURE_SETS["V2"])
        res_v2 = fit_predict_lgb(tr25, te25, feats_v2, best_params, REG_BASE, class_weight=cw,
                                n_estimators=best_iter)
        m_v2 = compute_metrics(te25["congestion_level"].to_numpy(dtype=int), res_v2["proba"],
                              res_v2["pred"], te25["travel_time_min"].to_numpy(dtype=float),
                              res_v2["p50"], res_v2["p90"])
        m_v2 = fix_severe_precision(m_v2, te25["congestion_level"].to_numpy(dtype=int), res_v2["pred"])
        final_rows.append({"model": "V2 (tuned)", **m_v2})
        print(f"[final 2025] V2 macro_f1={m_v2['macro_f1']:.4f} severe_recall={m_v2['severe_recall']:.4f} "
              f"p50_mae={m_v2['p50_mae']:.4f} p90_cov={m_v2['p90_coverage']:.4f}")

        # predictions
        base_pred = pd.DataFrame({
            "date": te25["date"].dt.strftime("%Y-%m-%d"),
            "corridor_id": te25["corridor_id"],
            "time_slot_15m": te25["time_slot_15m"],
            "y_true_class": te25["congestion_level"].astype(int).to_numpy(),
        })
        out_pred = base_pred.copy()
        out_pred["y_pred_class"] = res_v2["pred"]
        out_pred["p50"] = res_v2["p50"]
        out_pred["p90"] = res_v2["p90"]
        for cls in CLASS_LABELS:
            out_pred[f"prob_class_{cls}"] = res_v2["proba"][:, cls]
        out_pred.to_csv(OUT / "predictions_2025_v2.csv", index=False, encoding="utf-8-sig")

        # feature importance
        imp = []
        for task_name, booster in [("classification", res_v2["clf"].booster_),
                                    ("regression_p50", None), ("regression_p90", None)]:
            pass
        # classification importance
        gains = res_v2["clf"].booster_.feature_importance(importance_type="gain")
        for feat, g in zip(res_v2["clf"].booster_.feature_name(), gains):
            imp.append({"model": "V2", "task": "classification", "feature": feat, "gain": float(g)})
        pd.DataFrame(imp).sort_values(["task", "gain"], ascending=[True, False]).to_csv(
            OUT / "feature_importance_v2.csv", index=False, encoding="utf-8-sig")

        # walk-forward 2024 for V2
        tr24, te24 = load_split("2024")
        feats24 = select_features(tr24, te24, FEATURE_SETS["V2"])
        res24 = fit_predict_lgb(tr24, te24, feats24, best_params, REG_BASE, class_weight=cw,
                                n_estimators=best_iter)
        m24 = compute_metrics(te24["congestion_level"].to_numpy(dtype=int), res24["proba"],
                              res24["pred"], te24["travel_time_min"].to_numpy(dtype=float),
                              res24["p50"], res24["p90"])
        m24 = fix_severe_precision(m24, te24["congestion_level"].to_numpy(dtype=int), res24["pred"])
        final_rows.append({"model": "V2 (tuned, 2024 fold)", **m24})
        print(f"[final 2024] V2 macro_f1={m24['macro_f1']:.4f} severe_recall={m24['severe_recall']:.4f} "
              f"p50_mae={m24['p50_mae']:.4f} p90_cov={m24['p90_coverage']:.4f}")

        # per-corridor
        pc = per_corridor_metrics(te25, te25["congestion_level"].to_numpy(dtype=int),
                                  res_v2["pred"], te25["travel_time_min"].to_numpy(dtype=float),
                                  res_v2["p50"])
        pd.DataFrame(pc).to_csv(OUT / "per_corridor_v2.csv", index=False, encoding="utf-8-sig")

        pd.DataFrame(final_rows).to_csv(OUT / "final_metrics.csv", index=False, encoding="utf-8-sig")

        summary = {
            "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "n_features_v2": len(feats_v2),
            "best_params": best_params if "best_params" in locals() else None,
            "best_iteration": best_iter,
            "ablation_file": "ablation_metrics.csv",
            "final_metrics_file": "final_metrics.csv",
            "predictions_file": "predictions_2025_v2.csv",
            "feature_importance_file": "feature_importance_v2.csv",
        }
        (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                          encoding="utf-8")

    print(f"完成，總計 {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
