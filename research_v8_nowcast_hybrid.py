"""
V8: D-1 + D-0 Nowcast Residual Hybrid System
--------------------------------------------
Builds and validates a strictly causal, leak-free Nowcast residual correction layer
on top of the V7 Grand Ensemble across all 6 corridors (N1_NB, N1_SB, N3_NB, N3_SB, N5_NB, N5_SB).

Horizons evaluated:
  - D-1   : V7 Grand Ensemble baseline (no same-day observations)
  - H-2h  : 2 hours before departure (lag >= 8 fifteen-minute slots)
  - H-1h  : 1 hour before departure  (lag >= 4 fifteen-minute slots)
  - H-30m : 30 minutes before departure (lag >= 2 fifteen-minute slots)

Strict anti-leakage protocol:
  1. Predicting target slot t on date d at horizon k ONLY uses observed values at
     slot <= t - k on the SAME date d. When t - k < 0, residual correction is strictly 0
     (exact fallback to D-1 prediction).
  2. All residual regression models (Ridge + LightGBM), classification models
     (LogisticRegression + LightGBM), blend weights, and conformal P90 quantiles are
     fit and tuned strictly on 2025 validation data (date-grouped 5-fold CV).
  3. Final evaluation is strictly out-of-sample on 2026 holdout (`predictions_2026_v7_grand.csv`).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/Users/allen/highwaypredict")
OUT_DIR = ROOT / "outputs" / "final_report" / "v8_nowcast"
FIG_PATH = ROOT / "outputs" / "final_report" / "figures" / "fig8_nowcast_cny_fix.png"

CORRIDORS = ["N1_NB", "N1_SB", "N3_NB", "N3_SB", "N5_NB", "N5_SB"]
HOLIDAYS = ["春節", "228", "清明", "端午", "中秋"]
HORIZONS = [
    ("H-2h", 8),
    ("H-1h", 4),
    ("H-30m", 2),
]


def load_2025_base() -> pd.DataFrame:
    """Load 2025 V7 base predictions (50/50 ensemble of V7 Specialist + V7 HPO)."""
    sp = pd.read_csv(ROOT / "outputs" / "final_report" / "v7_specialist" / "predictions_2025.csv")
    hpo = pd.read_csv(ROOT / "outputs" / "final_report" / "v7_hpo" / "predictions_2025.csv")

    key = ["date", "corridor_id", "time_slot_15m"]
    m = sp[
        key
        + [
            "is_holiday_period",
            "y_true_class",
            "y_true_tt",
            "p50",
            "p90",
            "prob_c0",
            "prob_c1",
            "prob_c2",
            "prob_c3",
        ]
    ].merge(
        hpo[
            key
            + [
                "p50_v7",
                "p90_v7",
                "prob_v7_c0",
                "prob_v7_c1",
                "prob_v7_c2",
                "prob_v7_c3",
            ]
        ],
        on=key,
        how="inner",
    )
    m["p50_d1"] = 0.5 * (m["p50"] + m["p50_v7"])
    m["p90_d1"] = 0.5 * (m["p90"] + m["p90_v7"])
    for c in range(4):
        m[f"prob_d1_c{c}"] = 0.5 * (m[f"prob_c{c}"] + m[f"prob_v7_c{c}"])
    probs = m[[f"prob_d1_c{c}" for c in range(4)]].values
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    for c in range(4):
        m[f"prob_d1_c{c}"] = probs[:, c]
    m["pred_d1_cls"] = np.argmax(probs, axis=1)

    keep = key + [
        "is_holiday_period",
        "y_true_class",
        "y_true_tt",
        "pred_d1_cls",
        "p50_d1",
        "p90_d1",
        "prob_d1_c0",
        "prob_d1_c1",
        "prob_d1_c2",
        "prob_d1_c3",
    ]
    return m[keep].sort_values(["corridor_id", "date", "time_slot_15m"]).reset_index(drop=True)


def load_2026_base() -> pd.DataFrame:
    """Load 2026 V7 Grand Ensemble predictions."""
    df = pd.read_csv(ROOT / "outputs" / "final_report" / "predictions_2026_v7_grand.csv")
    df = df.rename(
        columns={
            "pred_v7_cls": "pred_d1_cls",
            "p50_v7": "p50_d1",
            "p90_v7": "p90_d1",
            "prob_v7_c0": "prob_d1_c0",
            "prob_v7_c1": "prob_d1_c1",
            "prob_v7_c2": "prob_d1_c2",
            "prob_v7_c3": "prob_d1_c3",
        }
    )
    return df.sort_values(["corridor_id", "date", "time_slot_15m"]).reset_index(drop=True)


def build_causal_features(df: pd.DataFrame, lag_k: int) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build strictly causal, distribution-shift-robust residual features for horizon `lag_k`.
    Every observed feature at target slot `t` uses ONLY slots `<= t - lag_k` on the SAME date & corridor.
    """
    out = df.sort_values(["corridor_id", "date", "time_slot_15m"]).reset_index(drop=True).copy()

    exp_cls_d1 = (
        1.0 * out["prob_d1_c1"]
        + 2.0 * out["prob_d1_c2"]
        + 3.0 * out["prob_d1_c3"]
    )
    out["_exp_cls_d1"] = exp_cls_d1
    out["_r_raw"] = out["y_true_tt"] - out["p50_d1"]
    out["_rel_r_raw"] = out["_r_raw"] / np.clip(out["p50_d1"], 1.0, None)
    out["_cls_r_raw"] = out["y_true_class"] - out["_exp_cls_d1"]

    grp_cols = ["corridor_id", "date"]
    g = out.groupby(grp_cols, sort=False)

    # Rolling / EWM computed at observation time `t_obs`, then shifted by `lag_k`
    out["_r_roll2"] = g["_r_raw"].transform(lambda s: s.rolling(2, min_periods=1).mean())
    out["_r_roll4"] = g["_r_raw"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    out["_r_roll4_std"] = g["_r_raw"].transform(lambda s: s.rolling(4, min_periods=1).std().fillna(0.0))
    out["_r_roll8"] = g["_r_raw"].transform(lambda s: s.rolling(8, min_periods=1).mean())
    out["_r_ewm4"] = g["_r_raw"].transform(lambda s: s.ewm(span=4, adjust=False).mean())
    out["_rel_r_roll4"] = g["_rel_r_raw"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    out["_cls_roll4_mean"] = g["y_true_class"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    out["_cls_roll4_max"] = g["y_true_class"].transform(lambda s: s.rolling(4, min_periods=1).max())
    out["_cls_r_roll4"] = g["_cls_r_raw"].transform(lambda s: s.rolling(4, min_periods=1).mean())

    g2 = out.groupby(grp_cols, sort=False)

    r_lag0 = g2["_r_raw"].shift(lag_k)
    r_lag1 = g2["_r_raw"].shift(lag_k + 1).fillna(r_lag0)
    r_lag2 = g2["_r_raw"].shift(lag_k + 2).fillna(r_lag1)
    r_lag4 = g2["_r_raw"].shift(lag_k + 4).fillna(r_lag2)

    y_obs = g2["y_true_tt"].shift(lag_k)
    y_obs_lag2 = g2["y_true_tt"].shift(lag_k + 2).fillna(y_obs)
    y_obs_lag4 = g2["y_true_tt"].shift(lag_k + 4).fillna(y_obs_lag2)

    p50_obs = g2["p50_d1"].shift(lag_k)
    exp_cls_obs = g2["_exp_cls_d1"].shift(lag_k)

    cls_obs = g2["y_true_class"].shift(lag_k)
    cls_obs_lag2 = g2["y_true_class"].shift(lag_k + 2).fillna(cls_obs)
    cls_obs_lag4 = g2["y_true_class"].shift(lag_k + 4).fillna(cls_obs_lag2)
    cls_r_obs = g2["_cls_r_raw"].shift(lag_k)

    feats = pd.DataFrame(index=out.index)
    feats["has_obs"] = (out["time_slot_15m"] >= lag_k).astype(int)

    # Purely relative / residual / trend features (robust to year-over-year level & width shifts)
    feats["r_lag0"] = r_lag0
    feats["r_lag1"] = r_lag1
    feats["r_lag2"] = r_lag2
    feats["r_lag4"] = r_lag4
    feats["r_roll2"] = g2["_r_roll2"].shift(lag_k)
    feats["r_roll4"] = g2["_r_roll4"].shift(lag_k)
    feats["r_roll4_std"] = g2["_r_roll4_std"].shift(lag_k)
    feats["r_roll8"] = g2["_r_roll8"].shift(lag_k)
    feats["r_ewm4"] = g2["_r_ewm4"].shift(lag_k)
    feats["r_trend_1"] = r_lag0 - r_lag1
    feats["r_trend_2"] = r_lag0 - r_lag2
    feats["r_trend_4"] = r_lag0 - r_lag4
    feats["rel_r_lag0"] = g2["_rel_r_raw"].shift(lag_k)
    feats["rel_r_roll4"] = g2["_rel_r_roll4"].shift(lag_k)
    feats["rel_r_proj"] = feats["rel_r_lag0"] * out["p50_d1"]

    # Local trajectory (differences only, no raw level drift)
    feats["y_trend_2"] = y_obs - y_obs_lag2
    feats["y_trend_4"] = y_obs - y_obs_lag4
    feats["d1_delta"] = out["p50_d1"] - p50_obs
    feats["d1_ratio"] = out["p50_d1"] / np.clip(p50_obs, 1.0, None)

    # Observed congestion level & expected class trajectory
    feats["cls_obs"] = cls_obs
    feats["cls_obs_lag2"] = cls_obs_lag2
    feats["cls_obs_lag4"] = cls_obs_lag4
    feats["cls_obs_roll4_mean"] = g2["_cls_roll4_mean"].shift(lag_k)
    feats["cls_obs_roll4_max"] = g2["_cls_roll4_max"].shift(lag_k)
    feats["cls_r_obs"] = cls_r_obs
    feats["cls_r_roll4"] = g2["_cls_r_roll4"].shift(lag_k)
    feats["d1_exp_cls_target"] = out["_exp_cls_d1"]
    feats["d1_exp_cls_delta"] = out["_exp_cls_d1"] - exp_cls_obs

    # Time-of-day & holiday indicator
    feats["time_slot_15m"] = out["time_slot_15m"].astype(float)
    angle = 2.0 * np.pi * out["time_slot_15m"].values / 96.0
    feats["sin_tod"] = np.sin(angle)
    feats["cos_tod"] = np.cos(angle)
    feats["is_holiday_period"] = out["is_holiday_period"].astype(float)

    feat_cols = [c for c in feats.columns if c != "has_obs"]
    feats[feat_cols] = feats[feat_cols].fillna(0.0)

    out = out.drop(
        columns=[
            "_exp_cls_d1",
            "_r_raw",
            "_rel_r_raw",
            "_cls_r_raw",
            "_r_roll2",
            "_r_roll4",
            "_r_roll4_std",
            "_r_roll8",
            "_r_ewm4",
            "_rel_r_roll4",
            "_cls_roll4_mean",
            "_cls_roll4_max",
            "_cls_r_roll4",
        ]
    )
    for col in feats.columns:
        out[col] = feats[col].values
    return out, feat_cols


def verify_anti_leakage(df_sample: pd.DataFrame, lag_k: int) -> None:
    """
    Unit test verifying strict causality:
    Perturbing y_true_tt and y_true_class at slot s > t - lag_k MUST produce
    bit-for-bit identical features at slot t.
    """
    sub = df_sample[
        (df_sample["corridor_id"] == "N5_NB")
        & (df_sample["date"] == df_sample["date"].iloc[0])
    ].copy()
    f1, feat_cols = build_causal_features(sub, lag_k)

    t_test = 40 + lag_k - 1
    sub_pert = sub.copy()
    mask_future = sub_pert["time_slot_15m"] >= 40
    sub_pert.loc[mask_future, "y_true_tt"] += 999.0
    sub_pert.loc[mask_future, "y_true_class"] = 3
    f2, _ = build_causal_features(sub_pert, lag_k)

    check_mask = f1["time_slot_15m"] <= t_test
    diff = np.abs(f1.loc[check_mask, feat_cols].values - f2.loc[check_mask, feat_cols].values).max()
    assert diff == 0.0, f"LEAKAGE DETECTED for lag_k={lag_k}: max diff={diff}"


def fit_and_predict_horizon(
    df25: pd.DataFrame,
    df26: pd.DataFrame,
    horizon_name: str,
    lag_k: int,
) -> pd.DataFrame:
    """
    Fit Ridge + LightGBM residual regression and classification models per corridor
    strictly on 2025 (with 5-fold date-grouped CV for blend/alpha tuning and conformal P90),
    then predict strictly out-of-sample on 2026.
    """
    f25, feat_cols = build_causal_features(df25, lag_k)
    f26, _ = build_causal_features(df26, lag_k)

    # Initialize 2026 predictions with D-1 fallback (exact fallback when has_obs == 0)
    res26 = df26.copy()
    res26["p50_nc"] = res26["p50_d1"].values.copy()
    res26["p90_nc"] = res26["p90_d1"].values.copy()
    for c in range(4):
        res26[f"prob_nc_c{c}"] = res26[f"prob_d1_c{c}"].values.copy()
    res26["pred_nc_cls"] = res26["pred_d1_cls"].values.copy()

    oof_mae_d1_all, oof_mae_nc_all = [], []

    for cid in CORRIDORS:
        m25 = (f25["corridor_id"] == cid) & (f25["has_obs"] == 1)
        m26 = (f26["corridor_id"] == cid) & (f26["has_obs"] == 1)

        X25 = f25.loc[m25, feat_cols].values
        y_res25 = (f25.loc[m25, "y_true_tt"] - f25.loc[m25, "p50_d1"]).values
        y_tt25 = f25.loc[m25, "y_true_tt"].values
        p50_d1_25 = f25.loc[m25, "p50_d1"].values
        hol25 = f25.loc[m25, "is_holiday_period"].values
        dates25 = f25.loc[m25, "date"].values
        y_cls25 = f25.loc[m25, "y_true_class"].values
        prob_d1_25 = f25.loc[m25, [f"prob_d1_c{c}" for c in range(4)]].values

        X26 = f26.loc[m26, feat_cols].values
        p50_d1_26 = f26.loc[m26, "p50_d1"].values
        hol26 = f26.loc[m26, "is_holiday_period"].values
        prob_d1_26 = f26.loc[m26, [f"prob_d1_c{c}" for c in range(4)]].values

        tt_floor = float(df25.loc[df25["corridor_id"] == cid, "y_true_tt"].min()) * 0.95

        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(X25, y_res25, groups=dates25))

        # 1. Tune Ridge alpha on 2025 OOF
        best_alpha = 100.0
        best_ridge_mae = np.inf
        best_oof_ridge = None
        for alpha in [10.0, 50.0, 200.0, 1000.0, 3000.0]:
            oof_r = np.zeros(len(X25))
            for tr, va in splits:
                mdl = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=alpha))])
                mdl.fit(X25[tr], y_res25[tr])
                oof_r[va] = mdl.predict(X25[va])
            mae = np.mean(np.abs(y_res25 - oof_r))
            if mae < best_ridge_mae:
                best_ridge_mae = mae
                best_alpha = alpha
                best_oof_ridge = oof_r

        # 2. LGBM residual regressor OOF on 2025
        lgb_reg_params = dict(
            objective="regression_l1",
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=4,
            verbose=-1,
        )
        oof_lgb = np.zeros(len(X25))
        for tr, va in splits:
            mdl = lgb.LGBMRegressor(**lgb_reg_params)
            mdl.fit(X25[tr], y_res25[tr])
            oof_lgb[va] = mdl.predict(X25[va])

        # 3. Tune blend weight w_lgb strictly on 2025 OOF MAE
        best_w = 0.5
        best_blend_mae = np.inf
        for w in [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]:
            oof_b = w * oof_lgb + (1.0 - w) * best_oof_ridge
            pred_tt = np.clip(p50_d1_25 + oof_b, tt_floor, None)
            mae = np.mean(np.abs(y_tt25 - pred_tt))
            if mae < best_blend_mae:
                best_blend_mae = mae
                best_w = w

        oof_res = best_w * oof_lgb + (1.0 - best_w) * best_oof_ridge
        oof_p50 = np.clip(p50_d1_25 + oof_res, tt_floor, None)
        oof_mae_d1_all.append(np.mean(np.abs(y_tt25 - p50_d1_25)))
        oof_mae_nc_all.append(np.mean(np.abs(y_tt25 - oof_p50)))

        # Fit final regression models on full 2025
        final_ridge = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=best_alpha))])
        final_ridge.fit(X25, y_res25)
        final_lgb = lgb.LGBMRegressor(**lgb_reg_params)
        final_lgb.fit(X25, y_res25)

        pred_res26 = best_w * final_lgb.predict(X26) + (1.0 - best_w) * final_ridge.predict(X26)
        pred_p50_26 = np.clip(p50_d1_26 + pred_res26, tt_floor, None)
        res26.loc[m26, "p50_nc"] = pred_p50_26

        # 4. Additive Split Conformal P90 Calibration strictly on 2025 OOF signed residuals
        # Stratified by (corridor, is_holiday_period), immune to D-1 P90 width shifts
        signed_err_25 = y_tt25 - oof_p50
        pred_p90_26 = np.zeros(len(X26))
        for hol_val in [0, 1]:
            hm25 = hol25 == hol_val
            hm26 = hol26 == hol_val
            if hm26.sum() == 0:
                continue
            scores = signed_err_25[hm25] if hm25.sum() >= 50 else signed_err_25
            n_cal = len(scores)
            q_level = min(np.ceil((n_cal + 1) * 0.90) / n_cal, 1.0)
            q_val = max(float(np.quantile(scores, q_level)), 0.0)
            pred_p90_26[hm26] = pred_p50_26[hm26] + q_val
        res26.loc[m26, "p90_nc"] = np.maximum(pred_p90_26, pred_p50_26)

        # 5. 4-Class Congestion Nowcast Model (strictly on 2025)
        # Augment causal features with nowcast predicted travel time, residual, and active D-1 probs
        active_classes = np.unique(y_cls25)
        if len(active_classes) < 2:
            continue

        # Only include active class D-1 probabilities (clipped away from 0/1 to prevent scaling blowup)
        p_d1_act_25 = np.clip(prob_d1_25[:, active_classes], 1e-3, 1.0 - 1e-3)
        p_d1_act_26 = np.clip(prob_d1_26[:, active_classes], 1e-3, 1.0 - 1e-3)

        X25_cls = np.column_stack([X25, oof_p50, oof_res, p_d1_act_25])
        X26_cls = np.column_stack([X26, pred_p50_26, pred_res26, p_d1_act_26])

        lgb_cls_params = dict(
            objective="multiclass" if len(active_classes) > 2 else "binary",
            n_estimators=160,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=4,
            verbose=-1,
        )
        if len(active_classes) > 2:
            lgb_cls_params["num_class"] = len(active_classes)

        class_to_idx = {c: i for i, c in enumerate(active_classes)}
        y_cls25_mapped = np.array([class_to_idx[c] for c in y_cls25])

        oof_prob_lr = np.zeros((len(X25), 4))
        oof_prob_lgb = np.zeros((len(X25), 4))
        for tr, va in splits:
            lr = Pipeline(
                [
                    ("sc", StandardScaler()),
                    ("lr", LogisticRegression(C=0.5, max_iter=500)),
                ]
            )
            lr.fit(X25_cls[tr], y_cls25_mapped[tr])
            p_lr = lr.predict_proba(X25_cls[va])
            for idx, orig_c in enumerate(lr.classes_):
                oof_prob_lr[va, active_classes[orig_c]] = p_lr[:, idx]

            clf = lgb.LGBMClassifier(**lgb_cls_params)
            clf.fit(X25_cls[tr], y_cls25_mapped[tr])
            p_lg = clf.predict_proba(X25_cls[va])
            for idx, orig_c in enumerate(active_classes):
                oof_prob_lgb[va, orig_c] = p_lg[:, idx]

        oof_prob_nc_raw = 0.5 * oof_prob_lr + 0.5 * oof_prob_lgb

        # Tune blend with D-1 probability strictly on 2025 OOF log-loss
        best_a_d1 = 0.2
        best_ll = np.inf
        for a_d1 in [0.0, 0.1, 0.2, 0.35, 0.5]:
            p_blend = a_d1 * prob_d1_25 + (1.0 - a_d1) * oof_prob_nc_raw
            p_blend = np.clip(p_blend, 1e-6, 1.0)
            p_blend /= p_blend.sum(axis=1, keepdims=True)
            ll = log_loss(y_cls25, p_blend, labels=[0, 1, 2, 3])
            if ll < best_ll:
                best_ll = ll
                best_a_d1 = a_d1

        final_lr = Pipeline(
            [
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(C=0.5, max_iter=500)),
            ]
        )
        final_lr.fit(X25_cls, y_cls25_mapped)
        p26_lr = np.zeros((len(X26), 4))
        raw_lr = final_lr.predict_proba(X26_cls)
        for idx, orig_c in enumerate(final_lr.classes_):
            p26_lr[:, active_classes[orig_c]] = raw_lr[:, idx]

        final_clf = lgb.LGBMClassifier(**lgb_cls_params)
        final_clf.fit(X25_cls, y_cls25_mapped)
        p26_lgb = np.zeros((len(X26), 4))
        raw_lgb = final_clf.predict_proba(X26_cls)
        for idx, orig_c in enumerate(active_classes):
            p26_lgb[:, orig_c] = raw_lgb[:, idx]

        prob26_nc = best_a_d1 * prob_d1_26 + (1.0 - best_a_d1) * (0.5 * p26_lr + 0.5 * p26_lgb)
        prob26_nc = np.clip(prob26_nc, 1e-7, 1.0)
        prob26_nc /= prob26_nc.sum(axis=1, keepdims=True)

        for c in range(4):
            res26.loc[m26, f"prob_nc_c{c}"] = prob26_nc[:, c]
        res26.loc[m26, "pred_nc_cls"] = np.argmax(prob26_nc, axis=1)

    print(
        f"[{horizon_name} | lag={lag_k}] 2025 OOF Mean Corridor MAE: "
        f"D-1={np.mean(oof_mae_d1_all):.3f} -> Nowcast={np.mean(oof_mae_nc_all):.3f}"
    )
    return res26


def compute_metrics(
    df: pd.DataFrame,
    p50_col: str,
    p90_col: str,
    cls_col: str,
    prob_prefix: str,
) -> Dict[str, float]:
    """Compute exact project metrics matching V7 Grand Ensemble conventions."""
    y_tt = df["y_true_tt"].values
    p50 = df[p50_col].values
    p90 = df[p90_col].values
    y_cls = df["y_true_class"].values
    p_cls = df[cls_col].values
    probs = df[[f"{prob_prefix}{c}" for c in range(4)]].values
    probs = np.clip(probs, 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)

    abs_err = np.abs(y_tt - p50)
    p50_mae = float(np.mean(abs_err))
    p50_mape_pct = float(np.mean(abs_err / np.clip(y_tt, 1e-6, None) * 100.0))
    p90_coverage = float(np.mean(y_tt <= p90))
    p90_width = float(np.mean(p90 - p50))
    diff90 = y_tt - p90
    p90_pinball = float(np.mean(np.maximum(0.9 * diff90, (0.9 - 1.0) * diff90)))

    macro_f1 = float(f1_score(y_cls, p_cls, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    yt_sev = (y_cls >= 2).astype(int)
    yp_sev = (p_cls >= 2).astype(int)
    if yt_sev.sum() > 0:
        sev_rec = float(recall_score(yt_sev, yp_sev, zero_division=0))
        sev_prec = float(precision_score(yt_sev, yp_sev, zero_division=0))
        sev_f1 = float(f1_score(yt_sev, yp_sev, zero_division=0))
    else:
        sev_rec, sev_prec, sev_f1 = np.nan, np.nan, np.nan

    ordinal_mae = float(np.mean(np.abs(y_cls - p_cls)))
    ll = float(log_loss(y_cls, probs, labels=[0, 1, 2, 3]))
    y_oh = np.eye(4)[y_cls]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))

    return {
        "n": int(len(df)),
        "p50_mae": p50_mae,
        "p50_mape_pct": p50_mape_pct,
        "p90_coverage": p90_coverage,
        "p90_width": p90_width,
        "p90_pinball": p90_pinball,
        "macro_f1": macro_f1,
        "severe_recall": sev_rec,
        "severe_precision": sev_prec,
        "severe_f1": sev_f1,
        "ordinal_mae": ordinal_mae,
        "log_loss": ll,
        "brier": brier,
    }


def plot_fig8_cny_n5_nb(df_h1: pd.DataFrame) -> None:
    """
    Generate 300-DPI Traditional Chinese figure (Heiti TC):
    2026 CNY N5_NB (02-17 初一 through 02-22 初六):
    Actual (black) vs D-1 V7 (gray dashed) vs H-1h Nowcast Hybrid (blue solid)
    with exact per-day MAE annotations including 02-22 初六!
    """
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "Heiti SC", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    cny_days = [
        ("2026-02-17", "02-17 初一"),
        ("2026-02-18", "02-18 初二"),
        ("2026-02-19", "02-19 初三"),
        ("2026-02-20", "02-20 初四"),
        ("2026-02-21", "02-21 初五"),
        ("2026-02-22", "02-22 初六（收假異常）"),
    ]

    sub = df_h1[
        (df_h1["corridor_id"] == "N5_NB")
        & (df_h1["date"].isin([d for d, _ in cny_days]))
    ].copy()

    d1_mae_6d = np.mean(np.abs(sub["y_true_tt"] - sub["p50_d1"]))
    h1_mae_6d = np.mean(np.abs(sub["y_true_tt"] - sub["p50_nc"]))
    imp_6d = (1.0 - h1_mae_6d / d1_mae_6d) * 100.0

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharey=True, sharex=True)
    axes = axes.flatten()

    ymax = max(sub["y_true_tt"].max(), sub["p50_d1"].max(), sub["p50_nc"].max()) + 8.0

    for idx, (date_str, title_str) in enumerate(cny_days):
        ax = axes[idx]
        gd = sub[sub["date"] == date_str].sort_values("time_slot_15m")
        hours = gd["time_slot_15m"].values / 4.0

        mae_d1 = np.mean(np.abs(gd["y_true_tt"] - gd["p50_d1"]))
        mae_h1 = np.mean(np.abs(gd["y_true_tt"] - gd["p50_nc"]))
        imp_pct = (1.0 - mae_h1 / mae_d1) * 100.0

        if date_str == "2026-02-22":
            ax.set_facecolor("#F4F8FF")
            for spine in ax.spines.values():
                spine.set_edgecolor("#1D4ED8")
                spine.set_linewidth(1.6)
        else:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        ax.plot(
            hours,
            gd["y_true_tt"].values,
            color="#111827",
            linewidth=2.0,
            label="實際旅行時間 (Actual)",
            zorder=4,
        )
        ax.plot(
            hours,
            gd["p50_d1"].values,
            color="#6B7280",
            linewidth=1.6,
            linestyle="--",
            label="D-1 V7 Grand Ensemble",
            zorder=3,
        )
        ax.plot(
            hours,
            gd["p50_nc"].values,
            color="#1D4ED8",
            linewidth=2.0,
            label="H-1h Nowcast Hybrid",
            zorder=5,
        )

        ax.set_title(
            title_str,
            fontsize=12.5,
            color="#1E3A8A" if date_str == "2026-02-22" else "#111827",
            pad=8,
        )
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_ylim(15, ymax)
        ax.grid(True, linestyle=":", alpha=0.45, color="#9CA3AF")

        box_text = f"D-1 MAE: {mae_d1:.2f} 分\nH-1h MAE: {mae_h1:.2f} 分\n誤差降幅: -{imp_pct:.1f}%"
        ax.text(
            0.03,
            0.95,
            box_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.5,
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#1D4ED8" if date_str == "2026-02-22" else "#D1D5DB",
                alpha=0.92,
                linewidth=1.1,
            ),
        )

        if idx % 3 == 0:
            ax.set_ylabel("旅行時間（分鐘）", fontsize=11)
        if idx >= 3:
            ax.set_xlabel("時段（小時）", fontsize=11)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=11,
    )

    fig.suptitle(
        f"2026 春節國道五號北向（N5_NB 初一～初六）：D-1 V7 vs H-1h Nowcast 殘差混合修正\n"
        f"六日整體 MAE：{d1_mae_6d:.2f} → {h1_mae_6d:.2f} 分鐘（降幅 -{imp_6d:.1f}%），有效修正初二～初五突發壅塞與初六提早收假偏移",
        fontsize=13.5,
        y=0.995,
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {FIG_PATH}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading 2025 base and 2026 V7 Grand Ensemble predictions...")
    df25 = load_2025_base()
    df26 = load_2026_base()
    print(f"2025 shape: {df25.shape}, 2026 shape: {df26.shape}")

    for h_name, lag_k in HORIZONS:
        verify_anti_leakage(df26, lag_k)
    print("Anti-leakage unit assertions PASSED for H-2h, H-1h, H-30m.")

    horizon_dfs: Dict[str, pd.DataFrame] = {}

    df_d1 = df26.copy()
    df_d1["p50_nc"] = df_d1["p50_d1"]
    df_d1["p90_nc"] = df_d1["p90_d1"]
    df_d1["pred_nc_cls"] = df_d1["pred_d1_cls"]
    for c in range(4):
        df_d1[f"prob_nc_c{c}"] = df_d1[f"prob_d1_c{c}"]
    horizon_dfs["D-1"] = df_d1

    for h_name, lag_k in HORIZONS:
        horizon_dfs[h_name] = fit_and_predict_horizon(df25, df26, h_name, lag_k)

    # 1. Horizon Comparison Table
    scopes = [
        ("OVERALL", lambda d: np.ones(len(d), dtype=bool)),
        ("HOLIDAY", lambda d: d["is_holiday_period"] == 1),
        ("N5_NB_ALL", lambda d: d["corridor_id"] == "N5_NB"),
        (
            "CNY_0217_0222_N5_NB",
            lambda d: (d["corridor_id"] == "N5_NB")
            & (d["date"].between("2026-02-17", "2026-02-22")),
        ),
        (
            "CNY_2026_02_22_N5_NB",
            lambda d: (d["corridor_id"] == "N5_NB") & (d["date"] == "2026-02-22"),
        ),
    ]
    rows_horizon = []
    for scope_name, mask_fn in scopes:
        for h_name in ["D-1", "H-2h", "H-1h", "H-30m"]:
            sub = horizon_dfs[h_name][mask_fn(horizon_dfs[h_name])]
            m = compute_metrics(sub, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")
            rows_horizon.append({"scope": scope_name, "horizon": h_name, **m})
    df_hcomp = pd.DataFrame(rows_horizon)
    df_hcomp.to_csv(OUT_DIR / "nowcast_horizon_comparison_2026.csv", index=False)

    # 2. Per-Corridor Table
    rows_corr = []
    for cid in CORRIDORS:
        for h_name in ["D-1", "H-2h", "H-1h", "H-30m"]:
            sub = horizon_dfs[h_name][horizon_dfs[h_name]["corridor_id"] == cid]
            m = compute_metrics(sub, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")
            rows_corr.append({"corridor": cid, "horizon": h_name, **m})
    df_corr = pd.DataFrame(rows_corr)
    df_corr.to_csv(OUT_DIR / "nowcast_per_corridor_2026.csv", index=False)

    # 3. Per-Holiday Table
    rows_hol = []
    for ev in HOLIDAYS:
        for h_name in ["D-1", "H-2h", "H-1h", "H-30m"]:
            sub = horizon_dfs[h_name][horizon_dfs[h_name][f"ev_{ev}"] == 1]
            sub_n5 = sub[sub["corridor_id"].isin(["N5_NB", "N5_SB"])]
            m = compute_metrics(sub, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")
            n5_mae = float(np.mean(np.abs(sub_n5["y_true_tt"] - sub_n5["p50_nc"])))
            rows_hol.append({"event": ev, "horizon": h_name, "n5_mae": n5_mae, **m})
    df_hol = pd.DataFrame(rows_hol)
    df_hol.to_csv(OUT_DIR / "nowcast_per_holiday_2026.csv", index=False)

    # 4. Save full H-1h predictions
    df_h1 = horizon_dfs["H-1h"]
    out_h1_cols = [
        "date",
        "corridor_id",
        "time_slot_15m",
        "is_holiday_period",
        "y_true_class",
        "y_true_tt",
        "ev_春節",
        "ev_228",
        "ev_清明",
        "ev_端午",
        "ev_中秋",
        "pred_d1_cls",
        "p50_d1",
        "p90_d1",
        "pred_nc_cls",
        "p50_nc",
        "p90_nc",
        "prob_nc_c0",
        "prob_nc_c1",
        "prob_nc_c2",
        "prob_nc_c3",
    ]
    df_h1[out_h1_cols].to_csv(OUT_DIR / "predictions_2026_nowcast_h1.csv", index=False)

    # 5. Generate Fig 8
    plot_fig8_cny_n5_nb(df_h1)

    print("\n=== HORIZON COMPARISON (2026 HOLDOUT) ===")
    print(
        df_hcomp[
            [
                "scope",
                "horizon",
                "p50_mae",
                "p50_mape_pct",
                "p90_coverage",
                "p90_width",
                "macro_f1",
                "severe_recall",
                "severe_precision",
            ]
        ].to_string(index=False)
    )
    print("\n=== PER-CORRIDOR (ALL 4 HORIZONS) ===")
    print(
        df_corr[
            [
                "corridor",
                "horizon",
                "p50_mae",
                "p50_mape_pct",
                "p90_coverage",
                "macro_f1",
                "severe_recall",
                "severe_precision",
            ]
        ].to_string(index=False)
    )
    print("\n=== PER-HOLIDAY (ALL 4 HORIZONS) ===")
    print(
        df_hol[
            [
                "event",
                "horizon",
                "p50_mae",
                "p50_mape_pct",
                "n5_mae",
                "p90_coverage",
                "macro_f1",
                "severe_recall",
                "severe_precision",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
