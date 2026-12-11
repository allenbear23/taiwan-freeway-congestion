"""
V10: Cross-Corridor Nowcast on V9 (5-Year) + V7 (3-Year) D-1 Blend
-------------------------------------------------------------------
Builds and validates a strictly causal, leak-free Cross-Corridor Nowcast
residual correction layer on top of the 50/50 V9 (5-Year) + V7 (3-Year) D-1
blend across all 6 corridors (N1_NB, N1_SB, N3_NB, N3_SB, N5_NB, N5_SB).

Tests whether adding cross-corridor real-time spillover residuals at slot <= t - k
(parallel highway N1<->N3, opposite direction N5_SB<->N5_NB / N1 / N3, and
network-wide mean relative residual across all 6 corridors) improves H-2h,
H-1h, and H-30m over V8 Single-Corridor Nowcast.

Strict anti-leakage protocol:
  1. Predicting target slot t on date d at horizon k ONLY uses observed values at
     slot <= t - k on the SAME date d across all 6 corridors. Verified by an
     automated multi-corridor perturbation assertion (diff == 0.0 for all s > t - k).
  2. All Nowcast models (Ridge + LightGBM regression, LogisticRegression + LightGBM
     classification), blend weights, and additive split-conformal P90 offsets are
     fit STRICTLY on 2025 validation data (50/50 blend of V7 Specialist + V7 HPO).
  3. Final evaluation is strictly out-of-sample on 2026 holdout using the 50/50
     blend of V9 5-Year (`predictions_2026_v9_5year.csv`) and V7 Grand Ensemble
     (`predictions_2026_v7_grand.csv`) as the 2026 D-1 base.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/Users/allen/highwaypredict")
OUT_DIR = ROOT / "outputs" / "final_report" / "v10_nowcast"
V8_DIR = ROOT / "outputs" / "final_report" / "v8_nowcast"

CORRIDORS = ["N1_NB", "N1_SB", "N3_NB", "N3_SB", "N5_NB", "N5_SB"]
HOLIDAYS = ["春節", "228", "清明", "端午", "中秋"]
HORIZONS = [
    ("H-2h", 8),
    ("H-1h", 4),
    ("H-30m", 2),
]

PARALLEL_MAP: Dict[str, str | None] = {
    "N1_NB": "N3_NB",
    "N3_NB": "N1_NB",
    "N1_SB": "N3_SB",
    "N3_SB": "N1_SB",
    "N5_NB": None,
    "N5_SB": None,
}

OPPOSITE_MAP: Dict[str, str] = {
    "N1_NB": "N1_SB",
    "N1_SB": "N1_NB",
    "N3_NB": "N3_SB",
    "N3_SB": "N3_NB",
    "N5_NB": "N5_SB",
    "N5_SB": "N5_NB",
}


def load_2025_base() -> pd.DataFrame:
    """Load 2025 D-1 base (50/50 blend of V7 Specialist + V7 HPO)."""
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


def load_2026_v9_v7_base() -> pd.DataFrame:
    """Load 2026 D-1 base: 50/50 blend of V9 (5-Year) + V7 (3-Year Grand Ensemble)."""
    v9 = pd.read_csv(ROOT / "outputs" / "final_report" / "v9_5year" / "predictions_2026_v9_5year.csv")
    v7 = pd.read_csv(ROOT / "outputs" / "final_report" / "predictions_2026_v7_grand.csv")

    key = ["date", "corridor_id", "time_slot_15m"]
    m = v7[
        key
        + [
            "is_holiday_period",
            "y_true_class",
            "y_true_tt",
            "ev_春節",
            "ev_228",
            "ev_清明",
            "ev_端午",
            "ev_中秋",
            "p50_v7",
            "p90_v7",
            "prob_v7_c0",
            "prob_v7_c1",
            "prob_v7_c2",
            "prob_v7_c3",
        ]
    ].merge(
        v9[
            key
            + [
                "p50_v9",
                "p90_v9",
                "prob_v9_c0",
                "prob_v9_c1",
                "prob_v9_c2",
                "prob_v9_c3",
            ]
        ],
        on=key,
        how="inner",
    )
    assert len(m) == len(v7) == len(v9), f"Row mismatch: m={len(m)}, v7={len(v7)}, v9={len(v9)}"

    m["p50_d1"] = 0.5 * (m["p50_v9"] + m["p50_v7"])
    m["p90_d1"] = 0.5 * (m["p90_v9"] + m["p90_v7"])
    for c in range(4):
        m[f"prob_d1_c{c}"] = 0.5 * (m[f"prob_v9_c{c}"] + m[f"prob_v7_c{c}"])
    probs = m[[f"prob_d1_c{c}" for c in range(4)]].values
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    for c in range(4):
        m[f"prob_d1_c{c}"] = probs[:, c]
    m["pred_d1_cls"] = np.argmax(probs, axis=1)

    keep = key + [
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
        "prob_d1_c0",
        "prob_d1_c1",
        "prob_d1_c2",
        "prob_d1_c3",
    ]
    return m[keep].sort_values(["corridor_id", "date", "time_slot_15m"]).reset_index(drop=True)


def build_causal_features(
    df: pd.DataFrame,
    lag_k: int,
    include_cross_corridor: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build strictly causal features for horizon `lag_k`.
    Every observed feature at target slot `t` uses ONLY slots `<= t - lag_k`
    on the SAME date `d` (self + cross-corridor).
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

    # --- Self residuals & rolling trends (identical to V8) ---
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

    feats["y_trend_2"] = y_obs - y_obs_lag2
    feats["y_trend_4"] = y_obs - y_obs_lag4
    feats["d1_delta"] = out["p50_d1"] - p50_obs
    feats["d1_ratio"] = out["p50_d1"] / np.clip(p50_obs, 1.0, None)

    feats["cls_obs"] = cls_obs
    feats["cls_obs_lag2"] = cls_obs_lag2
    feats["cls_obs_lag4"] = cls_obs_lag4
    feats["cls_obs_roll4_mean"] = g2["_cls_roll4_mean"].shift(lag_k)
    feats["cls_obs_roll4_max"] = g2["_cls_roll4_max"].shift(lag_k)
    feats["cls_r_obs"] = cls_r_obs
    feats["cls_r_roll4"] = g2["_cls_r_roll4"].shift(lag_k)
    feats["d1_exp_cls_target"] = out["_exp_cls_d1"]
    feats["d1_exp_cls_delta"] = out["_exp_cls_d1"] - exp_cls_obs

    feats["time_slot_15m"] = out["time_slot_15m"].astype(float)
    angle = 2.0 * np.pi * out["time_slot_15m"].values / 96.0
    feats["sin_tod"] = np.sin(angle)
    feats["cos_tod"] = np.cos(angle)
    feats["is_holiday_period"] = out["is_holiday_period"].astype(float)

    # --- V10 Cross-Corridor Spillover Residuals strictly at t_obs = t - lag_k ---
    if include_cross_corridor:
        obs_src = out[
            [
                "date",
                "corridor_id",
                "time_slot_15m",
                "_r_raw",
                "_r_roll4",
                "_rel_r_raw",
                "_rel_r_roll4",
                "_cls_r_raw",
            ]
        ].copy()
        obs_src = obs_src.rename(columns={"time_slot_15m": "_t_obs"})

        # Network-wide mean relative residual & class residual across all 6 corridors at (date, t_obs)
        net_tbl = (
            obs_src.groupby(["date", "_t_obs"], as_index=False)[
                ["_rel_r_raw", "_rel_r_roll4", "_cls_r_raw"]
            ]
            .mean()
            .rename(
                columns={
                    "_rel_r_raw": "net_rel_r_lag0",
                    "_rel_r_roll4": "net_rel_r_roll4",
                    "_cls_r_raw": "net_cls_r_lag0",
                }
            )
        )

        keys = pd.DataFrame(
            {
                "date": out["date"].values,
                "_t_obs": out["time_slot_15m"].values - lag_k,
                "_par_cid": out["corridor_id"].map(PARALLEL_MAP).values,
                "_opp_cid": out["corridor_id"].map(OPPOSITE_MAP).values,
            }
        )

        # Parallel corridor spillover at t - lag_k
        par_merged = keys[["date", "_t_obs", "_par_cid"]].merge(
            obs_src.rename(
                columns={
                    "corridor_id": "_par_cid",
                    "_r_raw": "par_r_lag0",
                    "_r_roll4": "par_r_roll4",
                    "_rel_r_raw": "par_rel_r_lag0",
                    "_rel_r_roll4": "par_rel_r_roll4",
                    "_cls_r_raw": "par_cls_r_lag0",
                }
            ),
            on=["date", "_t_obs", "_par_cid"],
            how="left",
        )

        # Opposite direction spillover at t - lag_k
        opp_merged = keys[["date", "_t_obs", "_opp_cid"]].merge(
            obs_src.rename(
                columns={
                    "corridor_id": "_opp_cid",
                    "_r_raw": "opp_r_lag0",
                    "_r_roll4": "opp_r_roll4",
                    "_rel_r_raw": "opp_rel_r_lag0",
                    "_rel_r_roll4": "opp_rel_r_roll4",
                    "_cls_r_raw": "opp_cls_r_lag0",
                }
            ),
            on=["date", "_t_obs", "_opp_cid"],
            how="left",
        )

        # Network-wide mean at t - lag_k
        net_merged = keys[["date", "_t_obs"]].merge(
            net_tbl,
            on=["date", "_t_obs"],
            how="left",
        )

        feats["par_r_lag0"] = par_merged["par_r_lag0"].values
        feats["par_r_roll4"] = par_merged["par_r_roll4"].values
        feats["par_rel_r_lag0"] = par_merged["par_rel_r_lag0"].values
        feats["par_rel_r_roll4"] = par_merged["par_rel_r_roll4"].values
        feats["par_rel_proj"] = feats["par_rel_r_lag0"] * out["p50_d1"].values
        feats["par_cls_r_lag0"] = par_merged["par_cls_r_lag0"].values

        feats["opp_r_lag0"] = opp_merged["opp_r_lag0"].values
        feats["opp_r_roll4"] = opp_merged["opp_r_roll4"].values
        feats["opp_rel_r_lag0"] = opp_merged["opp_rel_r_lag0"].values
        feats["opp_rel_r_roll4"] = opp_merged["opp_rel_r_roll4"].values
        feats["opp_rel_proj"] = feats["opp_rel_r_lag0"] * out["p50_d1"].values
        feats["opp_cls_r_lag0"] = opp_merged["opp_cls_r_lag0"].values

        feats["net_rel_r_lag0"] = net_merged["net_rel_r_lag0"].values
        feats["net_rel_r_roll4"] = net_merged["net_rel_r_roll4"].values
        feats["net_rel_proj"] = feats["net_rel_r_lag0"] * out["p50_d1"].values
        feats["net_cls_r_lag0"] = net_merged["net_cls_r_lag0"].values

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


def verify_anti_leakage_cross_corridor(df_sample: pd.DataFrame, lag_k: int) -> None:
    """
    Strict multi-corridor anti-leakage unit test:
    Perturbing y_true_tt and y_true_class across ALL 6 corridors at slots s >= s_cut
    MUST produce bit-for-bit identical features (diff == 0.0) for ALL corridors
    at all target slots t where s_cut > t - lag_k (i.e. t <= s_cut + lag_k - 1).
    Also verifies that at t == s_cut + lag_k, cross-corridor features DO respond.
    """
    test_date = df_sample["date"].iloc[0]
    sub = df_sample[df_sample["date"] == test_date].copy()
    assert set(sub["corridor_id"].unique()) == set(CORRIDORS), "Test date missing corridors"

    f1, feat_cols = build_causal_features(sub, lag_k, include_cross_corridor=True)

    s_cut = 40
    t_test = s_cut + lag_k - 1
    sub_pert = sub.copy()
    mask_future = sub_pert["time_slot_15m"] >= s_cut
    sub_pert.loc[mask_future, "y_true_tt"] += 999.0
    sub_pert.loc[mask_future, "y_true_class"] = 3
    f2, _ = build_causal_features(sub_pert, lag_k, include_cross_corridor=True)

    check_mask = f1["time_slot_15m"] <= t_test
    diff = np.abs(f1.loc[check_mask, feat_cols].values - f2.loc[check_mask, feat_cols].values).max()
    assert diff == 0.0, f"LEAKAGE DETECTED for lag_k={lag_k}: max diff={diff}"

    # Non-triviality check: at t == s_cut + lag_k, cross-corridor features must change
    t_valid = s_cut + lag_k
    valid_mask = f1["time_slot_15m"] == t_valid
    cross_cols = [c for c in feat_cols if c.startswith(("par_", "opp_", "net_"))]
    cross_diff = np.abs(
        f1.loc[valid_mask, cross_cols].values - f2.loc[valid_mask, cross_cols].values
    ).max()
    assert cross_diff > 0.0, f"Cross-corridor features did not respond at valid lag t={t_valid}"


def fit_and_predict_horizon(
    df25: pd.DataFrame,
    df26: pd.DataFrame,
    horizon_name: str,
    lag_k: int,
    include_cross_corridor: bool = True,
) -> pd.DataFrame:
    """
    Fit Ridge + LightGBM residual regression and classification models per corridor
    strictly on 2025 (with 5-fold date-grouped CV for hyperparameter/blend tuning
    and additive split-conformal P90), then predict strictly out-of-sample on 2026.
    """
    f25, feat_cols = build_causal_features(df25, lag_k, include_cross_corridor=include_cross_corridor)
    f26, _ = build_causal_features(df26, lag_k, include_cross_corridor=include_cross_corridor)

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

        # 1. Tune Ridge alpha strictly on 2025 OOF
        best_alpha = 200.0
        best_ridge_mae = np.inf
        best_oof_ridge = None
        for alpha in [10.0, 50.0, 200.0, 1000.0, 3000.0, 10000.0]:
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
            colsample_bytree=0.75,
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
        active_classes = np.unique(y_cls25)
        if len(active_classes) < 2:
            continue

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
            colsample_bytree=0.75,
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

    tag = "V10-Cross" if include_cross_corridor else "V10-SelfOnly"
    print(
        f"[{tag} | {horizon_name} | lag={lag_k}] 2025 OOF Mean Corridor MAE: "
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
    """Compute exact project metrics matching V7/V8 conventions."""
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading 2025 base (V7 Spec+HPO 50/50) and 2026 D-1 base (V9 5-Year + V7 3-Year 50/50)...")
    df25 = load_2025_base()
    df26 = load_2026_v9_v7_base()
    print(f"2025 shape: {df25.shape}, 2026 shape: {df26.shape}")

    for h_name, lag_k in HORIZONS:
        verify_anti_leakage_cross_corridor(df26, lag_k)
    print("Multi-corridor anti-leakage assertions PASSED (diff == 0.0) for H-2h, H-1h, H-30m.")

    # D-1 baseline on V9+V7 blend
    df_d1 = df26.copy()
    df_d1["p50_nc"] = df_d1["p50_d1"]
    df_d1["p90_nc"] = df_d1["p90_d1"]
    df_d1["pred_nc_cls"] = df_d1["pred_d1_cls"]
    for c in range(4):
        df_d1[f"prob_nc_c{c}"] = df_d1[f"prob_d1_c{c}"]

    # Fit V10 Cross-Corridor Nowcast (and Self-Only ablation on V9+V7 base for attribution)
    v10_dfs: Dict[str, pd.DataFrame] = {"D-1": df_d1}
    ablation_dfs: Dict[str, pd.DataFrame] = {"D-1": df_d1}

    for h_name, lag_k in HORIZONS:
        v10_dfs[h_name] = fit_and_predict_horizon(
            df25, df26, h_name, lag_k, include_cross_corridor=True
        )
        ablation_dfs[h_name] = fit_and_predict_horizon(
            df25, df26, h_name, lag_k, include_cross_corridor=False
        )

    # Load V8 Single-Corridor Nowcast CSVs for direct comparison
    v8_hcomp = pd.read_csv(V8_DIR / "nowcast_horizon_comparison_2026.csv")
    v8_corr = pd.read_csv(V8_DIR / "nowcast_per_corridor_2026.csv")
    v8_hol = pd.read_csv(V8_DIR / "nowcast_per_holiday_2026.csv")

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
            sub_v10 = v10_dfs[h_name][mask_fn(v10_dfs[h_name])]
            m10 = compute_metrics(sub_v10, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")

            sub_abl = ablation_dfs[h_name][mask_fn(ablation_dfs[h_name])]
            m_abl = compute_metrics(sub_abl, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")

            v8_row = v8_hcomp[(v8_hcomp["scope"] == scope_name) & (v8_hcomp["horizon"] == h_name)].iloc[0]
            rows_horizon.append(
                {
                    "scope": scope_name,
                    "horizon": h_name,
                    **m10,
                    "v8_p50_mae": float(v8_row["p50_mae"]),
                    "delta_mae_vs_v8": m10["p50_mae"] - float(v8_row["p50_mae"]),
                    "v8_macro_f1": float(v8_row["macro_f1"]),
                    "delta_f1_vs_v8": m10["macro_f1"] - float(v8_row["macro_f1"]),
                    "v8_severe_f1": float(v8_row["severe_f1"]),
                    "delta_sev_f1_vs_v8": m10["severe_f1"] - float(v8_row["severe_f1"]),
                    "v10_selfonly_mae": m_abl["p50_mae"],
                    "delta_mae_cross_vs_selfonly": m10["p50_mae"] - m_abl["p50_mae"],
                }
            )
    df_hcomp = pd.DataFrame(rows_horizon)
    df_hcomp.to_csv(OUT_DIR / "v10_horizon_comparison_2026.csv", index=False)

    # 2. Per-Corridor Table
    rows_corr = []
    for cid in CORRIDORS:
        for h_name in ["D-1", "H-2h", "H-1h", "H-30m"]:
            sub_v10 = v10_dfs[h_name][v10_dfs[h_name]["corridor_id"] == cid]
            m10 = compute_metrics(sub_v10, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")

            sub_abl = ablation_dfs[h_name][ablation_dfs[h_name]["corridor_id"] == cid]
            m_abl = compute_metrics(sub_abl, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")

            v8_row = v8_corr[(v8_corr["corridor"] == cid) & (v8_corr["horizon"] == h_name)].iloc[0]
            rows_corr.append(
                {
                    "corridor": cid,
                    "horizon": h_name,
                    **m10,
                    "v8_p50_mae": float(v8_row["p50_mae"]),
                    "delta_mae_vs_v8": m10["p50_mae"] - float(v8_row["p50_mae"]),
                    "v8_macro_f1": float(v8_row["macro_f1"]),
                    "delta_f1_vs_v8": m10["macro_f1"] - float(v8_row["macro_f1"]),
                    "v10_selfonly_mae": m_abl["p50_mae"],
                    "delta_mae_cross_vs_selfonly": m10["p50_mae"] - m_abl["p50_mae"],
                }
            )
    df_corr = pd.DataFrame(rows_corr)
    df_corr.to_csv(OUT_DIR / "v10_per_corridor_2026.csv", index=False)

    # 3. Per-Holiday Table
    rows_hol = []
    for ev in HOLIDAYS:
        for h_name in ["D-1", "H-2h", "H-1h", "H-30m"]:
            sub_v10 = v10_dfs[h_name][v10_dfs[h_name][f"ev_{ev}"] == 1]
            sub_n5 = sub_v10[sub_v10["corridor_id"].isin(["N5_NB", "N5_SB"])]
            m10 = compute_metrics(sub_v10, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")
            n5_mae = float(np.mean(np.abs(sub_n5["y_true_tt"] - sub_n5["p50_nc"])))

            sub_abl = ablation_dfs[h_name][ablation_dfs[h_name][f"ev_{ev}"] == 1]
            m_abl = compute_metrics(sub_abl, "p50_nc", "p90_nc", "pred_nc_cls", "prob_nc_c")

            v8_row = v8_hol[(v8_hol["event"] == ev) & (v8_hol["horizon"] == h_name)].iloc[0]
            rows_hol.append(
                {
                    "event": ev,
                    "horizon": h_name,
                    "n5_mae": n5_mae,
                    **m10,
                    "v8_p50_mae": float(v8_row["p50_mae"]),
                    "delta_mae_vs_v8": m10["p50_mae"] - float(v8_row["p50_mae"]),
                    "v8_n5_mae": float(v8_row["n5_mae"]),
                    "delta_n5_mae_vs_v8": n5_mae - float(v8_row["n5_mae"]),
                    "v10_selfonly_mae": m_abl["p50_mae"],
                    "delta_mae_cross_vs_selfonly": m10["p50_mae"] - m_abl["p50_mae"],
                }
            )
    df_hol = pd.DataFrame(rows_hol)
    df_hol.to_csv(OUT_DIR / "v10_per_holiday_2026.csv", index=False)

    # Print concise summary tables
    print("\n=== V10 vs V8 HORIZON COMPARISON (2026 HOLDOUT) ===")
    cols_show = [
        "scope",
        "horizon",
        "v8_p50_mae",
        "v10_selfonly_mae",
        "p50_mae",
        "delta_mae_vs_v8",
        "delta_mae_cross_vs_selfonly",
        "p90_coverage",
        "v8_macro_f1",
        "macro_f1",
        "severe_f1",
    ]
    print(df_hcomp[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== V10 vs V8 PER-CORRIDOR (2026 HOLDOUT) ===")
    print(
        df_corr[
            [
                "corridor",
                "horizon",
                "v8_p50_mae",
                "v10_selfonly_mae",
                "p50_mae",
                "delta_mae_vs_v8",
                "delta_mae_cross_vs_selfonly",
                "macro_f1",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n=== V10 vs V8 PER-HOLIDAY (2026 HOLDOUT) ===")
    print(
        df_hol[
            [
                "event",
                "horizon",
                "v8_p50_mae",
                "v10_selfonly_mae",
                "p50_mae",
                "delta_mae_vs_v8",
                "v8_n5_mae",
                "n5_mae",
                "delta_n5_mae_vs_v8",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print(f"\nSaved all V10 outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
