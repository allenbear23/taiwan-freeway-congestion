# -*- coding: utf-8 -*-
"""V4 完整多模型家族 + 序數分類 + 機率校準 + 節假日閾值 + CQR + 三年 Walk-Forward 驗證管線。

嚴格防洩漏規則：
  - 所有超參數、整合權重、溫度校準 T、節假日閾值、CQR 位移量皆只用 2025 validation 擬合。
  - 2026 holdout (train 2023-2025, test 2026) 僅做一次最終外部測試，絕不參與任何調參。
  - 2024 fold (train 2023, test 2024) 另做歷史時序穩定度驗證。

輸出至 outputs/final_report/。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import optimize_v2 as o2  # noqa: E402

OUT = ROOT / "outputs" / "final_report"
MODELS_DIR = OUT / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_LABELS = [0, 1, 2, 3]
COR_DUMMIES = {"cor_N1_SB", "cor_N5_NB", "cor_N5_SB", "cor_N1_NB", "cor_N3_NB", "cor_N3_SB"}


def add_deterministic_dayoff(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    is_hol = pd.to_numeric(d["is_holiday_period"], errors="coerce").fillna(0)
    is_wknd = pd.to_numeric(d["is_weekend"], errors="coerce").fillna(0)
    makeup = pd.to_numeric(d.get("makeup_week_flag", 0), errors="coerce").fillna(0)
    d["is_day_off_det"] = (((is_wknd == 1) | (is_hol == 1)) & (makeup != 1)).astype(float)
    return d


def get_schema_safe_features(splits: list[tuple[pd.DataFrame, pd.DataFrame]]) -> list[str]:
    cands = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS + ["is_day_off_det"]
    out = []
    for f in cands:
        ok = True
        for tr, te in splits:
            if f not in tr.columns or f not in te.columns:
                ok = False
                break
            if pd.to_numeric(tr[f], errors="coerce").notna().sum() < 50:
                ok = False
                break
            if pd.to_numeric(te[f], errors="coerce").notna().sum() < 50:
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


def compute_ece(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def eval_metrics(y_cls: np.ndarray, proba: np.ndarray, pred: np.ndarray,
                 y_reg: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> dict:
    p_norm = np.clip(proba, 1e-7, 1.0)
    p_norm = p_norm / p_norm.sum(axis=1, keepdims=True)
    one_hot = np.eye(4, dtype=float)[y_cls]
    mape = float(np.mean(np.abs(y_reg - p50) / np.maximum(y_reg, 1.0)) * 100.0)
    err = y_reg - p90
    pinball90 = float(np.mean(np.where(err >= 0, 0.9 * err, -0.1 * err)))
    has_sev = int((y_cls >= 2).sum()) > 0
    return {
        "n": int(len(y_cls)),
        "macro_f1": float(f1_score(y_cls, pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "severe_recall": float(recall_score(y_cls >= 2, pred >= 2, zero_division=0)) if has_sev else np.nan,
        "severe_precision": float(precision_score(y_cls >= 2, pred >= 2, zero_division=0)) if has_sev else np.nan,
        "severe_f1": float(f1_score(y_cls >= 2, pred >= 2, zero_division=0)) if has_sev else np.nan,
        "ordinal_mae": float(np.mean(np.abs(pred - y_cls))),
        "log_loss": float(log_loss(y_cls, p_norm, labels=CLASS_LABELS)),
        "brier": float(np.mean(np.sum((p_norm - one_hot) ** 2, axis=1))),
        "ece": compute_ece(y_cls, p_norm),
        "p50_mae": float(np.mean(np.abs(y_reg - p50))),
        "p50_mape_pct": mape,
        "p90_coverage": float(np.mean(y_reg <= p90)),
        "p90_width": float(np.mean(p90 - p50)),
        "p90_pinball": pinball90,
    }


def predict_hist_baseline(tr: pd.DataFrame, te: pd.DataFrame):
    """純歷史同期基準模型（不經機器學習）：以 hist_mean_level 四捨五入、hist_mean_travel / p90 預測。"""
    n = len(te)
    lvl = np.clip(np.rint(pd.to_numeric(te["hist_mean_level"], errors="coerce").fillna(0)).astype(int), 0, 3)
    proba = np.full((n, 4), 0.05, dtype=float)
    for i, c in enumerate(lvl):
        proba[i, c] = 0.85
    proba /= proba.sum(axis=1, keepdims=True)
    med_by_cor = tr.groupby("corridor_id")["travel_time_min"].median().to_dict()
    p90_by_cor = tr.groupby("corridor_id")["travel_time_min"].quantile(0.9).to_dict()
    p50 = pd.to_numeric(te["hist_mean_travel"], errors="coerce").to_numpy(dtype=float)
    p90 = pd.to_numeric(te["hist_p90_travel"], errors="coerce").to_numpy(dtype=float)
    for i, cor in enumerate(te["corridor_id"].to_numpy()):
        if np.isnan(p50[i]):
            p50[i] = med_by_cor[cor]
        if np.isnan(p90[i]):
            p90[i] = p90_by_cor[cor]
    p90 = np.maximum(p90, p50)
    return proba, lvl.to_numpy(dtype=int), p50, p90


def fit_predict_unified_lgb(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]):
    res = o2.fit_predict_lgb(tr, te, feats, o2.DEFAULT_PARAMS, o2.REG_BASE, class_weight="balanced")
    return res["proba"], res["pred"], res["p50"], res["p90"]


def fit_corridor_models(tr_c: pd.DataFrame, te_c: pd.DataFrame, base_feats: list[str],
                        save_prefix: Path | None = None) -> dict:
    """對單一走廊訓練 4 種模型家族：LGBM、CatBoost、XGBoost、Ordinal(N5)。"""
    fc = [f for f in base_feats if f not in COR_DUMMIES and float(pd.to_numeric(tr_c[f], errors="coerce").std(skipna=True) or 0) > 1e-8]
    Xtr = tr_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te_c[fc].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr_c["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr_c["travel_time_min"].astype(float).to_numpy()
    y_log = np.log1p(np.maximum(yreg_tr, 0.0))

    classes = np.unique(ytr)
    n_cls = len(classes)
    sw_bal = compute_sample_weight("balanced", y=ytr)
    cw_list = compute_class_weight("balanced", classes=classes, y=ytr).tolist()

    # --- 1. LightGBM ---
    lgb_clf_p = dict(
        objective="binary" if n_cls == 2 else "multiclass",
        n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=25,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
        random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight="balanced",
    )
    if n_cls > 2:
        lgb_clf_p["num_class"] = n_cls
    lgb_clf = lgb.LGBMClassifier(**lgb_clf_p).fit(Xtr, ytr)
    p_lgb = align_proba(lgb_clf.predict_proba(Xte), lgb_clf.classes_)

    lgb_reg_p = dict(
        objective="quantile", n_estimators=350, learning_rate=0.04, num_leaves=31,
        min_child_samples=25, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=3.0, random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    lgb_r50 = lgb.LGBMRegressor(**lgb_reg_p, alpha=0.5).fit(Xtr, y_log)
    lgb_r90 = lgb.LGBMRegressor(**lgb_reg_p, alpha=0.9).fit(Xtr, y_log)
    lgb_p50 = np.expm1(lgb_r50.predict(Xte))
    lgb_p90 = np.maximum(np.expm1(lgb_r90.predict(Xte)), lgb_p50)

    # --- 2. CatBoost (with log1p quantile!) ---
    cb_clf = CatBoostClassifier(
        loss_function="Logloss" if n_cls == 2 else "MultiClass",
        iterations=280, depth=6, learning_rate=0.04, l2_leaf_reg=4.0,
        random_seed=config.RANDOM_STATE, verbose=0, thread_count=6, class_weights=cw_list,
    ).fit(Xtr, ytr)
    p_cb = align_proba(cb_clf.predict_proba(Xte), cb_clf.classes_)

    cb_r50 = CatBoostRegressor(
        loss_function="Quantile:alpha=0.5", iterations=320, depth=6, learning_rate=0.04,
        l2_leaf_reg=4.0, random_seed=config.RANDOM_STATE, verbose=0, thread_count=6,
    ).fit(Xtr, y_log)
    cb_r90 = CatBoostRegressor(
        loss_function="Quantile:alpha=0.9", iterations=320, depth=6, learning_rate=0.04,
        l2_leaf_reg=4.0, random_seed=config.RANDOM_STATE, verbose=0, thread_count=6,
    ).fit(Xtr, y_log)
    cb_p50 = np.expm1(cb_r50.predict(Xte))
    cb_p90 = np.maximum(np.expm1(cb_r90.predict(Xte)), cb_p50)

    # --- 3. XGBoost ---
    # Map ytr to 0..n_cls-1 for XGBoost
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    ytr_idx = np.array([cls_to_idx[int(c)] for c in ytr], dtype=int)
    xgb_clf = xgb.XGBClassifier(
        objective="binary:logistic" if n_cls == 2 else "multi:softprob",
        num_class=None if n_cls == 2 else n_cls,
        n_estimators=280, max_depth=6, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.8, reg_lambda=4.0, min_child_weight=15,
        tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1, verbosity=0,
    )
    xgb_clf.fit(Xtr, ytr_idx, sample_weight=sw_bal)
    p_xgb = align_proba(xgb_clf.predict_proba(Xte), classes)

    xgb_reg_p = dict(
        objective="reg:quantileerror", n_estimators=320, max_depth=6, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.8, reg_lambda=4.0, min_child_weight=15,
        tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1, verbosity=0,
    )
    xgb_r50 = xgb.XGBRegressor(**xgb_reg_p, quantile_alpha=0.5).fit(Xtr, y_log)
    xgb_r90 = xgb.XGBRegressor(**xgb_reg_p, quantile_alpha=0.9).fit(Xtr, y_log)
    xgb_p50 = np.expm1(xgb_r50.predict(Xte))
    xgb_p90 = np.maximum(np.expm1(xgb_r90.predict(Xte)), xgb_p50)

    # --- 4. Ordinal Cumulative Classifier (for 4-class corridors) ---
    ord_models = []
    if n_cls >= 3:
        cum_probs = np.zeros((len(Xte), 3), dtype=float)
        for k_idx, thresh in enumerate((1, 2, 3)):
            yk = (ytr >= thresh).astype(int)
            if yk.sum() < 10:
                cum_probs[:, k_idx] = 0.0
                continue
            m_lgb = lgb.LGBMClassifier(
                objective="binary", n_estimators=260, learning_rate=0.04, num_leaves=31,
                min_child_samples=25, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=3.0, random_state=config.RANDOM_STATE + thresh, n_jobs=-1,
                verbose=-1, class_weight="balanced",
            ).fit(Xtr, yk)
            m_cb = CatBoostClassifier(
                loss_function="Logloss", iterations=240, depth=6, learning_rate=0.04,
                l2_leaf_reg=4.0, random_seed=config.RANDOM_STATE + thresh, verbose=0,
                thread_count=6, auto_class_weights="Balanced",
            ).fit(Xtr, yk)
            cum_probs[:, k_idx] = 0.5 * m_lgb.predict_proba(Xte)[:, 1] + 0.5 * m_cb.predict_proba(Xte)[:, 1]
            ord_models.append((thresh, m_lgb, m_cb))
        # Enforce monotonicity: P(>=1) >= P(>=2) >= P(>=3)
        cum_probs[:, 1] = np.minimum(cum_probs[:, 1], cum_probs[:, 0])
        cum_probs[:, 2] = np.minimum(cum_probs[:, 2], cum_probs[:, 1])
        p_ord = np.zeros((len(Xte), 4), dtype=float)
        p_ord[:, 0] = np.clip(1.0 - cum_probs[:, 0], 0.0, 1.0)
        p_ord[:, 1] = np.clip(cum_probs[:, 0] - cum_probs[:, 1], 0.0, 1.0)
        p_ord[:, 2] = np.clip(cum_probs[:, 1] - cum_probs[:, 2], 0.0, 1.0)
        p_ord[:, 3] = np.clip(cum_probs[:, 2], 0.0, 1.0)
        p_ord /= np.maximum(p_ord.sum(axis=1, keepdims=True), 1e-8)
    else:
        # For binary corridors, ordinal == average of LGB + CB
        p_ord = 0.5 * p_lgb + 0.5 * p_cb

    if save_prefix is not None:
        save_prefix.mkdir(parents=True, exist_ok=True)
        joblib.dump(lgb_clf, save_prefix / "lgb_clf.joblib")
        joblib.dump(lgb_r50, save_prefix / "lgb_r50.joblib")
        joblib.dump(lgb_r90, save_prefix / "lgb_r90.joblib")
        cb_clf.save_model(str(save_prefix / "cb_clf.cbm"))
        cb_r50.save_model(str(save_prefix / "cb_r50.cbm"))
        cb_r90.save_model(str(save_prefix / "cb_r90.cbm"))
        xgb_clf.save_model(str(save_prefix / "xgb_clf.json"))
        xgb_r50.save_model(str(save_prefix / "xgb_r50.json"))
        xgb_r90.save_model(str(save_prefix / "xgb_r90.json"))
        for thresh, ml, mc in ord_models:
            joblib.dump(ml, save_prefix / f"ord_lgb_ge{thresh}.joblib")
            mc.save_model(str(save_prefix / f"ord_cb_ge{thresh}.cbm"))

    return {
        "feats": fc,
        "lgb": (p_lgb, lgb_p50, lgb_p90),
        "cb": (p_cb, cb_p50, cb_p90),
        "xgb": (p_xgb, xgb_p50, xgb_p90),
        "ord": (p_ord, 0.5 * lgb_p50 + 0.5 * cb_p50, np.maximum(0.5 * lgb_p90 + 0.5 * cb_p90, 0.5 * lgb_p50 + 0.5 * cb_p50)),
    }


def run_fold_all_families(tr: pd.DataFrame, te: pd.DataFrame, safe_feats: list[str],
                          save_tag: str | None = None) -> tuple[dict, dict]:
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    families = ("lgb", "cb", "xgb", "ord")
    preds = {k: [np.zeros((n, 4)), np.zeros(n), np.zeros(n)] for k in families}
    meta = {}

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        save_dir = (MODELS_DIR / f"{save_tag}_{cor}") if save_tag else None
        out = fit_corridor_models(tr.loc[m_tr].reset_index(drop=True),
                                  te.loc[m_te].reset_index(drop=True),
                                  safe_feats, save_prefix=save_dir)
        meta[cor] = out["feats"]
        for k in families:
            p, q50, q90 = out[k]
            preds[k][0][m_te] = p
            preds[k][1][m_te] = q50
            preds[k][2][m_te] = q90

    if save_tag:
        (MODELS_DIR / f"{save_tag}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return preds, meta


def blend_predictions(preds: dict, w_cls: tuple[float, float, float, float],
                      w_reg: tuple[float, float, float]):
    p = (w_cls[0] * preds["lgb"][0] + w_cls[1] * preds["cb"][0] +
         w_cls[2] * preds["xgb"][0] + w_cls[3] * preds["ord"][0])
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-8)
    p50 = w_reg[0] * preds["lgb"][1] + w_reg[1] * preds["cb"][1] + w_reg[2] * preds["xgb"][1]
    p90 = np.maximum(w_reg[0] * preds["lgb"][2] + w_reg[1] * preds["cb"][2] + w_reg[2] * preds["xgb"][2], p50)
    return p, p50, p90


def fit_temperature(proba: np.ndarray, y_true: np.ndarray) -> float:
    logits = np.log(np.clip(proba, 1e-7, 1.0))

    def nll(T):
        s = logits / T
        s = s - s.max(axis=1, keepdims=True)
        ep = np.exp(s)
        pr = ep / ep.sum(axis=1, keepdims=True)
        return log_loss(y_true, pr, labels=CLASS_LABELS)

    res = minimize_scalar(nll, bounds=(0.3, 3.0), method="bounded")
    return float(res.x)


def apply_temperature(proba: np.ndarray, T: float) -> np.ndarray:
    logits = np.log(np.clip(proba, 1e-7, 1.0)) / T
    logits = logits - logits.max(axis=1, keepdims=True)
    ep = np.exp(logits)
    return ep / ep.sum(axis=1, keepdims=True)


def tune_holiday_thresholds(df_val: pd.DataFrame, proba_val: np.ndarray) -> dict:
    y_true = df_val["congestion_level"].astype(int).to_numpy()
    hol_arr = df_val["is_holiday_period"].fillna(0).astype(int).to_numpy()
    cor_arr = df_val["corridor_id"].to_numpy()
    thresholds: dict[str, dict[str, list[float]]] = {}

    for cor in sorted(df_val["corridor_id"].unique()):
        thresholds[cor] = {}
        for hol in (0, 1):
            mask = (cor_arr == cor) & (hol_arr == hol)
            yc, pc = y_true[mask], proba_val[mask]
            present = np.unique(yc)
            if len(present) <= 1 or len(yc) < 50:
                thresholds[cor][str(hol)] = [1.0, 1.0, 1.0, 1.0]
                continue
            best_w, best_sc = [1.0, 1.0, 1.0, 1.0], -1.0
            if set(present).issubset({0, 1}):
                for w1 in np.linspace(0.4, 1.8, 29):
                    pr = (pc * np.array([1.0, w1, 1.0, 1.0])).argmax(axis=1)
                    sc = f1_score(yc, pr, labels=[0, 1], average="macro", zero_division=0)
                    if sc > best_sc:
                        best_sc = sc
                        best_w = [1.0, round(float(w1), 4), 1.0, 1.0]
            else:
                for ws in np.linspace(0.6, 1.8, 25):
                    pr = (pc * np.array([1.0, 1.0, ws, ws])).argmax(axis=1)
                    mf1 = f1_score(yc, pr, labels=CLASS_LABELS, average="macro", zero_division=0)
                    sf1 = f1_score(yc >= 2, pr >= 2, zero_division=0)
                    sc = mf1 + 0.15 * sf1
                    if sc > best_sc:
                        best_sc = sc
                        best_w = [1.0, 1.0, round(float(ws), 4), round(float(ws), 4)]
            thresholds[cor][str(hol)] = best_w
    return thresholds


def apply_thresholds(df: pd.DataFrame, proba: np.ndarray, thresholds: dict) -> np.ndarray:
    pred = proba.argmax(axis=1).copy()
    hol_arr = df["is_holiday_period"].fillna(0).astype(int).to_numpy()
    cor_arr = df["corridor_id"].to_numpy()
    for cor, hmap in thresholds.items():
        for hstr, w in hmap.items():
            m = (cor_arr == cor) & (hol_arr == int(hstr))
            if m.sum() > 0:
                pred[m] = (proba[m] * np.asarray(w, dtype=float)).argmax(axis=1)
    return pred


def fit_conformal_p90(df_val: pd.DataFrame, p90_val: np.ndarray, alpha: float = 0.90) -> dict:
    y_reg = df_val["travel_time_min"].astype(float).to_numpy()
    hol_arr = df_val["is_holiday_period"].fillna(0).astype(int).to_numpy()
    cor_arr = df_val["corridor_id"].to_numpy()
    offsets: dict[str, dict[str, float]] = {}
    for cor in sorted(df_val["corridor_id"].unique()):
        offsets[cor] = {}
        for hol in (0, 1):
            m = (cor_arr == cor) & (hol_arr == hol)
            if m.sum() < 30:
                offsets[cor][str(hol)] = 0.0
                continue
            resid = y_reg[m] - p90_val[m]
            n = len(resid)
            q_lvl = min(1.0, np.ceil((n + 1) * alpha) / n)
            offsets[cor][str(hol)] = round(float(np.quantile(resid, q_lvl)), 4)
    return offsets


def apply_conformal_p90(df: pd.DataFrame, p50: np.ndarray, p90: np.ndarray, offsets: dict) -> np.ndarray:
    out = p90.copy()
    hol_arr = df["is_holiday_period"].fillna(0).astype(int).to_numpy()
    cor_arr = df["corridor_id"].to_numpy()
    for cor, hmap in offsets.items():
        for hstr, q in hmap.items():
            m = (cor_arr == cor) & (hol_arr == int(hstr))
            if m.sum() > 0:
                out[m] = np.maximum(p90[m] + float(q), p50[m])
    return out


def optimize_blend_weights_2025(preds25: dict, y_cls: np.ndarray, y_reg: np.ndarray):
    """在 2025 驗證集上搜尋分類與迴歸的最佳凸組合權重（步長 0.1）。"""
    best_cls_w, best_cls_sc = (0.3, 0.3, 0.2, 0.2), -1.0
    for w_l in (0.1, 0.2, 0.3, 0.4, 0.5):
        for w_c in (0.1, 0.2, 0.3, 0.4, 0.5):
            for w_x in (0.0, 0.1, 0.2, 0.3, 0.4):
                w_o = round(1.0 - w_l - w_c - w_x, 2)
                if w_o < 0.0 or w_o > 0.5:
                    continue
                p = (w_l * preds25["lgb"][0] + w_c * preds25["cb"][0] +
                     w_x * preds25["xgb"][0] + w_o * preds25["ord"][0])
                pr = p.argmax(axis=1)
                mf1 = f1_score(y_cls, pr, labels=CLASS_LABELS, average="macro", zero_division=0)
                sf1 = f1_score(y_cls >= 2, pr >= 2, zero_division=0)
                sc = mf1 + 0.1 * sf1
                if sc > best_cls_sc:
                    best_cls_sc = sc
                    best_cls_w = (w_l, w_c, w_x, w_o)

    best_reg_w, best_mae = (0.34, 0.33, 0.33), 1e9
    for r_l in np.linspace(0.0, 1.0, 11):
        for r_c in np.linspace(0.0, 1.0 - r_l, int(round((1.0 - r_l) * 10)) + 1):
            r_x = round(1.0 - r_l - r_c, 2)
            if r_x < -1e-6:
                continue
            p50 = r_l * preds25["lgb"][1] + r_c * preds25["cb"][1] + r_x * preds25["xgb"][1]
            mae = float(np.mean(np.abs(y_reg - p50)))
            if mae < best_mae:
                best_mae = mae
                best_reg_w = (round(float(r_l), 2), round(float(r_c), 2), round(float(r_x), 2))
    return best_cls_w, best_reg_w


def build_slices(df: pd.DataFrame, proba: np.ndarray, pred: np.ndarray,
                 p50: np.ndarray, p90: np.ndarray, split_name: str) -> list[dict]:
    y_cls = df["congestion_level"].astype(int).to_numpy()
    y_reg = df["travel_time_min"].astype(float).to_numpy()
    hol = df["is_holiday_period"].fillna(0).astype(int).to_numpy()
    cor_arr = df["corridor_id"].to_numpy()
    rows = []

    def add(name, m):
        if m.sum() == 0:
            return
        rows.append({"split": split_name, "slice": name, **eval_metrics(y_cls[m], proba[m], pred[m], y_reg[m], p50[m], p90[m])})

    add("OVERALL", np.ones(len(df), dtype=bool))
    add("HOLIDAY", hol == 1)
    add("NON_HOLIDAY", hol == 0)
    for cor in sorted(df["corridor_id"].unique()):
        add(f"corridor:{cor}", cor_arr == cor)
        add(f"corridor:{cor}|HOLIDAY", (cor_arr == cor) & (hol == 1))
    for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋", "ev_國慶"):
        if ev in df.columns and df[ev].sum() > 0:
            add(f"event:{ev}", df[ev].to_numpy() == 1)
    return rows


def main():
    t0 = time.perf_counter()
    splits_raw = {tag: o2.load_split(tag) for tag in ("2024", "2025", "2026")}
    splits = {tag: (add_deterministic_dayoff(tr), add_deterministic_dayoff(te))
              for tag, (tr, te) in splits_raw.items()}
    safe_feats = get_schema_safe_features(list(splits.values()))
    print(f"Schema-safe features across 2024/2025/2026: {len(safe_feats)}", flush=True)

    # --- 1. Run 2025 validation first to select blend weights, T, thresholds, CQR ---
    print("\n=== Fold 2025 (Validation & Calibration Fit) ===", flush=True)
    tr25, te25 = splits["2025"]
    y25_c, y25_r = te25["congestion_level"].astype(int).to_numpy(), te25["travel_time_min"].astype(float).to_numpy()
    preds25, _ = run_fold_all_families(tr25, te25, safe_feats, save_tag=None)

    w_cls, w_reg = optimize_blend_weights_2025(preds25, y25_c, y25_r)
    print(f"  Selected Blend Weights on 2025: cls(LGB,CB,XGB,ORD)={w_cls}, reg(LGB,CB,XGB)={w_reg}", flush=True)

    p25_ens, p50_25_ens, p90_25_ens = blend_predictions(preds25, w_cls, w_reg)
    temp_T = fit_temperature(p25_ens, y25_c)
    p25_cal = apply_temperature(p25_ens, temp_T)
    thresholds = tune_holiday_thresholds(te25, p25_cal)
    cqr_offsets = fit_conformal_p90(te25, p90_25_ens, alpha=0.90)
    print(f"  Temperature T={temp_T:.4f}", flush=True)

    # --- 2. Run 2024 and 2026 folds (strictly applying 2025-fit calibration to 2026!) ---
    all_rows = []
    slice_rows = []

    for tag in ("2024", "2025", "2026"):
        print(f"\n=== Evaluating Fold {tag} ===", flush=True)
        tr, te = splits[tag]
        yc, yr = te["congestion_level"].astype(int).to_numpy(), te["travel_time_min"].astype(float).to_numpy()

        # Baselines
        p_h, pr_h, q50_h, q90_h = predict_hist_baseline(tr, te)
        all_rows.append({"fold": tag, "model": "0_Hist_Baseline", **eval_metrics(yc, p_h, pr_h, yr, q50_h, q90_h)})

        p_u, pr_u, q50_u, q90_u = fit_predict_unified_lgb(tr, te, safe_feats)
        all_rows.append({"fold": tag, "model": "1_Unified_LGBM", **eval_metrics(yc, p_u, pr_u, yr, q50_u, q90_u)})

        # Per-corridor families
        if tag == "2025":
            preds = preds25
        else:
            save_tag = "v4_final_2023_2025" if tag == "2026" else None
            preds, _ = run_fold_all_families(tr, te, safe_feats, save_tag=save_tag)

        for label, key in (("2_PerCorr_LGBM", "lgb"), ("3_PerCorr_CatBoost", "cb"),
                           ("4_PerCorr_XGBoost", "xgb"), ("5_PerCorr_Ordinal", "ord")):
            p, q50, q90 = preds[key]
            m = eval_metrics(yc, p, p.argmax(axis=1), yr, q50, q90)
            all_rows.append({"fold": tag, "model": label, **m})
            print(f"  {tag} {label:<20}: F1={m['macro_f1']:.4f} SevRec={m['severe_recall']:.4f} "
                  f"SevPrec={m['severe_precision']:.4f} MAE={m['p50_mae']:.2f} MAPE={m['p50_mape_pct']:.2f}% P90Cov={m['p90_coverage']:.3f}", flush=True)

        # V4 Ensemble Raw
        p_ens, q50_ens, q90_ens = blend_predictions(preds, w_cls, w_reg)
        m_ens = eval_metrics(yc, p_ens, p_ens.argmax(axis=1), yr, q50_ens, q90_ens)
        all_rows.append({"fold": tag, "model": "6_V4_Ensemble_Raw", **m_ens})
        print(f"  {tag} {'6_V4_Ensemble_Raw':<20}: F1={m_ens['macro_f1']:.4f} SevRec={m_ens['severe_recall']:.4f} "
              f"SevPrec={m_ens['severe_precision']:.4f} MAE={m_ens['p50_mae']:.2f} MAPE={m_ens['p50_mape_pct']:.2f}% P90Cov={m_ens['p90_coverage']:.3f}", flush=True)

        # V4 Final (Calibrated + Holiday Thresholds + CQR)
        p_cal = apply_temperature(p_ens, temp_T)
        pr_fin = apply_thresholds(te, p_cal, thresholds)
        q90_fin = apply_conformal_p90(te, q50_ens, q90_ens, cqr_offsets)
        m_fin = eval_metrics(yc, p_cal, pr_fin, yr, q50_ens, q90_fin)
        all_rows.append({"fold": tag, "model": "7_V4_Final_Calib_CQR", **m_fin})
        print(f"  {tag} {'7_V4_Final_Calib_CQR':<20}: F1={m_fin['macro_f1']:.4f} SevRec={m_fin['severe_recall']:.4f} "
              f"SevPrec={m_fin['severe_precision']:.4f} LL={m_fin['log_loss']:.4f} ECE={m_fin['ece']:.4f} "
              f"MAE={m_fin['p50_mae']:.2f} MAPE={m_fin['p50_mape_pct']:.2f}% P90Cov={m_fin['p90_coverage']:.3f}", flush=True)

        slice_rows.extend(build_slices(te, p_cal, pr_fin, q50_ens, q90_fin, f"fold_{tag}"))

        # Save detailed predictions (for Bootstrap, Error Analysis, Case Studies, Figures)
        outp = pd.DataFrame({
            "date": te["date"].dt.strftime("%Y-%m-%d"),
            "corridor_id": te["corridor_id"],
            "time_slot_15m": te["time_slot_15m"],
            "is_holiday_period": te["is_holiday_period"].fillna(0).astype(int),
            "y_true_class": yc,
            "y_true_tt": yr,
            "pred_hist_cls": pr_h, "p50_hist": q50_h, "p90_hist": q90_h,
            "pred_unif_cls": pr_u, "p50_unif": q50_u, "p90_unif": q90_u,
            "pred_v4_cls": pr_fin, "p50_v4": q50_ens, "p90_v4": q90_fin,
        })
        for c in range(4):
            outp[f"prob_v4_c{c}"] = p_cal[:, c]
            outp[f"prob_unif_c{c}"] = p_u[:, c]
        for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋", "ev_國慶"):
            if ev in te.columns:
                outp[ev] = te[ev].fillna(0).astype(int)
        outp.to_csv(OUT / f"predictions_{tag}_v4.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(all_rows).to_csv(OUT / "walk_forward_v4.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(slice_rows).to_csv(OUT / "slices_all_v4.csv", index=False, encoding="utf-8-sig")
    cfg = {
        "n_safe_features": len(safe_feats),
        "safe_features": safe_feats,
        "blend_weights_cls_lgb_cb_xgb_ord": list(w_cls),
        "blend_weights_reg_lgb_cb_xgb": list(w_reg),
        "temperature_T": temp_T,
        "holiday_thresholds": thresholds,
        "conformal_p90_offsets": cqr_offsets,
    }
    (OUT / "v4_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAll 3 folds complete in {time.perf_counter() - t0:.1f}s. Saved to {OUT}")


if __name__ == "__main__":
    main()
