# -*- coding: utf-8 -*-
"""V3 正式研究與訓練管線（Schema-Aligned）：
修正 2026 外部特徵整欄缺失（Trends / is_day_off / 交管規則）造成的分佈偏移，
並在「統一可用特徵合約（C+CAL+STRUCT）」下比較：
  1. Unified LGBM (baseline)
  2. Per-Corridor LGBM (balanced clf + log1p quantile reg)
  3. Per-Corridor CatBoost (balanced clf + quantile reg)
  4. Per-Corridor Ensemble (CatBoost + LGBM balanced clf; CatBoost + LGBM-log1p reg)
  5. Per-Corridor Ensemble + Regularized Holiday Thresholds + Conformal P90

嚴格時序防洩漏：
  - 2025 validation (train 2023-2024, val 2025)：比較架構、調整節假日閾值與 P90 conformal offset。
  - 2026 holdout (train 2023-2025, test 2026)：套用 2025 調出的閾值與 P90 offset 做最終外部驗證。
輸出至 outputs/optimized_v3/。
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
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import optimize_v2 as o2  # noqa: E402

OUT = ROOT / "outputs" / "optimized_v3"
MODELS_DIR = OUT / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_LABELS = [0, 1, 2, 3]
V3_CANDIDATES = o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS
COR_DUMMIES = {"cor_N1_SB", "cor_N5_NB", "cor_N5_SB", "cor_N1_NB", "cor_N3_NB", "cor_N3_SB"}


def select_schema_aligned_features(train: pd.DataFrame, test: pd.DataFrame,
                                   candidates: list[str],
                                   drop_cor_dummies: bool = False) -> list[str]:
    """保留 train 與 test 皆有足夠非空值、且在 train 上非零變異的特徵。"""
    out = []
    for f in candidates:
        if drop_cor_dummies and f in COR_DUMMIES:
            continue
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


def align_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    full = np.zeros((len(proba), 4), dtype=float)
    for i, c in enumerate(classes):
        full[:, int(c)] = proba[:, i]
    s = full.sum(axis=1, keepdims=True)
    return np.divide(full, np.where(s > 0, s, 1.0))


def eval_metrics(y_cls: np.ndarray, proba: np.ndarray, pred: np.ndarray,
                 y_reg: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> dict:
    p_norm = np.clip(proba, 1e-7, 1.0)
    p_norm = p_norm / p_norm.sum(axis=1, keepdims=True)
    one_hot = np.eye(4, dtype=float)[y_cls]
    mape = float(np.mean(np.abs(y_reg - p50) / np.maximum(y_reg, 1.0)) * 100.0)
    err = y_reg - p90
    pinball90 = float(np.mean(np.where(err >= 0, 0.9 * err, -0.1 * err)))
    has_severe = int((y_cls >= 2).sum()) > 0
    return {
        "n": int(len(y_cls)),
        "macro_f1": float(f1_score(y_cls, pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "severe_recall": float(recall_score(y_cls >= 2, pred >= 2, zero_division=0)) if has_severe else np.nan,
        "severe_precision": float(precision_score(y_cls >= 2, pred >= 2, zero_division=0)) if has_severe else np.nan,
        "log_loss": float(log_loss(y_cls, p_norm, labels=CLASS_LABELS)),
        "brier": float(np.mean(np.sum((p_norm - one_hot) ** 2, axis=1))),
        "p50_mae": float(np.mean(np.abs(y_reg - p50))),
        "p50_mape_pct": mape,
        "p90_coverage": float(np.mean(y_reg <= p90)),
        "p90_width": float(np.mean(p90 - p50)),
        "p90_pinball": pinball90,
    }


def fit_predict_unified_lgb(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]):
    res = o2.fit_predict_lgb(tr, te, feats, o2.DEFAULT_PARAMS, o2.REG_BASE, class_weight="balanced")
    return res["proba"], res["pred"], res["p50"], res["p90"]


def fit_corridor_lgb(tr_c: pd.DataFrame, te_c: pd.DataFrame, feats: list[str],
                     use_log_target: bool = True, balanced_cw: bool = True):
    Xtr = tr_c[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te_c[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr_c["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr_c["travel_time_min"].astype(float).to_numpy()

    classes = np.unique(ytr)
    cw = "balanced" if balanced_cw else None
    clf_params = dict(
        objective="binary" if len(classes) == 2 else "multiclass",
        n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=25,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
        random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1, class_weight=cw,
    )
    if len(classes) > 2:
        clf_params["num_class"] = len(classes)
    clf = lgb.LGBMClassifier(**clf_params).fit(Xtr, ytr)
    proba = align_proba(clf.predict_proba(Xte), clf.classes_)

    y_t = np.log1p(np.maximum(yreg_tr, 0.0)) if use_log_target else yreg_tr
    reg_common = dict(
        objective="quantile", n_estimators=350, learning_rate=0.04,
        num_leaves=31, min_child_samples=25, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=3.0, random_state=config.RANDOM_STATE,
        n_jobs=-1, verbose=-1,
    )
    reg50 = lgb.LGBMRegressor(**reg_common, alpha=0.5).fit(Xtr, y_t)
    reg90 = lgb.LGBMRegressor(**reg_common, alpha=0.9).fit(Xtr, y_t)
    p50 = np.asarray(reg50.predict(Xte), dtype=float)
    p90 = np.asarray(reg90.predict(Xte), dtype=float)
    if use_log_target:
        p50 = np.expm1(p50)
        p90 = np.expm1(p90)
    p90 = np.maximum(p90, p50)
    return {"feats": feats, "clf": clf, "reg50": reg50, "reg90": reg90, "proba": proba, "p50": p50, "p90": p90}


def fit_corridor_catboost(tr_c: pd.DataFrame, te_c: pd.DataFrame, feats: list[str],
                          balanced_cw: bool = True):
    Xtr = tr_c[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    Xte = te_c[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    ytr = tr_c["congestion_level"].astype(int).to_numpy()
    yreg_tr = tr_c["travel_time_min"].astype(float).to_numpy()

    classes = np.unique(ytr)
    cw = compute_class_weight("balanced", classes=classes, y=ytr).tolist() if balanced_cw else None
    clf = CatBoostClassifier(
        loss_function="Logloss" if len(classes) == 2 else "MultiClass",
        iterations=250, depth=6, learning_rate=0.04, l2_leaf_reg=4.0,
        random_seed=config.RANDOM_STATE, verbose=0, thread_count=6, class_weights=cw,
    ).fit(Xtr, ytr)
    proba = align_proba(clf.predict_proba(Xte), clf.classes_)

    reg50 = CatBoostRegressor(
        loss_function="Quantile:alpha=0.5", iterations=300, depth=6, learning_rate=0.04,
        l2_leaf_reg=4.0, random_seed=config.RANDOM_STATE, verbose=0, thread_count=6,
    ).fit(Xtr, yreg_tr)
    reg90 = CatBoostRegressor(
        loss_function="Quantile:alpha=0.9", iterations=300, depth=6, learning_rate=0.04,
        l2_leaf_reg=4.0, random_seed=config.RANDOM_STATE, verbose=0, thread_count=6,
    ).fit(Xtr, yreg_tr)
    p50 = np.asarray(reg50.predict(Xte), dtype=float)
    p90 = np.maximum(np.asarray(reg90.predict(Xte), dtype=float), p50)
    return {"feats": feats, "clf": clf, "reg50": reg50, "reg90": reg90, "proba": proba, "p50": p50, "p90": p90}


def run_per_corridor(tr: pd.DataFrame, te: pd.DataFrame, base_feats: list[str], model_kind: str):
    corridors = sorted(te["corridor_id"].unique())
    n = len(te)
    proba_all = np.zeros((n, 4), dtype=float)
    p50_all = np.zeros(n, dtype=float)
    p90_all = np.zeros(n, dtype=float)
    fitted = {}

    for cor in corridors:
        m_tr = tr["corridor_id"].to_numpy() == cor
        m_te = te["corridor_id"].to_numpy() == cor
        tr_c = tr.loc[m_tr].reset_index(drop=True)
        te_c = te.loc[m_te].reset_index(drop=True)
        feats_c = select_schema_aligned_features(tr_c, te_c, base_feats, drop_cor_dummies=True)

        if model_kind == "lgb_bal":
            out = fit_corridor_lgb(tr_c, te_c, feats_c, use_log_target=True, balanced_cw=True)
        elif model_kind == "cb_bal":
            out = fit_corridor_catboost(tr_c, te_c, feats_c, balanced_cw=True)
        elif model_kind == "cb_unw":
            out = fit_corridor_catboost(tr_c, te_c, feats_c, balanced_cw=False)
        elif model_kind == "ensemble_bal":
            o_lgb = fit_corridor_lgb(tr_c, te_c, feats_c, use_log_target=True, balanced_cw=True)
            o_cb = fit_corridor_catboost(tr_c, te_c, feats_c, balanced_cw=True)
            p50 = 0.5 * o_lgb["p50"] + 0.5 * o_cb["p50"]
            p90 = np.maximum(0.5 * o_lgb["p90"] + 0.5 * o_cb["p90"], p50)
            out = {
                "feats": feats_c, "lgb": o_lgb, "cb": o_cb,
                "proba": 0.5 * o_lgb["proba"] + 0.5 * o_cb["proba"],
                "p50": p50, "p90": p90,
            }
        else:
            raise ValueError(model_kind)

        proba_all[m_te] = out["proba"]
        p50_all[m_te] = out["p50"]
        p90_all[m_te] = out["p90"]
        fitted[cor] = out

    return proba_all, proba_all.argmax(axis=1), p50_all, p90_all, fitted


def tune_regularized_holiday_thresholds(df_val: pd.DataFrame, proba_val: np.ndarray) -> dict:
    """低自由度、防過擬合的節假日閾值調整（在 2025 val 上 fit）：
    - 二分類走廊 (N1/N3)：僅調單一參數 w1 (class 1 權重) ∈ [0.4, 1.8]
    - 四分類走廊 (N5)：僅調單一參數 w_sev (class 2,3 共同權重) ∈ [0.6, 1.8]
    分 is_holiday_period ∈ {0, 1} 獨立調整，避免高維搜尋過擬合。
    """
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

            best_w = [1.0, 1.0, 1.0, 1.0]
            best_sc = -1.0
            if set(present).issubset({0, 1}):
                for w1 in np.linspace(0.4, 1.8, 29):
                    w = np.array([1.0, float(w1), 1.0, 1.0])
                    pr = (pc * w).argmax(axis=1)
                    sc = f1_score(yc, pr, labels=[0, 1], average="macro", zero_division=0)
                    if sc > best_sc:
                        best_sc = sc
                        best_w = [1.0, round(float(w1), 4), 1.0, 1.0]
            else:
                for ws in np.linspace(0.6, 1.8, 25):
                    w = np.array([1.0, 1.0, float(ws), float(ws)])
                    pr = (pc * w).argmax(axis=1)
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
    for cor, hol_map in thresholds.items():
        for hol_str, w_list in hol_map.items():
            mask = (cor_arr == cor) & (hol_arr == int(hol_str))
            if mask.sum() == 0:
                continue
            pred[mask] = (proba[mask] * np.asarray(w_list, dtype=float)).argmax(axis=1)
    return pred


def fit_conformal_p90_offsets(df_val: pd.DataFrame, p90_val: np.ndarray, target_alpha: float = 0.90) -> dict:
    y_reg = df_val["travel_time_min"].astype(float).to_numpy()
    hol_arr = df_val["is_holiday_period"].fillna(0).astype(int).to_numpy()
    cor_arr = df_val["corridor_id"].to_numpy()
    offsets: dict[str, dict[str, float]] = {}
    for cor in sorted(df_val["corridor_id"].unique()):
        offsets[cor] = {}
        for hol in (0, 1):
            mask = (cor_arr == cor) & (hol_arr == hol)
            if mask.sum() < 30:
                offsets[cor][str(hol)] = 0.0
                continue
            resid = y_reg[mask] - p90_val[mask]
            n = len(resid)
            q_level = min(1.0, np.ceil((n + 1) * target_alpha) / n)
            offsets[cor][str(hol)] = round(float(np.quantile(resid, q_level)), 4)
    return offsets


def apply_conformal_p90(df: pd.DataFrame, p50: np.ndarray, p90: np.ndarray, offsets: dict) -> np.ndarray:
    p90_cal = p90.copy()
    hol_arr = df["is_holiday_period"].fillna(0).astype(int).to_numpy()
    cor_arr = df["corridor_id"].to_numpy()
    for cor, hol_map in offsets.items():
        for hol_str, q_hat in hol_map.items():
            mask = (cor_arr == cor) & (hol_arr == int(hol_str))
            if mask.sum() == 0:
                continue
            p90_cal[mask] = np.maximum(p90[mask] + float(q_hat), p50[mask])
    return p90_cal


def slice_metrics_table(df: pd.DataFrame, proba: np.ndarray, pred: np.ndarray,
                        p50: np.ndarray, p90: np.ndarray, split_name: str) -> list[dict]:
    y_cls = df["congestion_level"].astype(int).to_numpy()
    y_reg = df["travel_time_min"].astype(float).to_numpy()
    hol = df["is_holiday_period"].fillna(0).astype(int).to_numpy()
    cor_arr = df["corridor_id"].to_numpy()
    rows = []

    def add_slice(label, mask):
        m = eval_metrics(y_cls[mask], proba[mask], pred[mask], y_reg[mask], p50[mask], p90[mask])
        rows.append({"split": split_name, "slice": label, **m})

    add_slice("OVERALL", np.ones(len(df), dtype=bool))
    add_slice("HOLIDAY (is_holiday=1)", hol == 1)
    add_slice("NON-HOLIDAY (is_holiday=0)", hol == 0)
    for cor in sorted(df["corridor_id"].unique()):
        add_slice(f"corridor:{cor}", cor_arr == cor)
        add_slice(f"corridor:{cor}|HOLIDAY", (cor_arr == cor) & (hol == 1))
    return rows


def save_ensemble_models(fitted: dict, tag: str):
    meta = {}
    for cor, obj in fitted.items():
        cor_dir = MODELS_DIR / f"{tag}_{cor}"
        cor_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj["lgb"]["clf"], cor_dir / "lgb_clf.joblib")
        joblib.dump(obj["lgb"]["reg50"], cor_dir / "lgb_reg50.joblib")
        joblib.dump(obj["lgb"]["reg90"], cor_dir / "lgb_reg90.joblib")
        obj["cb"]["clf"].save_model(str(cor_dir / "cb_clf.cbm"))
        obj["cb"]["reg50"].save_model(str(cor_dir / "cb_reg50.cbm"))
        obj["cb"]["reg90"].save_model(str(cor_dir / "cb_reg90.cbm"))
        meta[cor] = {"features": obj["feats"]}
    (MODELS_DIR / f"{tag}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                vals.append("—" if np.isnan(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def write_report(df_comp: pd.DataFrame, df_slices: pd.DataFrame, safe_feats: list[str],
                 thresholds: dict, offsets: dict):
    s26 = df_slices[df_slices["split"] == "2026_holdout"]
    lines = [
        "# V3 分走廊模型 + 節假日閾值 + Conformal P90 驗證報告",
        "",
        "## 1. 關鍵診斷",
        "- **P50 MAE 4.17 → 10.75 的原因**：非迴歸崩壞，而是資料集由舊版 3 走廊切換為新版 6 條全線走廊（國1/國3 全長約 240–258 分鐘，國5 約 24–29 分鐘）。跨 6 走廊 MAE ~9.7 分鐘對應相對誤差 MAPE 6.74%。",
        "- **2026 外部特徵缺口**：`v2_test_2026.parquet` 中 Google Trends、`is_day_off`、`min_to_hov_release` 等 18 欄為 100% NaN。本管線改採 train/test 共用有效特徵合約（共 "
        f"{len(safe_feats)} 欄），消除訓練與推論 schema 偏移。",
        "",
        "## 2. 2025 驗證集與 2026 Holdout 模型比較",
        "",
        _df_to_md(df_comp[["fold", "model", "macro_f1", "severe_recall", "severe_precision",
                           "p50_mae", "p50_mape_pct", "p90_coverage", "p90_width"]]),
        "",
        "## 3. 2026 Holdout 分切片表現（PerCorr_ensemble_bal + TunedThr + ConfP90）",
        "",
        _df_to_md(s26[["slice", "n", "macro_f1", "severe_recall", "severe_precision",
                       "p50_mae", "p50_mape_pct", "p90_coverage", "p90_width"]]),
        "",
        "## 4. 2025 驗證集學得之節假日閾值與 P90 Conformal 位移量",
        "```json",
        json.dumps({"thresholds": thresholds, "conformal_p90_offsets": offsets}, indent=2, ensure_ascii=False),
        "```",
    ]
    (OUT / "report_v3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    t0 = time.perf_counter()
    tr25, te25 = o2.load_split("2025")
    tr26, te26 = o2.load_split("2026")

    # 取得 2025 與 2026 皆可用的 production-safe 特徵清單
    f25 = set(select_schema_aligned_features(tr25, te25, V3_CANDIDATES, drop_cor_dummies=False))
    f26 = set(select_schema_aligned_features(tr26, te26, V3_CANDIDATES, drop_cor_dummies=False))
    safe_feats = [f for f in V3_CANDIDATES if f in f25 and f in f26]
    print(f"Schema-aligned production-safe features: {len(safe_feats)}", flush=True)

    y25_cls, y25_reg = te25["congestion_level"].astype(int).to_numpy(), te25["travel_time_min"].astype(float).to_numpy()
    y26_cls, y26_reg = te26["congestion_level"].astype(int).to_numpy(), te26["travel_time_min"].astype(float).to_numpy()

    comp_rows = []
    cache_25 = {}

    print("\n=== Step 1: 2025 Validation (train 2023-2024, val 2025) ===", flush=True)
    t = time.perf_counter()
    pr_u, pd_u, p50_u, p90_u = fit_predict_unified_lgb(tr25, te25, safe_feats)
    m_u = eval_metrics(y25_cls, pr_u, pd_u, y25_reg, p50_u, p90_u)
    comp_rows.append({"fold": "2025", "model": "Unified_LGBM_bal", "sec": round(time.perf_counter() - t, 1), **m_u})
    print(f"  Unified_LGBM_bal : F1={m_u['macro_f1']:.4f} SevRec={m_u['severe_recall']:.4f} "
          f"SevPrec={m_u['severe_precision']:.4f} MAE={m_u['p50_mae']:.2f} MAPE={m_u['p50_mape_pct']:.2f}% P90Cov={m_u['p90_coverage']:.3f}", flush=True)

    for kind in ("lgb_bal", "cb_unw", "cb_bal", "ensemble_bal"):
        t = time.perf_counter()
        pr, pd_c, p50, p90, _ = run_per_corridor(tr25, te25, safe_feats, kind)
        m = eval_metrics(y25_cls, pr, pd_c, y25_reg, p50, p90)
        comp_rows.append({"fold": "2025", "model": f"PerCorr_{kind}", "sec": round(time.perf_counter() - t, 1), **m})
        cache_25[kind] = (pr, pd_c, p50, p90)
        print(f"  PerCorr_{kind:<9}: F1={m['macro_f1']:.4f} SevRec={m['severe_recall']:.4f} "
              f"SevPrec={m['severe_precision']:.4f} MAE={m['p50_mae']:.2f} MAPE={m['p50_mape_pct']:.2f}% P90Cov={m['p90_coverage']:.3f}", flush=True)

    print("\n=== Step 2: Regularized Holiday Thresholds & Conformal P90 (fit on 2025 val) ===", flush=True)
    pr25, _, p50_25, p90_25 = cache_25["ensemble_bal"]
    thresholds = tune_regularized_holiday_thresholds(te25, pr25)
    offsets = fit_conformal_p90_offsets(te25, p90_25, target_alpha=0.90)
    pred25_tuned = apply_thresholds(te25, pr25, thresholds)
    p90_25_cal = apply_conformal_p90(te25, p50_25, p90_25, offsets)
    m25_t = eval_metrics(y25_cls, pr25, pred25_tuned, y25_reg, p50_25, p90_25_cal)
    comp_rows.append({"fold": "2025", "model": "PerCorr_ensemble_bal+Tuned+ConfP90", "sec": 0.0, **m25_t})
    print(f"  2025 Val Tuned   : F1={m25_t['macro_f1']:.4f} SevRec={m25_t['severe_recall']:.4f} "
          f"SevPrec={m25_t['severe_precision']:.4f} MAE={m25_t['p50_mae']:.2f} MAPE={m25_t['p50_mape_pct']:.2f}% P90Cov={m25_t['p90_coverage']:.3f}", flush=True)

    (OUT / "thresholds_v3.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (OUT / "conformal_offsets_v3.json").write_text(json.dumps(offsets, indent=2), encoding="utf-8")

    print("\n=== Step 3: 2026 Holdout Validation (train 2023-2025, test 2026) ===", flush=True)
    t = time.perf_counter()
    pr26_u, pd26_u, p50_26_u, p90_26_u = fit_predict_unified_lgb(tr26, te26, safe_feats)
    m26_u = eval_metrics(y26_cls, pr26_u, pd26_u, y26_reg, p50_26_u, p90_26_u)
    comp_rows.append({"fold": "2026", "model": "Unified_LGBM_bal", "sec": round(time.perf_counter() - t, 1), **m26_u})
    print(f"  2026 Unified_LGB : F1={m26_u['macro_f1']:.4f} SevRec={m26_u['severe_recall']:.4f} "
          f"SevPrec={m26_u['severe_precision']:.4f} MAE={m26_u['p50_mae']:.2f} MAPE={m26_u['p50_mape_pct']:.2f}% P90Cov={m26_u['p90_coverage']:.3f}", flush=True)

    t = time.perf_counter()
    pr26_cb, pd26_cb, p50_26_cb, p90_26_cb, _ = run_per_corridor(tr26, te26, safe_feats, "cb_bal")
    m26_cb = eval_metrics(y26_cls, pr26_cb, pd26_cb, y26_reg, p50_26_cb, p90_26_cb)
    comp_rows.append({"fold": "2026", "model": "PerCorr_cb_bal", "sec": round(time.perf_counter() - t, 1), **m26_cb})
    print(f"  2026 PerCorr_cb  : F1={m26_cb['macro_f1']:.4f} SevRec={m26_cb['severe_recall']:.4f} "
          f"SevPrec={m26_cb['severe_precision']:.4f} MAE={m26_cb['p50_mae']:.2f} MAPE={m26_cb['p50_mape_pct']:.2f}% P90Cov={m26_cb['p90_coverage']:.3f}", flush=True)

    t = time.perf_counter()
    pr26, pd26_raw, p50_26, p90_26_raw, fitted26 = run_per_corridor(tr26, te26, safe_feats, "ensemble_bal")
    m26_raw = eval_metrics(y26_cls, pr26, pd26_raw, y26_reg, p50_26, p90_26_raw)
    comp_rows.append({"fold": "2026", "model": "PerCorr_ensemble_bal", "sec": round(time.perf_counter() - t, 1), **m26_raw})
    print(f"  2026 EnsembleRaw : F1={m26_raw['macro_f1']:.4f} SevRec={m26_raw['severe_recall']:.4f} "
          f"SevPrec={m26_raw['severe_precision']:.4f} MAE={m26_raw['p50_mae']:.2f} MAPE={m26_raw['p50_mape_pct']:.2f}% P90Cov={m26_raw['p90_coverage']:.3f}", flush=True)

    pred26_tuned = apply_thresholds(te26, pr26, thresholds)
    p90_26_cal = apply_conformal_p90(te26, p50_26, p90_26_raw, offsets)
    m26_t = eval_metrics(y26_cls, pr26, pred26_tuned, y26_reg, p50_26, p90_26_cal)
    comp_rows.append({"fold": "2026", "model": "PerCorr_ensemble_bal+Tuned+ConfP90", "sec": 0.0, **m26_t})
    print(f"  2026 Tuned+Conf  : F1={m26_t['macro_f1']:.4f} SevRec={m26_t['severe_recall']:.4f} "
          f"SevPrec={m26_t['severe_precision']:.4f} MAE={m26_t['p50_mae']:.2f} MAPE={m26_t['p50_mape_pct']:.2f}% P90Cov={m26_t['p90_coverage']:.3f}", flush=True)

    save_ensemble_models(fitted26, "v3_final_2023_2025")

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(OUT / "metrics_v3_comparison.csv", index=False, encoding="utf-8-sig")

    slices = (
        slice_metrics_table(te25, pr25, pred25_tuned, p50_25, p90_25_cal, "2025_val")
        + slice_metrics_table(te26, pr26, pred26_tuned, p50_26, p90_26_cal, "2026_holdout")
    )
    df_slices = pd.DataFrame(slices)
    df_slices.to_csv(OUT / "metrics_2026_v3_slices.csv", index=False, encoding="utf-8-sig")

    for tag, df_te, proba, pred, p50, p90 in (
        ("2025", te25, pr25, pred25_tuned, p50_25, p90_25_cal),
        ("2026", te26, pr26, pred26_tuned, p50_26, p90_26_cal),
    ):
        outp = pd.DataFrame({
            "date": df_te["date"].dt.strftime("%Y-%m-%d"),
            "corridor_id": df_te["corridor_id"],
            "time_slot_15m": df_te["time_slot_15m"],
            "is_holiday_period": df_te["is_holiday_period"].fillna(0).astype(int),
            "y_true_class": df_te["congestion_level"].astype(int),
            "y_pred_class": pred,
            "y_true_tt": df_te["travel_time_min"].astype(float),
            "p50": p50,
            "p90": p90,
        })
        for c in range(4):
            outp[f"prob_class_{c}"] = proba[:, c]
        outp.to_csv(OUT / f"predictions_{tag}_v3.csv", index=False, encoding="utf-8-sig")

    write_report(df_comp, df_slices, safe_feats, thresholds, offsets)

    print("\n=== 2026 Holdout Slices (PerCorr_ensemble_bal+Tuned+ConfP90) ===")
    s26 = df_slices[df_slices["split"] == "2026_holdout"][
        ["slice", "n", "macro_f1", "severe_recall", "severe_precision", "p50_mae", "p50_mape_pct", "p90_coverage", "p90_width"]
    ]
    print(s26.to_string(index=False))
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
