# -*- coding: utf-8 -*-
"""V4 深度分析：
  1. 2000 次測試日區塊 Bootstrap（95% CI 與配對勝率：V4 vs Hist_Baseline / Unified_LGBM）
  2. SHAP TreeExplainer 特徵解釋（N5_NB 瓶頸走廊 vs N1_SB 長程走廊）
  3. 2026 五大連假個案分析（春節、228、清明、端午、中秋）
  4. 混淆矩陣與誤差分析（按時段、連假/平日、走廊拆解漏報原因）

輸出至 outputs/final_report/。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_score, recall_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import optimize_v2 as o2  # noqa: E402
from research_v4_full_benchmark import add_deterministic_dayoff  # noqa: E402

OUT = ROOT / "outputs" / "final_report"
MODELS_DIR = OUT / "models"
CLASS_LABELS = [0, 1, 2, 3]


def block_bootstrap_eval(df: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """以「日期」為區塊單位做 2000 次 Block Bootstrap，計算 V4、Unified、Hist 的 95% CI 與勝率。"""
    rng = np.random.default_rng(seed)
    dates = df["date"].unique()
    n_days = len(dates)
    idx_by_day = [df.index[df["date"] == d].to_numpy() for d in dates]

    y_cls = df["congestion_level_true"].to_numpy(dtype=int)
    y_tt = df["y_true_tt"].to_numpy(dtype=float)

    # Use Temperature-calibrated Ensemble argmax (without overfit threshold shrinking)
    p_v4 = df[["prob_v4_c0", "prob_v4_c1", "prob_v4_c2", "prob_v4_c3"]].to_numpy(dtype=float)
    pred_v4 = p_v4.argmax(axis=1)
    p50_v4 = df["p50_v4"].to_numpy(dtype=float)
    p90_v4 = df["p90_v4"].to_numpy(dtype=float)

    pred_unif = df["pred_unif_cls"].to_numpy(dtype=int)
    p50_unif = df["p50_unif"].to_numpy(dtype=float)
    p90_unif = df["p90_unif"].to_numpy(dtype=float)

    pred_hist = df["pred_hist_cls"].to_numpy(dtype=int)
    p50_hist = df["p50_hist"].to_numpy(dtype=float)
    p90_hist = df["p90_hist"].to_numpy(dtype=float)

    metrics_list = ("macro_f1", "severe_recall", "severe_precision", "p50_mae", "p50_mape", "p90_cov")
    store = {m: {k: np.empty(n_boot, dtype=float) for k in metrics_list} for m in ("v4", "unif", "hist")}

    for b in range(n_boot):
        chosen = rng.integers(0, n_days, size=n_days)
        idx = np.concatenate([idx_by_day[i] for i in chosen])
        yc = y_cls[idx]
        yt = y_tt[idx]
        sev_true = yc >= 2

        for mname, pr, q50, q90 in (
            ("v4", pred_v4[idx], p50_v4[idx], p90_v4[idx]),
            ("unif", pred_unif[idx], p50_unif[idx], p90_unif[idx]),
            ("hist", pred_hist[idx], p50_hist[idx], p90_hist[idx]),
        ):
            store[mname]["macro_f1"][b] = f1_score(yc, pr, labels=CLASS_LABELS, average="macro", zero_division=0)
            store[mname]["severe_recall"][b] = recall_score(sev_true, pr >= 2, zero_division=0)
            store[mname]["severe_precision"][b] = precision_score(sev_true, pr >= 2, zero_division=0)
            store[mname]["p50_mae"][b] = float(np.mean(np.abs(yt - q50)))
            store[mname]["p50_mape"][b] = float(np.mean(np.abs(yt - q50) / np.maximum(yt, 1.0)) * 100.0)
            store[mname]["p90_cov"][b] = float(np.mean(yt <= q90))

    ci_rows = []
    for mname in ("hist", "unif", "v4"):
        for k in metrics_list:
            arr = store[mname][k]
            ci_rows.append({
                "model": mname, "metric": k,
                "mean": float(arr.mean()),
                "ci_low": float(np.quantile(arr, 0.025)),
                "ci_high": float(np.quantile(arr, 0.975)),
            })

    win_rows = []
    for ref in ("hist", "unif"):
        for k in ("macro_f1", "severe_recall", "severe_precision", "p50_mae", "p50_mape"):
            diff = store["v4"][k] - store[ref][k]
            # For MAE/MAPE, lower is better
            win = float(np.mean(diff < 0)) if k in ("p50_mae", "p50_mape") else float(np.mean(diff > 0))
            win_rows.append({
                "comparison": f"v4_vs_{ref}", "metric": k,
                "mean_diff": float(diff.mean()),
                "diff_ci_low": float(np.quantile(diff, 0.025)),
                "diff_ci_high": float(np.quantile(diff, 0.975)),
                "win_rate_pct": win * 100.0,
            })
    return pd.DataFrame(ci_rows), pd.DataFrame(win_rows)


def compute_shap_importance() -> pd.DataFrame:
    """使用 saved 2023-2025 LightGBM 模型 + TreeExplainer 計算 N5_NB 與 N1_SB 的 SHAP 重要性。"""
    _, te26 = o2.load_split("2026")
    te26 = add_deterministic_dayoff(te26)
    meta = json.loads((MODELS_DIR / "v4_final_2023_2025_meta.json").read_text(encoding="utf-8"))
    rows = []

    for cor in ("N5_NB", "N5_SB", "N1_SB"):
        feats = meta[cor]
        sub = te26[te26["corridor_id"] == cor].copy()
        X = sub[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
        # Sample up to 1500 rows for fast exact TreeSHAP
        if len(X) > 1500:
            X = X.sample(1500, random_state=42)

        cor_dir = MODELS_DIR / f"v4_final_2023_2025_{cor}"
        clf = joblib.load(cor_dir / "lgb_clf.joblib")
        r50 = joblib.load(cor_dir / "lgb_r50.joblib")

        # Classifier SHAP
        exp_c = shap.TreeExplainer(clf)
        sv_c = exp_c.shap_values(X)
        if isinstance(sv_c, list):
            # Multi-class list of (n, f)
            imp_c = np.mean([np.abs(a).mean(axis=0) for a in sv_c], axis=0)
        elif sv_c.ndim == 3:
            imp_c = np.abs(sv_c).mean(axis=(0, 2))
        else:
            imp_c = np.abs(sv_c).mean(axis=0)

        # Regressor P50 SHAP
        exp_r = shap.TreeExplainer(r50)
        sv_r = exp_r.shap_values(X)
        imp_r = np.abs(sv_r).mean(axis=0)

        for f, vc, vr in zip(feats, imp_c, imp_r):
            rows.append({
                "corridor": cor, "feature": f,
                "shap_clf_mean_abs": float(vc),
                "shap_reg_p50_mean_abs": float(vr),
            })

    df_shap = pd.DataFrame(rows)
    df_shap.to_csv(OUT / "shap_importance_v4.csv", index=False, encoding="utf-8-sig")
    return df_shap


def compute_holiday_cases_and_errors(df26: pd.DataFrame):
    p_v4 = df26[["prob_v4_c0", "prob_v4_c1", "prob_v4_c2", "prob_v4_c3"]].to_numpy(dtype=float)
    pred_v4 = p_v4.argmax(axis=1)
    yc = df26["y_true_class"].to_numpy(dtype=int)
    yt = df26["y_true_tt"].to_numpy(dtype=float)
    p50 = df26["p50_v4"].to_numpy(dtype=float)
    p90 = df26["p90_v4"].to_numpy(dtype=float)

    # 1. Confusion matrix (overall 2026 & N5_NB+N5_SB 2026)
    cm_all = confusion_matrix(yc, pred_v4, labels=CLASS_LABELS)
    pd.DataFrame(cm_all, index=[f"true_{c}" for c in CLASS_LABELS],
                 columns=[f"pred_{c}" for c in CLASS_LABELS]).to_csv(OUT / "confusion_matrix_2026_all.csv")

    m_n5 = df26["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()
    cm_n5 = confusion_matrix(yc[m_n5], pred_v4[m_n5], labels=CLASS_LABELS)
    pd.DataFrame(cm_n5, index=[f"true_{c}" for c in CLASS_LABELS],
                 columns=[f"pred_{c}" for c in CLASS_LABELS]).to_csv(OUT / "confusion_matrix_2026_n5.csv")

    # 2. Holiday-by-holiday breakdown on 2026
    ev_rows = []
    for ev in ("ev_春節", "ev_228", "ev_清明", "ev_端午", "ev_中秋"):
        if ev not in df26.columns or df26[ev].sum() == 0:
            continue
        m = df26[ev].to_numpy() == 1
        m_n5_ev = m & m_n5
        ev_rows.append({
            "event": ev.replace("ev_", ""),
            "days": int(df26.loc[m, "date"].nunique()),
            "n_rows": int(m.sum()),
            "macro_f1_all": float(f1_score(yc[m], pred_v4[m], labels=CLASS_LABELS, average="macro", zero_division=0)),
            "severe_recall": float(recall_score(yc[m] >= 2, pred_v4[m] >= 2, zero_division=0)),
            "severe_precision": float(precision_score(yc[m] >= 2, pred_v4[m] >= 2, zero_division=0)),
            "p50_mae_all": float(np.mean(np.abs(yt[m] - p50[m]))),
            "p50_mape_all": float(np.mean(np.abs(yt[m] - p50[m]) / np.maximum(yt[m], 1.0)) * 100.0),
            "p90_cov_all": float(np.mean(yt[m] <= p90[m])),
            "n5_p50_mae": float(np.mean(np.abs(yt[m_n5_ev] - p50[m_n5_ev]))),
            "n5_true_max_tt": float(yt[m_n5_ev].max()),
            "n5_pred_p90_max": float(p90[m_n5_ev].max()),
        })
    df_ev = pd.DataFrame(ev_rows)
    df_ev.to_csv(OUT / "holiday_cases_2026_v4.csv", index=False, encoding="utf-8-sig")

    # 3. Error analysis by hour of day on N5 (where severe congestion occurs)
    df_n5 = df26.loc[m_n5].copy()
    df_n5["pred_v4"] = pred_v4[m_n5]
    df_n5["hour"] = df_n5["time_slot_15m"] // 4
    df_n5["abs_err"] = np.abs(df_n5["y_true_tt"] - df_n5["p50_v4"])
    df_n5["is_sev_true"] = (df_n5["y_true_class"] >= 2).astype(int)
    df_n5["is_sev_pred"] = (df_n5["pred_v4"] >= 2).astype(int)
    df_n5["fn_sev"] = ((df_n5["is_sev_true"] == 1) & (df_n5["is_sev_pred"] == 0)).astype(int)
    df_n5["fp_sev"] = ((df_n5["is_sev_true"] == 0) & (df_n5["is_sev_pred"] == 1)).astype(int)
    hr = df_n5.groupby("hour").agg(
        n=("y_true_class", "count"),
        sev_true=("is_sev_true", "sum"),
        fn_sev=("fn_sev", "sum"),
        fp_sev=("fp_sev", "sum"),
        p50_mae=("abs_err", "mean"),
    ).reset_index()
    hr.to_csv(OUT / "error_by_hour_2026_n5.csv", index=False, encoding="utf-8-sig")
    return df_ev, cm_n5


def main():
    t0 = time.perf_counter()
    ci_all, win_all = [], []
    for tag in ("2025", "2026"):
        df = pd.read_csv(OUT / f"predictions_{tag}_v4.csv")
        df["congestion_level_true"] = df["y_true_class"]
        print(f"Running 2000x Day-Block Bootstrap on {tag} ({df['date'].nunique()} days)...", flush=True)
        ci, win = block_bootstrap_eval(df, n_boot=2000, seed=42)
        ci.insert(0, "fold", tag)
        win.insert(0, "fold", tag)
        ci_all.append(ci)
        win_all.append(win)
        print(win.to_string(index=False), flush=True)

    pd.concat(ci_all, ignore_index=True).to_csv(OUT / "bootstrap_ci_v4.csv", index=False, encoding="utf-8-sig")
    pd.concat(win_all, ignore_index=True).to_csv(OUT / "bootstrap_winrates_v4.csv", index=False, encoding="utf-8-sig")

    print("\nComputing TreeSHAP importance on 2026 test set...", flush=True)
    df_shap = compute_shap_importance()
    for cor in ("N5_NB", "N1_SB"):
        top = df_shap[df_shap["corridor"] == cor].sort_values("shap_clf_mean_abs", ascending=False).head(8)
        print(f"  Top SHAP (clf) {cor}:", list(zip(top["feature"], top["shap_clf_mean_abs"].round(4))))

    print("\nComputing 2026 holiday case studies & error analysis...", flush=True)
    df26 = pd.read_csv(OUT / "predictions_2026_v4.csv")
    df_ev, cm_n5 = compute_holiday_cases_and_errors(df26)
    print(df_ev.to_string(index=False))
    print("\nN5 2026 Confusion Matrix:\n", cm_n5)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
