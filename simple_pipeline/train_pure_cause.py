# -*- coding: utf-8 -*-
"""純原因模型（No-History Pure Cause Model）與異常殘差模型研究。

目的：
  移除所有 hist_*_tt（歷史旅行時間結果），只保留 19 個純外生原因特徵
  （時段、星期季節、連假結構、農曆日序、放假預期心理），
  1) 揭露各真實原因對塞車的真實權重（不被歷史平均吸收）
  2) 對比國 1/3（通勤/長途幹道）與國 5（旅遊瓶頸線）的成因差異
  3) 評估「純原因模型」vs「加入歷史基準 Simple V1」在 2026 外部測試集上的準度差距
  4) 另建「異常殘差模型（實際 - 同星期平均）」解釋「為何今天比平常更塞」

輸出至 outputs/simple_v1/pure_cause/ 與 outputs/simple_v1/figures/sfig6_pure_cause_analysis.png。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simple_pipeline.features import (  # noqa: E402
    CLEAN_FEATURES, FEATURE_GROUPS, FEATURE_ZH,
    add_lodo_travel_profiles, add_slot_trig, aggregate_corridor_year,
    build_clean_calendar_table,
)

OUT = ROOT / "outputs" / "simple_v1" / "pure_cause"
FIGS = ROOT / "outputs" / "simple_v1" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "PingFang TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

PURE_CAUSE_FEATURES = [f for f in CLEAN_FEATURES if not f.startswith("hist_")]
CAUSE_GROUPS = {k: v for k, v in FEATURE_GROUPS.items() if k != "歷史同期旅行時間"}


def get_group(f: str) -> str:
    for g, cols in CAUSE_GROUPS.items():
        if f in cols:
            return g
    return "其他"


def compute_past30_ff_2026() -> pd.DataFrame:
    s26 = pd.read_parquet(ROOT / "data/processed/section_features_2026.parquet",
                          columns=["date", "corridor_id", "time_slot_15m", "travel_time_min"])
    s26["date"] = pd.to_datetime(s26["date"]).dt.normalize()
    ff = s26[s26["time_slot_15m"].between(8, 20)].groupby(["date", "corridor_id", "time_slot_15m"], as_index=False)["travel_time_min"].sum()
    dff = ff.groupby(["date", "corridor_id"], as_index=False)["travel_time_min"].median().sort_values(["corridor_id", "date"])
    dff["ff_past30"] = dff.groupby("corridor_id")["travel_time_min"].transform(lambda s: s.shift(1).rolling(30, min_periods=5).median())
    return dff[["date", "corridor_id", "ff_past30"]]


def main():
    t0 = time.perf_counter()
    print(f"Pure cause features ({len(PURE_CAUSE_FEATURES)}): {PURE_CAUSE_FEATURES}", flush=True)

    cal = build_clean_calendar_table("2021-01-01", "2026-12-31")
    panel = pd.concat([aggregate_corridor_year(yr) for yr in (2021, 2022, 2023, 2024, 2025)], ignore_index=True)
    tr_raw = add_slot_trig(panel.merge(cal, on="date", how="left"))

    te_ref = pd.read_parquet(ROOT / "data/processed/v2_test_2026.parquet",
                             columns=["date", "corridor_id", "time_slot_15m", "speed_kmh", "travel_time_min"])
    te_ref["date"] = pd.to_datetime(te_ref["date"]).dt.normalize()
    te_raw = add_slot_trig(te_ref.merge(cal, on="date", how="left"))

    # Add LODO hist_wkd_tt ONLY for the Residual model (NOT used in Pure Cause model!)
    tr_all, te_all = add_lodo_travel_profiles(tr_raw, te_raw, "corridor_id")

    # Free-flow baselines for optional drift alignment
    ff_tr = tr_all[tr_all["time_slot_15m"].between(8, 20)].groupby("corridor_id")["travel_time_min"].median().to_dict()
    ff26 = compute_past30_ff_2026()
    te_all = te_all.merge(ff26, on=["date", "corridor_id"], how="left")
    te_all["drift_add"] = (te_all["ff_past30"] - te_all["corridor_id"].map(ff_tr)).fillna(0.0)

    corridors = sorted(te_all["corridor_id"].unique())
    te_all["pred_pure_raw"] = 0.0
    te_all["pred_pure_ff30"] = 0.0
    te_all["pred_resid_model"] = 0.0

    imp_by_cor = {}
    imp_resid_by_cor = {}

    for cor in corridors:
        mtr = tr_all["corridor_id"].to_numpy() == cor
        mte = te_all["corridor_id"].to_numpy() == cor
        tr_c, te_c = tr_all.loc[mtr], te_all.loc[mte]

        Xtr = tr_c[PURE_CAUSE_FEATURES].astype("float32")
        Xte = te_c[PURE_CAUSE_FEATURES].astype("float32")
        y_tt = tr_c["travel_time_min"].to_numpy(float)
        y_log = np.log1p(np.maximum(y_tt, 0.0))
        sw = np.where(tr_c["event_code"] == 1, 5.0, np.where(tr_c["is_holiday_period"] == 1, 3.5, 1.0))

        # 1. Pure Cause Model (NO historical features!)
        reg_pure = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=350, learning_rate=0.05,
            num_leaves=31, min_child_samples=25, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.85, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1,
        ).fit(Xtr, y_log, sample_weight=sw, categorical_feature=["event_code"])
        p_pure = np.expm1(reg_pure.predict(Xte))
        te_all.loc[mte, "pred_pure_raw"] = p_pure
        te_all.loc[mte, "pred_pure_ff30"] = np.maximum(p_pure + te_c["drift_add"].to_numpy(), 1.0)

        g_p = reg_pure.booster_.feature_importance(importance_type="gain")
        imp_by_cor[cor] = g_p / max(g_p.sum(), 1e-9) * 100.0

        # 2. Abnormal Residual Model: target = actual_tt - hist_wkd_tt (why is today worse than a normal same weekday?)
        y_res = y_tt - tr_c["hist_wkd_tt"].to_numpy(float)
        reg_res = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=300, learning_rate=0.05,
            num_leaves=31, min_child_samples=25, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.85, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1,
        ).fit(Xtr, y_res, sample_weight=sw, categorical_feature=["event_code"])
        p_res = np.maximum(te_c["hist_wkd_tt"].to_numpy(float) + reg_res.predict(Xte) + te_c["drift_add"].to_numpy(), 1.0)
        te_all.loc[mte, "pred_resid_model"] = p_res

        g_r = reg_res.booster_.feature_importance(importance_type="gain")
        imp_resid_by_cor[cor] = g_r / max(g_r.sum(), 1e-9) * 100.0

    # Compare against Simple V1 (with history) on 2026 Holdout
    sim = pd.read_csv(ROOT / "outputs/simple_v1/corridor/predictions_2026_corridor_simple.csv")
    sim["date"] = pd.to_datetime(sim["date"]).dt.normalize()
    mrg = te_all.merge(sim[["date", "corridor_id", "time_slot_15m", "p50_d1"]],
                       on=["date", "corridor_id", "time_slot_15m"])

    comp_rows = []
    for sname, mask in (
        ("OVERALL", np.ones(len(mrg), dtype=bool)),
        ("HOLIDAY", mrg["is_holiday_period"].to_numpy() == 1),
        ("NON_HOLIDAY", mrg["is_holiday_period"].to_numpy() == 0),
        ("WEST (N1+N3)", mrg["corridor_id"].isin(["N1_NB", "N1_SB", "N3_NB", "N3_SB"]).to_numpy()),
        ("N5 (雪隧)", mrg["corridor_id"].isin(["N5_NB", "N5_SB"]).to_numpy()),
    ):
        yt = mrg.loc[mask, "travel_time_min"].to_numpy()
        for mname, col in (
            ("Pure_Cause_Raw (0 hist)", "pred_pure_raw"),
            ("Pure_Cause+FF30d (0 hist)", "pred_pure_ff30"),
            ("Residual_Model (wkd+causes)", "pred_resid_model"),
            ("Simple_V1 (with 3 hist)", "p50_d1"),
        ):
            yp = mrg.loc[mask, col].to_numpy()
            comp_rows.append({
                "slice": sname, "model": mname,
                "mae_min": round(float(np.mean(np.abs(yt - yp))), 3),
                "mape_pct": round(float(np.mean(np.abs(yt - yp) / np.maximum(yt, 1.0)) * 100), 2),
            })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(OUT / "pure_cause_comparison_2026.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2026 Holdout: Pure Cause (No History) vs Residual vs Simple V1 ===")
    print(df_comp.to_string(index=False))

    # Build clean weight tables (Pure Cause: All, West N1/N3, N5; plus Residual Model)
    w_rows = []
    west_cors = ["N1_NB", "N1_SB", "N3_NB", "N3_SB"]
    n5_cors = ["N5_NB", "N5_SB"]
    for i, f in enumerate(PURE_CAUSE_FEATURES):
        w_rows.append({
            "feature": f,
            "feature_zh": FEATURE_ZH.get(f, f),
            "group": get_group(f),
            "pure_all_pct": float(np.mean([imp_by_cor[c][i] for c in corridors])),
            "pure_west_pct": float(np.mean([imp_by_cor[c][i] for c in west_cors])),
            "pure_n5_pct": float(np.mean([imp_by_cor[c][i] for c in n5_cors])),
            "resid_all_pct": float(np.mean([imp_resid_by_cor[c][i] for c in corridors])),
            "resid_n5_pct": float(np.mean([imp_resid_by_cor[c][i] for c in n5_cors])),
        })
    df_w = pd.DataFrame(w_rows).sort_values("pure_all_pct", ascending=False).reset_index(drop=True)
    df_w.to_csv(OUT / "pure_cause_weights.csv", index=False, encoding="utf-8-sig")

    grp_w = df_w.groupby("group", as_index=False)[["pure_all_pct", "pure_west_pct", "pure_n5_pct", "resid_all_pct", "resid_n5_pct"]].sum()
    grp_w = grp_w.sort_values("pure_all_pct", ascending=False)
    print("\n=== Pure Cause Group Weights (%) — Zero History Features! ===")
    print(grp_w.round(1).to_string(index=False))
    print("\n=== Top 10 Pure Cause Individual Features (%) ===")
    print(df_w.head(10)[["feature_zh", "group", "pure_west_pct", "pure_n5_pct", "resid_all_pct"]].round(1).to_string(index=False))

    # --- Plot sfig6_pure_cause_analysis.png (3-panel clean figure) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25, 1.05]})

    # Panel A: Group weights West (N1/N3) vs N5 (Pure Cause, ZERO history)
    ax = axes[0]
    g_ord = grp_w.iloc[::-1]
    y = np.arange(len(g_ord))
    b1 = ax.barh(y + 0.18, g_ord["pure_west_pct"], height=0.34, label="國1/國3 西部幹道 (%)", color="#2563EB")
    b2 = ax.barh(y - 0.18, g_ord["pure_n5_pct"], height=0.34, label="國5 雪隧旅遊線 (%)", color="#DC2626")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_width()
            ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(g_ord["group"], fontsize=9.5)
    ax.set_xlim(0, max(g_ord["pure_west_pct"].max(), g_ord["pure_n5_pct"].max()) * 1.22)
    ax.set_xlabel("純原因權重佔比（%）")
    ax.set_title("A. 拿掉歷史時間後的真實主因\n（國 1/3 vs 國 5 機制對比）", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Residual model (Why is today worse than a normal same weekday?)
    ax2 = axes[1]
    top_r = df_w.sort_values("resid_all_pct", ascending=False).head(10).iloc[::-1]
    bars_r = ax2.barh(top_r["feature_zh"], top_r["resid_all_pct"], color="#10B981", alpha=0.9)
    for b, v in zip(bars_r, top_r["resid_all_pct"]):
        ax2.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
    ax2.set_xlim(0, top_r["resid_all_pct"].max() * 1.2)
    ax2.set_xlabel("異常殘差解釋權重（%）")
    ax2.set_title("B. 「今天為何比平常更塞？」\n異常殘差模型前 10 大原因", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel C: Accuracy comparison (Pure Cause vs Simple V1 on 2026)
    ax3 = axes[2]
    sl_list = ["OVERALL", "HOLIDAY", "N5 (雪隧)"]
    sl_zh = ["全體 6 走廊", "2026 連假", "國 5 雪隧"]
    p_vals, r_vals, s_vals = [], [], []
    for sl in sl_list:
        sub = df_comp[df_comp["slice"] == sl]
        p_vals.append(float(sub[sub["model"] == "Pure_Cause+FF30d (0 hist)"]["mae_min"].iloc[0]))
        r_vals.append(float(sub[sub["model"] == "Residual_Model (wkd+causes)"]["mae_min"].iloc[0]))
        s_vals.append(float(sub[sub["model"] == "Simple_V1 (with 3 hist)"]["mae_min"].iloc[0]))
    x3 = np.arange(len(sl_list))
    w3 = 0.25
    b1 = ax3.bar(x3 - w3, p_vals, width=w3, label="純原因 (0 歷史)", color="#F59E0B")
    b2 = ax3.bar(x3, r_vals, width=w3, label="異常殘差模型", color="#10B981")
    b3 = ax3.bar(x3 + w3, s_vals, width=w3, label="Simple V1 (含歷史)", color="#2563EB")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax3.set_xticks(x3); ax3.set_xticklabels(sl_zh, fontsize=9.5)
    ax3.set_ylim(0, max(p_vals + r_vals + s_vals) * 1.32); ax3.set_ylabel("2026 旅行時間 MAE（分鐘）")
    ax3.set_title("C. 純原因 vs 含歷史模型準度\n（2026 外部測試）", fontsize=11, fontweight="bold")
    ax3.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("圖 6：去除歷史旅行時間後之「純原因研究」與「異常殘差拆解」（2021–2025 訓練 → 2026 驗證）",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_fig = FIGS / "sfig6_pure_cause_analysis.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_fig} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
