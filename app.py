# -*- coding: utf-8 -*-
"""台灣國道連假出遊／收假規劃與路段壅塞預測系統（Streamlit）。

核心使用情境：
  1. 連假規劃（預設首頁）：選起終點交流道與連假，自動比對去程（第一天幾點出發最好）
     與回程（哪一天回來、幾點回來最不塞），並提供多日曲線疊圖與分天對照表。
  2. 單日詳情：查看單日每小時旅行時間、各公里路段車速熱力圖、嚴重瓶頸清單與歷史同期對照。
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lunar_python import Solar

from simple_pipeline.shap_waterfall import explain_day_slot, predict_corridor_day

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="台灣國道連假出遊規劃與壅塞預測", layout="wide")

PRED_DIR = ROOT / "outputs" / "optimized"
V9_PATH = ROOT / "outputs" / "final_report" / "v9_5year" / "predictions_2026_v9_5year.csv"
V7_PATH = ROOT / "outputs" / "final_report" / "predictions_2026_v7_grand.csv"

LEVEL_TEXT = {0: "順暢", 1: "輕度壅塞", 2: "中度壅塞", 3: "嚴重壅塞"}
LEVEL_HEX = {0: "#2ecc71", 1: "#f1c40f", 2: "#e67e22", 3: "#e74c3c"}
DAY_PALETTE = [
    "#2563EB", "#DC2626", "#10B981", "#F59E0B", "#8B5CF6",
    "#EC4899", "#0891B2", "#65A30D", "#EA580C", "#4F46E5", "#0F172A",
]
WD_ZH = ["一", "二", "三", "四", "五", "六", "日"]

HOLIDAY_PRESETS_2026 = {
    "2026 春節連假（9天，02/14–02/22）": ("2026-02-14", "2026-02-22"),
    "2026 228 連假（3天，02/27–03/01）": ("2026-02-27", "2026-03-01"),
    "2026 清明連假（4天，04/03–04/06）": ("2026-04-03", "2026-04-06"),
    "2026 端午連假（3天，06/19–06/21）": ("2026-06-19", "2026-06-21"),
    "2026 中秋連假（3天，09/25–09/27）": ("2026-09-25", "2026-09-27"),
    "自訂多天日期區間": None,
}


def load_interchange_ref() -> dict:
    p = ROOT / "data/processed/interchange_ref.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_section_all_years() -> pd.DataFrame | None:
    """載入 2023–2026 全部已產出之 section 預測檔（涵蓋過去 4 年與連假）。"""
    dfs = []
    for yr in (2023, 2024, 2025, 2026):
        cands = [
            ROOT / "outputs" / "simple_v1" / "section" / f"section_predictions_{yr}_simple.csv",
            PRED_DIR / f"section_predictions_{yr}_v12.csv",
            PRED_DIR / f"section_predictions_{yr}.csv",
        ]
        fp = next((p for p in cands if p.exists()), None)
        if fp is not None:
            d = pd.read_csv(fp)
            d["date"] = pd.to_datetime(d["date"]).dt.normalize()
            dfs.append(d)
    for fp in sorted(PRED_DIR.glob("section_predictions_future_*.csv")):
        d = pd.read_csv(fp)
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        dfs.append(d)
    if not dfs:
        return None
    out = pd.concat(dfs, ignore_index=True)
    return out.drop_duplicates(subset=["date", "corridor_id", "section_id", "time_slot_15m"], keep="last")


def build_weekday_prediction_from_ref(sel_date: date, corridor: str, km_lo: float, km_hi: float,
                                      href: pd.DataFrame, template_df: pd.DataFrame) -> pd.DataFrame:
    """對任意未預先批次產出之一般平日／週末／未來日期，以同星期幾歷史真實基準產生 96 時段預測。"""
    wd = sel_date.weekday()
    hsub = href[
        (href["corridor_id"] == corridor)
        & (href["weekday"] == wd)
        & (href["km_from"] >= km_lo - 1.0)
        & (href["km_from"] <= km_hi)
    ].copy()
    if hsub.empty:
        return pd.DataFrame()
    # 補上 GantryFrom / GantryTo / dist_km / section_id 結構
    sec_meta = (
        template_df[template_df["corridor_id"] == corridor]
        [["section_id", "GantryFrom", "GantryTo", "km_from", "dist_km"]]
        .drop_duplicates(subset=["km_from"])
    )
    m = hsub.merge(sec_meta, on="km_from", how="left")
    m["date"] = pd.Timestamp(sel_date)
    m["dist_km"] = m["dist_km"].fillna(2.5)
    m["section_id"] = m["section_id"].fillna(m["corridor_id"] + "_km" + m["km_from"].astype(str))
    m["GantryFrom"] = m["GantryFrom"].fillna("—")
    m["GantryTo"] = m["GantryTo"].fillna("—")
    m["p50"] = m["hist_p50"].clip(lower=0.05)
    m["pred_speed"] = (m["dist_km"] * 60.0 / m["p50"]).clip(5.0, 110.0)
    m["y_pred_class"] = np.clip(np.rint(m["hist_cong"]), 0, 3).astype(int)
    return m


SIMPLE_COR_PATH = ROOT / "outputs" / "simple_v1" / "corridor" / "predictions_2026_corridor_simple.csv"
V11_ALIGNED_PATH = ROOT / "outputs" / "final_report" / "v9_5year" / "predictions_2026_v9_v7_aligned.csv"


@st.cache_data(show_spinner=False)
def load_corridor_v9_v7() -> pd.DataFrame | None:
    if SIMPLE_COR_PATH.exists():
        m = pd.read_csv(SIMPLE_COR_PATH)
        m["date"] = pd.to_datetime(m["date"]).dt.normalize()
        m["p50_cor"] = m["p50_d1"]
        m["p90_cor"] = m["p90_d1"]
        if "p50_h1" not in m.columns:
            m["p50_h1"] = m["p50_d1"]
        return m[["date", "corridor_id", "time_slot_15m", "p50_cor", "p90_cor", "p50_h1", "y_true_tt"]]
    if V11_ALIGNED_PATH.exists():
        m = pd.read_csv(V11_ALIGNED_PATH)
        m["date"] = pd.to_datetime(m["date"]).dt.normalize()
        m["p50_h1"] = m["p50_cor"]
        return m[["date", "corridor_id", "time_slot_15m", "p50_cor", "p90_cor", "p50_h1", "y_true_tt"]]
    if V9_PATH.exists() and V7_PATH.exists():
        d9 = pd.read_csv(V9_PATH)
        d7 = pd.read_csv(V7_PATH)
        d9["date"] = pd.to_datetime(d9["date"]).dt.normalize()
        d7["date"] = pd.to_datetime(d7["date"]).dt.normalize()
        m = d9.merge(
            d7[["date", "corridor_id", "time_slot_15m", "p50_v7", "p90_v7",
                "prob_v7_c0", "prob_v7_c1", "prob_v7_c2", "prob_v7_c3"]],
            on=["date", "corridor_id", "time_slot_15m"], how="left"
        )
        m["p50_cor"] = 0.5 * m["p50_v9"] + 0.5 * m["p50_v7"].fillna(m["p50_v9"])
        m["p90_cor"] = np.maximum(0.5 * m["p90_v9"] + 0.5 * m["p90_v7"].fillna(m["p90_v9"]), m["p50_cor"])
        p_blend = (
            0.5 * m[["prob_v9_c0", "prob_v9_c1", "prob_v9_c2", "prob_v9_c3"]].to_numpy()
            + 0.5 * m[["prob_v7_c0", "prob_v7_c1", "prob_v7_c2", "prob_v7_c3"]].fillna(0).to_numpy()
        )
        m["pred_cls_cor"] = p_blend.argmax(axis=1)
        return m[["date", "corridor_id", "time_slot_15m", "p50_cor", "p90_cor",
                  "y_true_tt", "y_true_class", "pred_cls_cor"]]
    return None


@st.cache_data(show_spinner=False)
def load_section_actual_2026_day(date_iso: str, corridor: str, km_lo: float, km_hi: float) -> pd.DataFrame:
    """從 section_features_2026.parquet 讀取指定日期與交流道區間的高公局真實觀測。"""
    fp = ROOT / "data/processed/section_features_2026.parquet"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_parquet(
        fp,
        columns=["date", "corridor_id", "km_from", "dist_km", "time_slot_15m", "speed_kmh", "travel_time_min"],
        filters=[("corridor_id", "==", corridor)],
    )
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    sub = df[
        (df["date"] == pd.Timestamp(date_iso))
        & (df["km_from"] >= km_lo - 1.0)
        & (df["km_from"] <= km_hi)
    ]
    if sub.empty:
        return pd.DataFrame()
    return sub.groupby("time_slot_15m", as_index=False).agg(
        actual_tt=("travel_time_min", "sum"),
        actual_speed=("speed_kmh", "mean"),
    )


@st.cache_data(show_spinner=False)
def load_historical_ref() -> pd.DataFrame | None:
    p = ROOT / "data/processed/historical_ref.parquet"
    return pd.read_parquet(p) if p.exists() else None


def normalize_section_units(sub: pd.DataFrame) -> pd.DataFrame:
    """統一辨識車速 (km/h) 與單路段旅行時間 (min)，修補歷史檔 p50 存車速的差異。"""
    s = sub.copy()
    if "pred_speed" in s.columns and s["pred_speed"].notna().any():
        s["預估車速"] = pd.to_numeric(s["pred_speed"], errors="coerce").clip(5.0, 120.0).round(1)
        s["路段旅行時間_min"] = (s["dist_km"] * 60.0 / s["預估車速"].clip(lower=5.0)).round(2)
    else:
        med_p50 = float(pd.to_numeric(s["p50"], errors="coerce").median() or 0)
        med_dist = float(pd.to_numeric(s["dist_km"], errors="coerce").median() or 3.0)
        if med_dist < 15.0 and med_p50 > 25.0:
            s["預估車速"] = pd.to_numeric(s["p50"], errors="coerce").clip(5.0, 120.0).round(1)
            s["路段旅行時間_min"] = (s["dist_km"] * 60.0 / s["預估車速"].clip(lower=5.0)).round(2)
        else:
            s["路段旅行時間_min"] = pd.to_numeric(s["p50"], errors="coerce").clip(lower=0.05).round(2)
            s["預估車速"] = (s["dist_km"] * 60.0 / s["路段旅行時間_min"]).clip(5.0, 120.0).round(1)
    s["預估車速"] = s["預估車速"].fillna(90.0)
    s["p50"] = s["路段旅行時間_min"]
    v = s["預估車速"].to_numpy()
    s["壅塞等級"] = np.where(v >= 80, 0, np.where(v >= 60, 1, np.where(v >= 40, 2, 3))).astype(int)
    s["小時"] = (s["time_slot_15m"] // 4).astype(int)
    s["時段"] = s["time_slot_15m"].apply(lambda x: f"{int(x)//4:02d}:{(int(x)%4)*15:02d}")
    return s


def fmt_day_label(d: date) -> str:
    wd = WD_ZH[d.weekday()]
    lun = Solar.fromYmd(d.year, d.month, d.day).getLunar()
    lm, ld = lun.getMonth(), lun.getDay()
    cny_tag = ""
    if lm == 12 and ld >= 29:
        nxt = Solar.fromYmd((d + timedelta(days=1)).year, (d + timedelta(days=1)).month, (d + timedelta(days=1)).day).getLunar()
        if nxt.getMonth() == 1 and nxt.getDay() == 1:
            cny_tag = " 除夕"
    elif lm == 1 and 1 <= ld <= 7:
        cny_tag = f" 初{['一','二','三','四','五','六','七'][ld-1]}"
    return f"{d.strftime('%m/%d')} (週{wd}{cny_tag})"


def compute_multiday_trip(df_sec: pd.DataFrame, corridor: str, km_lo: float, km_hi: float,
                          dates: list[date], dep_hr_lo: int, dep_hr_hi: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回傳 (每小時分天曲線 DataFrame, 分天決策摘要 DataFrame)。"""
    d_ts = [pd.Timestamp(d) for d in dates]
    sub = df_sec[
        (df_sec["corridor_id"] == corridor)
        & (df_sec["date"].isin(d_ts))
        & (df_sec["km_from"] >= km_lo - 1.0)
        & (df_sec["km_from"] <= km_hi)
    ]
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()
    sub = normalize_section_units(sub)

    # 先按 (date, time_slot_15m) 加總整個起終點區間之總旅行時間
    slot_df = sub.groupby(["date", "小時", "time_slot_15m"], as_index=False).agg(
        總旅行時間=("路段旅行時間_min", "sum"),
        最高壅塞=("壅塞等級", "max"),
        平均車速=("預估車速", "mean"),
    )
    hourly_df = slot_df.groupby(["date", "小時"], as_index=False).agg(
        旅行時間_min=("總旅行時間", "mean"),
        最高壅塞=("最高壅塞", "max"),
        平均車速=("平均車速", "mean"),
    )

    summary_rows = []
    for d in dates:
        dts = pd.Timestamp(d)
        hd = hourly_df[hourly_df["date"] == dts]
        if hd.empty:
            continue
        hd_win = hd[(hd["小時"] >= dep_hr_lo) & (hd["小時"] <= dep_hr_hi)]
        if hd_win.empty:
            hd_win = hd
        best_r = hd_win.loc[hd_win["旅行時間_min"].idxmin()]
        peak_r = hd.loc[hd["旅行時間_min"].idxmax()]
        sev_hrs = int((hd["最高壅塞"] >= 2).sum())
        summary_rows.append({
            "date": d,
            "日期": fmt_day_label(d),
            "最佳出發時段": f"{int(best_r['小時']):02d}:00",
            "最佳耗時(分)": round(float(best_r["旅行時間_min"]), 1),
            "最塞尖峰時段": f"{int(peak_r['小時']):02d}:00",
            "尖峰耗時(分)": round(float(peak_r["旅行時間_min"]), 1),
            "避峰可省(分)": round(float(peak_r["旅行時間_min"] - best_r["旅行時間_min"]), 1),
            "最高壅塞": LEVEL_TEXT[int(peak_r["最高壅塞"])],
            "中重度塞車時數": sev_hrs,
        })
    return hourly_df, pd.DataFrame(summary_rows)


def plot_multiday_overlay(hourly_df: pd.DataFrame, dates: list[date], title: str,
                          v9_cor_df: pd.DataFrame | None = None, corridor: str = "",
                          is_full_n5: bool = False) -> go.Figure:
    fig = go.Figure()
    for i, d in enumerate(dates):
        dts = pd.Timestamp(d)
        lbl = fmt_day_label(d)
        col = DAY_PALETTE[i % len(DAY_PALETTE)]
        if is_full_n5 and v9_cor_df is not None:
            sub9 = v9_cor_df[(v9_cor_df["corridor_id"] == corridor) & (v9_cor_df["date"] == dts)].copy()
            if not sub9.empty:
                sub9["小時"] = sub9["time_slot_15m"] // 4
                g9 = sub9.groupby("小時", as_index=False).agg(p50=("p50_cor", "mean"), p90=("p90_cor", "mean"))
                fig.add_trace(go.Scatter(
                    x=[f"{int(h):02d}:00" for h in g9["小時"]],
                    y=g9["p50"].round(1),
                    mode="lines+markers",
                    name=lbl,
                    line=dict(color=col, width=2.4),
                    marker=dict(size=5),
                    customdata=g9["p90"].round(1),
                    hovertemplate=f"<b>{lbl}</b><br>時段 %{{x}}<br>預估 P50：%{{y:.1f}} 分<br>風險上界 P90：%{{customdata:.1f}} 分<extra></extra>",
                ))
                continue
        hd = hourly_df[hourly_df["date"] == dts].sort_values("小時")
        if hd.empty:
            continue
        fig.add_trace(go.Scatter(
            x=[f"{int(h):02d}:00" for h in hd["小時"]],
            y=hd["旅行時間_min"].round(1),
            mode="lines+markers",
            name=lbl,
            line=dict(color=col, width=2.4),
            marker=dict(size=5),
            customdata=hd["平均車速"].round(0),
            hovertemplate=f"<b>{lbl}</b><br>時段 %{{x}}<br>預估旅行時間：%{{y:.1f}} 分<br>平均車速：%{{customdata:.0f}} km/h<extra></extra>",
        ))

    fig.update_layout(
        title=title,
        xaxis_title="出發時段（小時）",
        yaxis_title="預估旅行時間（分鐘）",
        height=390,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=50, r=20, t=75, b=45),
    )
    return fig


# ==================== 主介面 ====================
st.title("台灣國道連假出遊規劃與壅塞預測")
st.caption("選起終點與連假，直接比較「去程第一天幾點出發最順」與「回程哪一天回來最省時」。")

INTERCHANGE_REF = load_interchange_ref()
hist_df = load_section_all_years()
v9_cor_df = load_corridor_v9_v7()
href_global = load_historical_ref()
TODAY = date.today()

if hist_df is None:
    st.error("找不到 `outputs/optimized/section_predictions_*.csv`。")
    st.stop()

available_dates = sorted(hist_df["date"].dt.date.unique())

# --- Sidebar: 共用路線設定 ---
st.sidebar.header("1. 選擇路線")
hw = st.sidebar.selectbox(
    "國道", ["N5", "N1", "N3"],
    format_func=lambda x: {"N1": "國道 1 號", "N3": "國道 3 號", "N5": "國道 5 號（雪隧）"}[x],
)
ics = INTERCHANGE_REF.get(hw, [])
ic_names = [ic[1] for ic in ics]
ic_km = {ic[1]: ic[0] for ic in ics}

start_ic = st.sidebar.selectbox("起點交流道（去程出發）", ic_names, index=0)
default_end = len(ic_names) - 1 if hw == "N5" else min(len(ic_names) - 1, 10)
end_ic = st.sidebar.selectbox("終點交流道（去程目的地）", ic_names, index=default_end)

if start_ic == end_ic:
    st.warning("起點與終點交流道相同，請在左側選擇不同交流道。")
    st.stop()

start_km, end_km = ic_km[start_ic], ic_km[end_ic]
out_dir = "SB" if start_km < end_km else "NB"
ret_dir = "NB" if out_dir == "SB" else "SB"
out_cor = f"{hw}_{out_dir}"
ret_cor = f"{hw}_{ret_dir}"
out_dir_zh = "南向" if out_dir == "SB" else "北向"
ret_dir_zh = "北向" if ret_dir == "NB" else "南向"
km_lo, km_hi = sorted([start_km, end_km])
dist_trip = km_hi - km_lo

st.sidebar.info(
    f"**去程**：{start_ic} → {end_ic}（{hw} {out_dir_zh}，約 {dist_trip:.0f} km）\n\n"
    f"**回程**：{end_ic} → {start_ic}（{hw} {ret_dir_zh}，約 {dist_trip:.0f} km）"
)

st.sidebar.header("2. 偏好出發時段")
dep_range = st.sidebar.slider("可接受出發時間（小時）", 0, 23, (5, 21))
dep_hr_lo, dep_hr_hi = dep_range

# --- 三大功能分頁 ---
tab_plan, tab_day, tab_verify = st.tabs([
    "連假出遊／收假規劃（分天比較）",
    "單日路段熱力圖與詳情",
    "昨日實測驗證（預測 vs 高公局實際）",
])

# ==================== TAB 1: 連假出遊／收假規劃 ====================
with tab_plan:
    c_sel1, c_sel2 = st.columns([2, 1])
    with c_sel1:
        preset_name = st.selectbox("選擇要規劃的連假", list(HOLIDAY_PRESETS_2026.keys()), index=0)
    with c_sel2:
        include_eve = st.checkbox("納入連假前一日（比較提早一晚出發）", value=True)

    preset_val = HOLIDAY_PRESETS_2026[preset_name]
    if preset_val is not None:
        s_d = pd.to_datetime(preset_val[0]).date()
        e_d = pd.to_datetime(preset_val[1]).date()
        if include_eve:
            s_d = s_d - timedelta(days=1)
        plan_dates = [d for d in [s_d + timedelta(days=i) for i in range((e_d - s_d).days + 1)] if d in available_dates]
    else:
        picked = st.multiselect(
            "自行勾選要比較的日期（可多選）",
            options=available_dates,
            default=available_dates[:4],
            format_func=fmt_day_label,
        )
        plan_dates = sorted(picked)

    if not plan_dates:
        st.warning("所選區間尚無預測資料，請選擇其他連假或日期。")
    else:
        # 判斷是否為國 5 全線（若是，可使用 V9 五年高精度走廊預測曲線 + P90 風險帶！）
        is_full_n5 = (hw == "N5" and dist_trip >= 25)

        out_hourly, out_sum = compute_multiday_trip(hist_df, out_cor, km_lo, km_hi, plan_dates, dep_hr_lo, dep_hr_hi)
        ret_hourly, ret_sum = compute_multiday_trip(hist_df, ret_cor, km_lo, km_hi, plan_dates, dep_hr_lo, dep_hr_hi)

        # 若為國 5 全線，用 V9+V7 五年模型更新去/回程摘要數據，讓決策與最新研究完全一致！
        if is_full_n5 and v9_cor_df is not None:
            def v9_summary(cor: str, dlist: list[date]) -> pd.DataFrame:
                rows = []
                for d in dlist:
                    s9 = v9_cor_df[(v9_cor_df["corridor_id"] == cor) & (v9_cor_df["date"] == pd.Timestamp(d))].copy()
                    if s9.empty:
                        continue
                    s9["小時"] = s9["time_slot_15m"] // 4
                    g = s9.groupby("小時", as_index=False).agg(p50=("p50_cor", "mean"), p90=("p90_cor", "mean"))
                    gw = g[(g["小時"] >= dep_hr_lo) & (g["小時"] <= dep_hr_hi)]
                    if gw.empty:
                        gw = g
                    br = gw.loc[gw["p50"].idxmin()]
                    pr = g.loc[g["p50"].idxmax()]
                    # Speed from 31km / p50
                    pk_spd = 31.0 * 60.0 / max(float(pr["p50"]), 1.0)
                    pk_lv = 0 if pk_spd >= 80 else (1 if pk_spd >= 60 else (2 if pk_spd >= 40 else 3))
                    sev_hrs = int((31.0 * 60.0 / g["p50"].clip(lower=1.0) < 60.0).sum())
                    rows.append({
                        "date": d,
                        "日期": fmt_day_label(d),
                        "最佳出發時段": f"{int(br['小時']):02d}:00",
                        "最佳耗時(分)": round(float(br["p50"]), 1),
                        "最塞尖峰時段": f"{int(pr['小時']):02d}:00",
                        "尖峰耗時(分)": round(float(pr["p50"]), 1),
                        "尖峰風險上界P90(分)": round(float(pr["p90"]), 1),
                        "避峰可省(分)": round(float(pr["p50"] - br["p50"]), 1),
                        "最高壅塞": LEVEL_TEXT[pk_lv],
                        "中重度塞車時數": sev_hrs,
                    })
                return pd.DataFrame(rows)

            out_sum_v9 = v9_summary(out_cor, plan_dates)
            ret_sum_v9 = v9_summary(ret_cor, plan_dates)
            if not out_sum_v9.empty:
                out_sum = out_sum_v9
            if not ret_sum_v9.empty:
                ret_sum = ret_sum_v9
            st.caption("國道 5 號全線已自動啟用 **V9 五年高精度模型（含 P90 風險上界）**。")

        # ===== 一眼看懂：三大決策建議卡 =====
        # 去程看前半段（前 2–3 天），回程看後半段（後 3–4 天）
        n_d = len(out_sum)
        out_cand = out_sum.iloc[:max(1, min(3, n_d))]
        ret_cand = ret_sum.iloc[max(0, n_d - min(4, n_d)):]

        best_out = out_cand.loc[out_cand["最佳耗時(分)"].idxmin()]
        worst_out = out_cand.loc[out_cand["尖峰耗時(分)"].idxmax()]
        # 回程挑「尖峰耗時最低」的那一天作為最推薦收假日（最不塞的一天）
        best_ret_day = ret_cand.loc[ret_cand["尖峰耗時(分)"].idxmin()]
        worst_ret_day = ret_cand.loc[ret_cand["尖峰耗時(分)"].idxmax()]

        st.markdown("### 連假出發／收假核心建議")
        k1, k2, k3 = st.columns(3)
        with k1:
            save_out = worst_out["尖峰耗時(分)"] - best_out["最佳耗時(分)"]
            st.metric(
                f"去程最佳出發（{start_ic}→{end_ic}）",
                f"{best_out['日期'].split(' ')[0]} {best_out['最佳出發時段']}",
                f"約 {best_out['最佳耗時(分)']:.0f} 分（比尖峰省 {save_out:.0f} 分）",
            )
        with k2:
            save_ret = worst_ret_day["尖峰耗時(分)"] - best_ret_day["尖峰耗時(分)"]
            st.metric(
                f"最推薦收假日（{end_ic}→{start_ic}）",
                f"{best_ret_day['日期']}",
                f"尖峰僅 {best_ret_day['尖峰耗時(分)']:.0f} 分（比最塞日省 {save_ret:.0f} 分）",
            )
        with k3:
            st.metric(
                "全連假回程最塞時段",
                f"{worst_ret_day['日期'].split(' ')[0]} {worst_ret_day['最塞尖峰時段']}",
                f"尖峰恐達 {worst_ret_day['尖峰耗時(分)']:.0f} 分",
                delta_color="inverse",
            )

        st.divider()

        # ===== 去程 vs 回程分天比較 =====
        sub_out, sub_ret = st.tabs([
            f"去程分天比較：{start_ic} → {end_ic}（{out_dir_zh}）",
            f"回程分天比較：{end_ic} → {start_ic}（{ret_dir_zh}）",
        ])

        with sub_out:
            # 讓使用者勾選想疊在一起比較的天數（春節 10 天全疊太密，預設先勾前 5 天）
            default_out_days = plan_dates[:min(5, len(plan_dates))]
            sel_out_days = st.multiselect(
                "選擇要在圖上比較的去程日期",
                options=plan_dates, default=default_out_days,
                format_func=fmt_day_label, key="ms_out_days",
            )
            if sel_out_days:
                fig_o = plot_multiday_overlay(
                    out_hourly, sel_out_days,
                    f"去程分天比較：{start_ic} → {end_ic}（早上幾點開始塞一目了然）",
                    v9_cor_df=v9_cor_df, corridor=out_cor, is_full_n5=is_full_n5,
                )
                st.plotly_chart(fig_o, use_container_width=True)
            st.markdown("#### 去程各日摘要對照表")
            st.dataframe(out_sum.drop(columns=["date"]), use_container_width=True, hide_index=True)

        with sub_ret:
            # 回程預設勾選後半段最多 5 天
            default_ret_days = plan_dates[max(0, len(plan_dates) - 5):]
            sel_ret_days = st.multiselect(
                "選擇要在圖上比較的回程日期（比較哪一天回來最順）",
                options=plan_dates, default=default_ret_days,
                format_func=fmt_day_label, key="ms_ret_days",
            )
            if sel_ret_days:
                fig_r = plot_multiday_overlay(
                    ret_hourly, sel_ret_days,
                    f"回程分天比較：{end_ic} → {start_ic}（直接比較哪一天回來最省時）",
                    v9_cor_df=v9_cor_df, corridor=ret_cor, is_full_n5=is_full_n5,
                )
                st.plotly_chart(fig_r, use_container_width=True)
            st.markdown("#### 回程各日摘要對照表（依尖峰耗時由順到塞排序）")
            st.dataframe(
                ret_sum.sort_values("尖峰耗時(分)").drop(columns=["date"]),
                use_container_width=True, hide_index=True,
            )


# ==================== TAB 2: 單日路段熱力圖、2027 即時推論與 SHAP 歸因 ====================
with tab_day:
    c1, c2 = st.columns([2, 1])
    with c1:
        sel_date = st.date_input(
            "選擇任意日期（支援 2023–2027 全年任意平日、週末與連假即時推論）",
            value=TODAY,
            min_value=date(2023, 1, 1),
            max_value=date(2027, 12, 31),
            key="single_date_picker",
        )
    with c2:
        dir_choice = st.radio(
            "行駛方向",
            [f"去程：{start_ic} → {end_ic}（{out_dir_zh}）", f"回程：{end_ic} → {start_ic}（{ret_dir_zh}）"],
            horizontal=True,
        )
    use_cor = out_cor if dir_choice.startswith("去程") else ret_cor
    use_route_txt = f"{start_ic} → {end_ic}" if dir_choice.startswith("去程") else f"{end_ic} → {start_ic}"

    sub = hist_df[
        (hist_df["corridor_id"] == use_cor)
        & (hist_df["date"] == pd.Timestamp(sel_date))
        & (hist_df["km_from"] >= km_lo - 1.0)
        & (hist_df["km_from"] <= km_hi)
    ].sort_values(["km_from", "time_slot_15m"]).reset_index(drop=True)

    pred_source_note = "模型逐日路段預測（D-1）"
    if sub.empty and href_global is not None:
        sub = build_weekday_prediction_from_ref(sel_date, use_cor, km_lo, km_hi, href_global, hist_df)
        pred_source_note = f"一般平日／週末同星期（週{WD_ZH[sel_date.weekday()]}）歷史基準預測"

    if sub.empty:
        st.warning("該日期／區間無路段預測資料。")
    else:
        sub = normalize_section_units(sub)
        st.subheader(f"{hw} {use_route_txt} — {fmt_day_label(sel_date)}")
        st.caption(f"預測來源：{pred_source_note}")

        slot_trip = sub.groupby(["小時", "time_slot_15m"], as_index=False).agg(
            最高壅塞=("壅塞等級", "max"),
            總旅行時間=("路段旅行時間_min", "sum"),
            平均車速=("預估車速", "mean"),
        )
        hourly = slot_trip.groupby("小時", as_index=False).agg(
            最高壅塞=("最高壅塞", "max"),
            平均P50=("總旅行時間", "mean"),
            平均車速=("平均車速", "mean"),
        )

        fig_bar = go.Figure(go.Bar(
            x=[f"{int(h):02d}:00" for h in hourly["小時"]],
            y=hourly["平均P50"],
            marker_color=[LEVEL_HEX[int(x)] for x in hourly["最高壅塞"]],
            text=hourly["平均P50"].round(1),
            textposition="outside",
            customdata=hourly[["最高壅塞", "平均車速"]].values.tolist(),
            hovertemplate="時段 %{x}<br>區間總旅行時間=%{y:.1f} min<br>平均車速=%{customdata[1]:.0f} km/h<br>最高壅塞=%{customdata[0]}<extra></extra>",
        ))
        fig_bar.update_layout(
            title="每小時平均區間旅行時間（顏色 = 最高壅塞等級）",
            xaxis_title="時段", yaxis_title="預估旅行時間（分鐘）", height=340, showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # --- 即時 8 欄極簡純原因推論（支援 2027 任意日期） + 單時段 SHAP 分鐘數歸因帳單 ---
        st.markdown("### 單時段「塞車歸因帳單」（8 欄極簡純原因即時推論＋SHAP 分鐘數拆解）")
        try:
            live_cor = predict_corridor_day(use_cor, sel_date.strftime("%Y-%m-%d"))
            sh_c1, sh_c2 = st.columns([1, 2.2])
            with sh_c1:
                sel_hr = st.slider("選擇要拆解原因的小時（0–23 時）", 0, 23, 15, key="shap_hour_slider")
                info = explain_day_slot(use_cor, sel_date.strftime("%Y-%m-%d"), sel_hr)
                st.metric(f"{use_cor} 全線 {sel_hr:02d}:00 預估", f"{info['pred_tt_min']:.1f} 分",
                          delta=f"{info['pred_tt_min'] - info['base_tt_min']:+.1f} 分（對比全年平均）",
                          delta_color="inverse")
                st.caption(f"凌晨順暢基準：{info['ff_base_min']:.1f} 分｜全年平均：{info['base_tt_min']:.1f} 分")
            with sh_c2:
                grp_order = ["當日時段（幾點幾分）", "星期與季節日曆", "放假預期心理", "連假結構與農曆日序"]
                wf_x = ["全年平均基準"] + [g.replace("（幾點幾分）", "") for g in grp_order] + ["最終預測時間"]
                wf_m = ["absolute"] + ["relative"] * len(grp_order) + ["total"]
                wf_y = [info["base_tt_min"]] + [info["group_contrib_min"][g] for g in grp_order] + [info["pred_tt_min"]]
                fig_wf = go.Figure(go.Waterfall(
                    x=wf_x, y=wf_y, measure=wf_m,
                    text=[f"{v:.1f}分" if i in (0, len(wf_y) - 1) else f"{v:+.1f}分" for i, v in enumerate(wf_y)],
                    textposition="outside",
                    increasing=dict(marker=dict(color="#DC2626")),
                    decreasing=dict(marker=dict(color="#10B981")),
                    totals=dict(marker=dict(color="#2563EB")),
                ))
                fig_wf.update_layout(
                    height=310, yaxis_title="全線旅行時間（分鐘）",
                    margin=dict(l=40, r=20, t=20, b=40), showlegend=False,
                )
                st.plotly_chart(fig_wf, use_container_width=True)
        except Exception as _e:
            st.caption(f"即時歸因模型載入略過：{_e}")

        leg_cols = st.columns(4)
        for i, lv in enumerate([0, 1, 2, 3]):
            leg_cols[i].markdown(
                f"<span style='display:inline-block;width:11px;height:11px;background:{LEVEL_HEX[lv]};border-radius:2px;margin-right:6px;'></span>{LEVEL_TEXT[lv]}",
                unsafe_allow_html=True,
            )

        # 路段 × 時段車速熱力圖
        st.markdown("### 各路段 × 時段預估車速熱力圖（km/h）")
        pivot = sub.pivot_table(index="section_id", columns="小時", values="預估車速", aggfunc="mean")
        km_order = sub.drop_duplicates("section_id").sort_values("km_from")["section_id"].tolist()
        pivot = pivot.reindex(km_order)
        km_labels = {sid: f"km {sub[sub.section_id == sid].km_from.iloc[0]:.1f}" for sid in km_order}
        pivot.index = [km_labels.get(s, str(s)[:12]) for s in pivot.index]

        fig_hm = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=[f"{int(h):02d}" for h in pivot.columns],
            y=pivot.index.tolist(),
            colorscale="RdYlGn", zmin=20, zmax=95,
            colorbar=dict(title="車速 km/h"),
            hovertemplate="路段 %{y}<br>時段 %{x}:00<br>預估車速 %{z:.0f} km/h<extra></extra>",
        ))
        fig_hm.update_layout(
            xaxis_title="時段（小時）", yaxis_title="路段里程（km）",
            height=max(280, 20 * len(pivot)), margin=dict(l=80, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

        # 嚴重壅塞路段清單
        severe = sub[sub["預估車速"] < 40]
        if not severe.empty:
            st.markdown("### 嚴重壅塞路段（預估車速 < 40 km/h）")
            sev_sum = severe.groupby(["GantryFrom", "GantryTo", "km_from"], as_index=False).agg(
                最早=("時段", "min"), 最晚=("時段", "max"), 最低車速=("預估車速", "min"),
            ).sort_values("km_from")
            for _, r in sev_sum.iterrows():
                st.markdown(f"- **km {r['km_from']:.1f}**（{r['GantryFrom']}→{r['GantryTo']}）：最低 {r['最低車速']:.0f} km/h，{r['最早']}–{r['最晚']}")
        else:
            st.success("該日所選區間無嚴重壅塞路段（預估車速皆 ≥ 40 km/h）")

        # 歷史同期對照（改用區間總旅程時間：分鐘）
        href = load_historical_ref()
        if href is not None:
            href_sub = href[
                (href["weekday"] == sel_date.weekday())
                & (href["corridor_id"] == use_cor)
                & (href["km_from"] >= km_lo - 1.0)
                & (href["km_from"] <= km_hi)
            ]
            if not href_sub.empty:
                st.markdown("### 歷史同期參考（高公局同星期幾平均旅程時間）")
                href_slot = href_sub.groupby("time_slot_15m", as_index=False).agg(歷史旅程時間=("hist_p50", "sum"))
                href_slot["小時"] = (href_slot["time_slot_15m"] // 4).astype(int)
                hh = href_slot.groupby("小時", as_index=False).agg(歷史旅程時間=("歷史旅程時間", "mean"))
                cmp = hourly[["小時", "平均P50"]].merge(hh, on="小時", how="left")
                x_lbl = [f"{int(h):02d}:00" for h in cmp["小時"]]
                fig_cmp = go.Figure()
                fig_cmp.add_trace(go.Bar(
                    x=x_lbl, y=cmp["平均P50"].round(1), name="預測旅程時間 (分)",
                    marker_color="#3498db",
                    hovertemplate="時段 %{x}<br>預測旅程時間：%{y:.1f} 分<extra></extra>",
                ))
                fig_cmp.add_trace(go.Scatter(
                    x=x_lbl, y=cmp["歷史旅程時間"].round(1), name="歷史同期平均 (分)",
                    mode="lines+markers", line=dict(color="#e74c3c", width=2.2),
                    hovertemplate="時段 %{x}<br>歷史同期平均：%{y:.1f} 分<extra></extra>",
                ))
                fig_cmp.update_layout(
                    height=340, xaxis_title="時段", yaxis_title="旅程時間（分鐘）",
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    margin=dict(l=50, r=20, t=40, b=40),
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

# ==================== TAB 3: 昨日實測驗證（僅限過去已發生日期） ====================
with tab_verify:
    st.markdown("### 過去實測驗證：事前預測（D-1）vs 高公局 TDCS 實際路況")
    st.caption(f"僅開放「已發生之過去日期（早於系統今日 {TODAY}）」的高公局實際資料對照；未來日期不會顯示實際路況。")

    raw_v_dates = sorted(v9_cor_df["date"].dt.date.unique(), reverse=True) if v9_cor_df is not None else list(reversed(available_dates))
    v_dates = [d for d in raw_v_dates if d < TODAY]
    vc1, vc2, vc3 = st.columns([2, 2, 1])
    with vc1:
        ver_date = st.selectbox(
            "選擇過去日期（已公布高公局實際資料）",
            v_dates, index=0, format_func=fmt_day_label, key="ver_date",
        )
    with vc2:
        ver_dir = st.radio(
            "檢驗方向",
            [f"去程：{start_ic} → {end_ic}（{out_dir_zh}）", f"回程：{end_ic} → {start_ic}（{ret_dir_zh}）"],
            horizontal=True, key="ver_dir",
        )
    with vc3:
        ver_scope = st.radio("比對粒度", ["走廊全線 (純原因 0歷史)", "所選交流道區間"], key="ver_scope")

    ver_cor = out_cor if ver_dir.startswith("去程") else ret_cor
    ver_route_txt = f"{start_ic} → {end_ic}" if ver_dir.startswith("去程") else f"{end_ic} → {start_ic}"

    if ver_scope == "走廊全線 (純原因 0歷史)" and v9_cor_df is not None:
        vsub = v9_cor_df[(v9_cor_df["corridor_id"] == ver_cor) & (v9_cor_df["date"] == pd.Timestamp(ver_date))].sort_values("time_slot_15m").copy()
        if vsub.empty:
            st.warning("該日期無純原因走廊實測對照資料。")
        else:
            vsub["時段"] = vsub["time_slot_15m"].apply(lambda s: f"{int(s)//4:02d}:{(int(s)%4)*15:02d}")
            vsub["誤差_min"] = (vsub["p50_cor"] - vsub["y_true_tt"]).round(1)
            mae = float(np.mean(np.abs(vsub["y_true_tt"] - vsub["p50_cor"])))
            mape = float(np.mean(np.abs(vsub["y_true_tt"] - vsub["p50_cor"]) / np.maximum(vsub["y_true_tt"], 1.0)) * 100.0)
            cov = float(np.mean(vsub["y_true_tt"] <= vsub["p90_cor"]) * 100.0)
            mae_h1 = float(np.mean(np.abs(vsub["y_true_tt"] - vsub["p50_h1"])))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("D-1 純原因誤差 (MAE)", f"{mae:.1f} 分")
            m2.metric("平均相對誤差 (MAPE)", f"{mape:.1f}%")
            m3.metric("P90 風險區間涵蓋率", f"{cov:.1f}%")
            m4.metric("出發前 1h 修正誤差", f"{mae_h1:.1f} 分")

            fig_v = go.Figure()
            fig_v.add_trace(go.Scatter(
                x=vsub["時段"], y=vsub["p90_cor"].round(1),
                mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            fig_v.add_trace(go.Scatter(
                x=vsub["時段"], y=vsub["p50_cor"].round(1),
                mode="lines", fill="tonexty", fillcolor="rgba(59, 130, 246, 0.22)",
                line=dict(color="#2563EB", width=2.2),
                name="純原因事前預測 P50（0 歷史，含 P90 風險帶）",
                customdata=vsub["p90_cor"].round(1),
                hovertemplate="時段 %{x}<br>D-1 預測 P50：%{y:.1f} 分<br>D-1 風險上界 P90：%{customdata:.1f} 分<extra></extra>",
            ))
            fig_v.add_trace(go.Scatter(
                x=vsub["時段"], y=vsub["p50_h1"].round(1),
                mode="lines", line=dict(color="#10B981", width=1.8, dash="dot"),
                name="出發前 1h 即時修正 (Ridge)",
                hovertemplate="時段 %{x}<br>H-1h 修正預測：%{y:.1f} 分<extra></extra>",
            ))
            fig_v.add_trace(go.Scatter(
                x=vsub["時段"], y=vsub["y_true_tt"].round(1),
                mode="lines", line=dict(color="#0F172A", width=2.2),
                name="高公局 TDCS 實際旅行時間",
                customdata=vsub["誤差_min"],
                hovertemplate="時段 %{x}<br>高公局實際：%{y:.1f} 分<br>預測誤差：%{customdata:+.1f} 分<extra></extra>",
            ))
            fig_v.update_layout(
                title=f"{ver_cor} 全線 — {fmt_day_label(ver_date)} 事前預測 vs 高公局實際（每 15 分鐘）",
                xaxis_title="時段", yaxis_title="旅行時間（分鐘）", height=400,
                hovermode="x unified", legend=dict(orientation="h", y=1.08),
            )
            st.plotly_chart(fig_v, use_container_width=True)

            with st.expander("逐 15 分鐘預測 vs 實際明細表"):
                show = vsub[["時段", "p50_cor", "p90_cor", "p50_h1", "y_true_tt", "誤差_min"]].copy()
                for c in ("p50_cor", "p90_cor", "p50_h1", "y_true_tt"):
                    show[c] = show[c].round(1)
                show.columns = ["時段", "D-1 純原因P50(分)", "風險上界P90(分)", "H-1h 即時修正(分)", "高公局實際(分)", "D-1 誤差(分)"]
                st.dataframe(show, use_container_width=True, hide_index=True)
    else:
        # 所選交流道區間：路段預測 vs section_features_2026.parquet 真實觀測
        psub = hist_df[
            (hist_df["corridor_id"] == ver_cor)
            & (hist_df["date"] == pd.Timestamp(ver_date))
            & (hist_df["km_from"] >= km_lo - 1.0)
            & (hist_df["km_from"] <= km_hi)
        ]
        act = load_section_actual_2026_day(ver_date.strftime("%Y-%m-%d"), ver_cor, km_lo, km_hi)
        if psub.empty or act.empty:
            st.warning("該日期／交流道區間缺少高公局實測或預測資料。")
        else:
            psub = normalize_section_units(psub)
            pred_slot = psub.groupby("time_slot_15m", as_index=False).agg(pred_tt=("路段旅行時間_min", "sum"))
            mrg = pred_slot.merge(act, on="time_slot_15m", how="inner").sort_values("time_slot_15m")
            mrg["時段"] = mrg["time_slot_15m"].apply(lambda s: f"{int(s)//4:02d}:{(int(s)%4)*15:02d}")
            mrg["誤差_min"] = (mrg["pred_tt"] - mrg["actual_tt"]).round(1)
            mae = float(np.mean(np.abs(mrg["actual_tt"] - mrg["pred_tt"])))
            mape = float(np.mean(np.abs(mrg["actual_tt"] - mrg["pred_tt"]) / np.maximum(mrg["actual_tt"], 1.0)) * 100.0)

            m1, m2, m3 = st.columns(3)
            m1.metric("區間平均誤差 (MAE)", f"{mae:.1f} 分")
            m2.metric("區間相對誤差 (MAPE)", f"{mape:.1f}%")
            m3.metric("實測最塞耗時", f"{mrg['actual_tt'].max():.1f} 分")

            fig_vs = go.Figure()
            fig_vs.add_trace(go.Scatter(x=mrg["時段"], y=mrg["pred_tt"].round(1), mode="lines",
                                        line=dict(color="#2563EB", width=2.2), name="路段模型 D-1 預測"))
            fig_vs.add_trace(go.Scatter(x=mrg["時段"], y=mrg["actual_tt"].round(1), mode="lines",
                                        line=dict(color="#0F172A", width=2.2), name="高公局 TDCS 實際"))
            fig_vs.update_layout(
                title=f"{hw} {ver_route_txt} — {fmt_day_label(ver_date)} 路段預測 vs 高公局實際",
                xaxis_title="時段", yaxis_title="區間旅行時間（分鐘）", height=390,
                hovermode="x unified", legend=dict(orientation="h", y=1.08),
            )
            st.plotly_chart(fig_vs, use_container_width=True)

st.info("預測為出發前一日（D-1）事前規劃模型，實際路況請搭配高公局 1968 即時路況。")
