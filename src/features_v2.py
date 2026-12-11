# -*- coding: utf-8 -*-
"""第二版特徵工程：在原有 D-1 防洩漏框架上，加入更多可事前取得的原因變數。

新增維度
--------
1. 延伸氣象：6 個測站、18 個逐時變數、D-1/D-2/3 日累積、降雨時數、能見度、
   風速、氣壓變化、濕度、體感溫度、土壤含水量、跨站剪刀差。
2. 日曆拓撲：連假進度、去程/回程窗口、方向互動、學校寒暑假、發薪日、
   月初/月底、農民曆宜嫁娶/祭祀/出行。
3. 空間結構：section 面板的最小車速、第 10 百分位、空間標準差、慢速路段
   比例、瓶頸位置、沿線車速梯度、流量變異係數。
4. 歷史同期：新增歷史流量、旅行時間 P90、空間瓶頸統計（僅由 train 擬合，
   train 使用 leave-one-out）。
5. 搜尋訊號：原 8 個關鍵字 + 新抓的「塞車/國道/返鄉/出遊」，取 D-1 與
   7 日相對高點。
6. 短期動態（僅 nowcast 使用）：同日前 1–8 個時階的車速/流量/重車比、
   滾動平均與標準差、前一日同時段、前一週同時段。

所有特徵皆在預測時點前可取得；當日 target（speed/volume/travel/level）
在 day-ahead 模型中完全不使用。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import CONGESTION_LEVELS, HOLIDAY_EVENTS, SLOT_MINUTES
from src import external as ex
from src import model_features as mf

SLOTS_PER_DAY = int(24 * 60 / SLOT_MINUTES)
WEATHER_EXT_STATIONS = ("TPE", "NTP", "TAY", "HSC", "YLP", "SUA")
CORRIDOR_STATIONS = {
    "N1_SB": {"TAY": 0.5, "HSC": 0.5},
    "N5_SB": {"TPE": 0.4, "YLP": 0.4, "SUA": 0.2},
    "N5_NB": {"YLP": 0.5, "SUA": 0.3, "TPE": 0.2},
}
EVENT_CODES = {"NONE": 0, "春節": 1, "228": 2, "清明": 3, "端午": 4, "中秋": 5, "國慶": 6}


# ---------------------------------------------------------------------------
# 1. 面板與 section 空間統計
# ---------------------------------------------------------------------------
def load_panel_with_sections(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    panel, meta = mf.load_panel(root)
    day_dir = root / "data" / "processed" / "days"
    frames = []
    for p in sorted(day_dir.glob("*/section.parquet")):
        frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError(f"找不到 section 面板：{day_dir}/*/section.parquet")
    sec = pd.concat(frames, ignore_index=True)
    sec["date"] = pd.to_datetime(sec["date"], errors="coerce").dt.normalize()
    sec = sec.dropna(subset=["date"])
    sec["corridor_id"] = sec["corridor_id"].astype(str)
    sec["time_slot_15m"] = pd.to_numeric(sec["time_slot_15m"], errors="coerce").astype(int)
    sec["speed_kmh"] = pd.to_numeric(sec["speed_kmh"], errors="coerce")
    sec["volume_15m"] = pd.to_numeric(sec["volume_15m"], errors="coerce")
    sec["travel_time_min"] = pd.to_numeric(sec["travel_time_min"], errors="coerce")
    sec["km_from"] = pd.to_numeric(sec["km_from"], errors="coerce")
    sec["dist_km"] = pd.to_numeric(sec["dist_km"], errors="coerce")

    def _agg(g: pd.DataFrame) -> pd.Series:
        sp = g["speed_kmh"].to_numpy(dtype=float)
        kms = g["km_from"].to_numpy(dtype=float)
        v = g["volume_15m"].fillna(0).to_numpy(dtype=float)
        valid = np.isfinite(sp)
        if not valid.any():
            return pd.Series(dtype=float)
        s = pd.Series(sp[valid])
        order = np.argsort(kms)
        first_speed = float(sp[order[0]]) if np.isfinite(kms[order[0]]) and np.isfinite(sp[order[0]]) else np.nan
        last_speed = float(sp[order[-1]]) if np.isfinite(kms[order[-1]]) and np.isfinite(sp[order[-1]]) else np.nan
        min_idx = int(np.nanargmin(sp))
        min_pos = kms[min_idx]
        span = np.nanmax(kms) - np.nanmin(kms) if np.isfinite(kms).any() else np.nan
        bottleneck_pos = ((min_pos - np.nanmin(kms)) / span) if span and span > 0 else np.nan
        vol_mean = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        vol_std = float(np.nanstd(v, ddof=0)) if np.isfinite(v).sum() > 1 else np.nan
        weights = np.where(np.isfinite(v) & (v > 0), v, 1.0)[valid]
        return pd.Series({
            "sec_speed_min": float(s.min()),
            "sec_speed_p10": float(s.quantile(0.10)),
            "sec_speed_std": float(s.std(ddof=0)) if len(s) > 1 else 0.0,
            "sec_speed_range": float(s.max() - s.min()),
            "sec_slow_share": float((s < 40).mean()),
            "sec_med_share": float((s < 60).mean()),
            "sec_volume_sum": float(np.nansum(v)),
            "sec_volume_cv": float(vol_std / vol_mean) if vol_mean and vol_mean > 0 else np.nan,
            "sec_bottleneck_pos": bottleneck_pos,
            "sec_speed_gradient": last_speed - first_speed,
            "sec_travel_sum": float(g["travel_time_min"].sum()),
            "sec_n_sections": int(len(g)),
            "sec_volume_weighted_speed": float(np.average(sp[valid], weights=weights)),
        })

    agg = (sec.groupby(["date", "corridor_id", "time_slot_15m"], sort=False)
           .apply(_agg, include_groups=False).reset_index())
    # 方向校正：N5_NB 的行車方向是 km 由大到小，梯度需反號。
    north = agg["corridor_id"].eq("N5_NB")
    agg.loc[north, "sec_speed_gradient"] *= -1.0
    panel = panel.merge(agg, on=["date", "corridor_id", "time_slot_15m"], how="left")
    meta["section_rows"] = int(len(sec))
    meta["section_agg_rows"] = int(len(agg))
    return panel, sec, meta


# ---------------------------------------------------------------------------
# 2. 延伸氣象
# ---------------------------------------------------------------------------
def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def load_weather_ext(root: Path) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    daily_by_station: dict[str, pd.DataFrame] = {}
    status: dict[str, str] = {}
    for st in WEATHER_EXT_STATIONS:
        path = root / "data" / "external" / "weather" / f"hourly_ext_{st}.csv"
        if not path.exists():
            status[st] = f"MANUAL_NEEDED:{path}"
            continue
        raw = pd.read_csv(path, encoding="utf-8-sig")
        tcol = mf._find_col(raw.columns, "datetime", "time")
        if tcol is None:
            status[st] = f"UNUSABLE:{path} 缺少時間欄"
            continue
        h = raw.copy()
        h["datetime"] = pd.to_datetime(h[tcol], errors="coerce")
        h = h.dropna(subset=["datetime"])
        h["date"] = h["datetime"].dt.normalize()
        h["hour"] = h["datetime"].dt.hour
        for c in h.columns:
            if c not in ("datetime", "date", "hour"):
                h[c] = pd.to_numeric(h[c], errors="coerce")

        g = h.groupby("date", sort=True)
        daily = pd.DataFrame({
            "precip_sum": g["precipitation"].sum(min_count=1),
            "precip_max": g["precipitation"].max(),
            "rain_hours": g["precipitation"].apply(lambda s: float((s > 0.1).sum())),
            "temp_mean": g["temperature_2m"].mean(),
            "temp_max": g["temperature_2m"].max(),
            "temp_min": g["temperature_2m"].min(),
            "apparent_max": g["apparent_temperature"].max(),
            "humidity_mean": g["relative_humidity_2m"].mean(),
            "humidity_max": g["relative_humidity_2m"].max(),
            "dew_mean": g["dew_point_2m"].mean(),
            "wind_max": g["wind_speed_10m"].max(),
            "gust_max": g["wind_gusts_10m"].max(),
            "pressure_mean": g["pressure_msl"].mean(),
            "pressure_min": g["pressure_msl"].min(),
            "cloud_mean": g["cloud_cover"].mean(),
            "cloud_low_mean": g["cloud_cover_low"].mean(),
            "visibility_min": g["visibility"].min(),
            "soil_moisture_mean": g["soil_moisture_0_to_7cm"].mean(),
        })
        # 分時段雨量
        for label, lo, hi in (("am", 6, 12), ("pm", 12, 18), ("eve", 17, 21)):
            daily[f"precip_{label}"] = (h[h["hour"].between(lo, hi - 1)]
                                        .groupby("date")["precipitation"].sum(min_count=1))
        daily = daily.sort_index()
        # 氣壓變化：D-1 減 D-2
        daily["pressure_change"] = daily["pressure_mean"].diff()
        # 連續降雨天數（截至當日）
        wet = (daily["precip_sum"].fillna(0) > 1.0).astype(int)
        daily["rain_streak"] = wet.groupby((wet == 0).cumsum()).cumsum()
        daily_by_station[st] = daily
        status[st] = "OK"
    return daily_by_station, status


def build_weather_features(panel: pd.DataFrame, weather: dict[str, pd.DataFrame],
                           weather_status: dict[str, str]) -> tuple[pd.DataFrame, dict[str, str]]:
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    out = pd.DataFrame(index=dates)
    src: dict[str, str] = {}

    # 全站 D-1 / D-2 / 3 日累積與跨站剪刀差
    for st, daily in weather.items():
        for col in ("precip_sum", "precip_max", "rain_hours", "temp_mean", "humidity_mean",
                    "wind_max", "visibility_min", "pressure_mean", "cloud_mean",
                    "apparent_max", "soil_moisture_mean"):
            if col not in daily.columns:
                continue
            out[f"{st.lower()}_{col}_d1"] = daily[col].shift(1).reindex(dates)
        if "precip_sum" in daily.columns:
            out[f"{st.lower()}_precip_d2"] = daily["precip_sum"].shift(2).reindex(dates)
            out[f"{st.lower()}_precip_3d"] = (daily["precip_sum"].shift(1)
                                              .rolling(3, min_periods=1).sum().reindex(dates))
        if "rain_streak" in daily.columns:
            out[f"{st.lower()}_rain_streak_d1"] = daily["rain_streak"].shift(1).reindex(dates)

    if "TPE" in weather and "YLP" in weather:
        out["precip_scissors_tpe_ylp_d1"] = out["tpe_precip_sum_d1"] - out["ylp_precip_sum_d1"]
        out["temp_diff_tpe_ylp_d1"] = out["tpe_temp_mean_d1"] - out["ylp_temp_mean_d1"]
        out["humidity_diff_tpe_ylp_d1"] = out["tpe_humidity_mean_d1"] - out["ylp_humidity_mean_d1"]
    if "TPE" in weather and "HSC" in weather:
        out["precip_scissors_tpe_hsc_d1"] = out["tpe_precip_sum_d1"] - out["hsc_precip_sum_d1"]
    if "YLP" in weather and "SUA" in weather:
        out["precip_scissors_ylp_sua_d1"] = out["ylp_precip_sum_d1"] - out["sua_precip_sum_d1"]

    # 氣溫距平：以 train 年份（2023–2024）的月均值為基準
    if "TPE" in weather:
        d = weather["TPE"]
        clim = d.loc[d.index.year.isin((2023, 2024))].groupby(
            d.loc[d.index.year.isin((2023, 2024))].index.month)["temp_mean"].mean()
        month = pd.Index(dates.month)
        out["tpe_temp_anomaly_d1"] = (d["temp_mean"].shift(1).reindex(dates).to_numpy()
                                      - clim.reindex(month).to_numpy())

    # 走廊別加權氣象
    cor_rows = []
    for cor, weights in CORRIDOR_STATIONS.items():
        parts = {}
        for st, w in weights.items():
            if st not in weather:
                continue
            d = weather[st]
            for col in ("precip_sum", "precip_max", "rain_hours", "humidity_mean",
                        "wind_max", "visibility_min", "temp_mean", "cloud_mean"):
                if col in d.columns:
                    parts.setdefault(col, []).append((w, d[col].shift(1)))
        if not parts:
            continue
        row = {"date": dates, "corridor_id": cor}
        for col, items in parts.items():
            total_w = sum(w for w, _ in items)
            row[f"cor_{col}_d1"] = sum(w * s.reindex(dates).to_numpy() for w, s in items) / total_w
        # D-2 與 3 日累積
        p_items = [(w, weather[st]["precip_sum"]) for st, w in weights.items() if st in weather]
        if p_items:
            total_w = sum(w for w, _ in p_items)
            p = sum(w * s for w, s in p_items) / total_w
            row["cor_precip_d2"] = p.shift(2).reindex(dates).to_numpy()
            row["cor_precip_3d"] = p.shift(1).rolling(3, min_periods=1).sum().reindex(dates).to_numpy()
            row["cor_precip_change"] = (p.shift(1) - p.shift(2)).reindex(dates).to_numpy()
        cor_rows.append(pd.DataFrame(row))
    cor_weather = pd.concat(cor_rows, ignore_index=True) if cor_rows else pd.DataFrame()

    out = out.reset_index().rename(columns={"index": "date"})
    if not cor_weather.empty:
        out = out.merge(cor_weather, on="date", how="outer")
    for st in weather:
        src[f"{st.lower()}_precip_sum_d1"] = weather_status.get(st, "UNKNOWN")
    return out, src


# ---------------------------------------------------------------------------
# 3. 日曆、學校、農民曆
# ---------------------------------------------------------------------------
def _school_break(d: pd.Timestamp) -> tuple[int, float]:
    """回傳 (是否寒暑假, 距離開學天數比例)。以台灣常見學制近似。"""
    y = d.year
    winter = (pd.Timestamp(f"{y}-01-21"), pd.Timestamp(f"{y}-02-10"))
    summer = (pd.Timestamp(f"{y}-07-01"), pd.Timestamp(f"{y}-08-31"))
    for start, end in (winter, summer):
        if start <= d <= end:
            total = max((end - start).days, 1)
            return 1, float((d - start).days / total)
    return 0, np.nan


def build_calendar_features(panel: pd.DataFrame, calendar: pd.DataFrame,
                            events: pd.DataFrame) -> pd.DataFrame:
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    cal = calendar.dropna(subset=["date"]).set_index("date") if not calendar.empty else pd.DataFrame()
    rows = []
    for d in dates:
        row = {
            "date": d,
            "event_type": "NONE", "event_code": 0, "event_day_index": 0,
            "is_holiday_period": 0, "event_total_days": 0,
            "days_to_event_end": np.nan, "days_to_event_start": np.nan,
            "days_since_event_end": np.nan, "leave_leverage": np.nan,
            "makeup_week_flag": np.nan, "is_window_start": 0, "is_window_end": 0,
            "is_departure_window": 0, "is_return_window": 0, "holiday_progress": np.nan,
            "is_long_weekend": 0,
        }
        best = None
        for ev in events.itertuples():
            if ev.window_start <= d <= ev.window_end:
                best = ev
                break
        if best is not None:
            in_core = best.start <= d <= best.end
            row.update({
                "event_type": best.event,
                "event_code": EVENT_CODES.get(best.event, 0),
                "event_day_index": int((d - best.start).days) + 1 if in_core else 0,
                "is_holiday_period": int(in_core),
                "event_total_days": int(best.total_days),
                "days_to_event_end": int((best.end - d).days) if in_core else np.nan,
                "days_to_event_start": int((best.start - d).days) if d < best.start else 0,
                "days_since_event_end": int((d - best.end).days) if d > best.end else 0,
                "leave_leverage": float(best.total_days) / max(best.leave_days, 1),
                "makeup_week_flag": float(best.makeup_week_flag),
                "is_window_start": int(d == best.window_start),
                "is_window_end": int(d == best.window_end),
                "is_departure_window": int(in_core and (d - best.start).days <= 1),
                "is_return_window": int(in_core and (best.end - d).days <= 1),
                "holiday_progress": (float((d - best.start).days) / max(best.total_days - 1, 1)
                                     if in_core else np.nan),
                "is_long_weekend": int(best.total_days >= 4),
            })
        else:
            # 非連假窗口：計算距下一個/上一個連假的距離（上限 30 天）
            starts = [ev.start for ev in events.itertuples() if ev.start > d]
            ends = [ev.end for ev in events.itertuples() if ev.end < d]
            if starts:
                row["days_to_event_start"] = min(30, int((min(starts) - d).days))
            if ends:
                row["days_since_event_end"] = min(30, int((d - max(ends)).days))
        sb, sb_progress = _school_break(d)
        row["is_school_break"] = sb
        row["school_break_progress"] = sb_progress
        row["is_friday"] = int(d.weekday() == 4)
        row["is_sunday"] = int(d.weekday() == 6)
        row["is_monday"] = int(d.weekday() == 0)
        row["is_month_start"] = int(d.day <= 5)
        row["is_month_end"] = int(d.day >= 25)
        row["is_payday"] = int(d.day in (5, 10, 15, 25))
        row["day_of_year_sin"] = np.sin(2 * np.pi * d.dayofyear / 365.25)
        row["day_of_year_cos"] = np.cos(2 * np.pi * d.dayofyear / 365.25)
        row["month"] = d.month
        row["week_of_year"] = int(d.isocalendar().week)
        if isinstance(cal, pd.DataFrame) and not cal.empty and d in cal.index:
            row["is_day_off"] = int(bool(cal.at[d, "is_day_off"])) if "is_day_off" in cal.columns else np.nan
        else:
            row["is_day_off"] = np.nan
        rows.append(row)
    out = pd.DataFrame(rows)

    # 農民曆（事前可知）
    lunar, lunar_status = ex.load_lunar(dates)
    if not lunar.empty:
        lunar = lunar.copy()
        lunar["date"] = pd.to_datetime(lunar["date"], errors="coerce").dt.normalize()
        keep = lunar[["date", "yi_marriage", "yi_ritual", "yi_travel"]].copy()
        for c in ("yi_marriage", "yi_ritual", "yi_travel"):
            keep[c] = keep[c].astype(int)
        out = out.merge(keep, on="date", how="left")
    return out


# ---------------------------------------------------------------------------
# 4. Google Trends（原檔 + 新抓檔）
# ---------------------------------------------------------------------------
def load_trends_all(root: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    frames = []
    status: dict[str, str] = {}
    main = root / "data" / "external" / "trends" / "trends_TW.csv"
    if main.exists():
        d = pd.read_csv(main, encoding="utf-8-sig")
        d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
        d = d.dropna(subset=["date"]).drop_duplicates("date").set_index("date")
        frames.append(d)
        status["main"] = "OK"
    else:
        status["main"] = f"MANUAL_NEEDED:{main}"
    extra = root / "data" / "external" / "trends" / "trends_extra_TW.csv"
    if extra.exists():
        d = pd.read_csv(extra, encoding="utf-8-sig")
        d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
        d = d.dropna(subset=["date"]).drop_duplicates("date").set_index("date")
        frames.append(d)
        status["extra"] = "OK"
    else:
        status["extra"] = f"MANUAL_NEEDED:{extra}"
    if not frames:
        return pd.DataFrame(), status
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.sort_index(), status


def build_trends_features(panel: pd.DataFrame, trends: pd.DataFrame) -> pd.DataFrame:
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    out = pd.DataFrame(index=dates)
    if trends.empty:
        return out.reset_index().rename(columns={"index": "date"})
    num = trends.apply(pd.to_numeric, errors="coerce")
    # 原 8 個關鍵字：平均焦慮指數 + 7 日相對高點
    base_cols = [c for c in ("國5塞車", "高乘載", "替代道路", "台9線", "宜蘭住宿",
                             "雪隧", "國道5號", "天氣") if c in num.columns]
    if base_cols:
        base = num[base_cols]
        out["search_anxiety_d1"] = base.mean(axis=1).shift(1).reindex(dates)
        out["search_anxiety_roll7_d1"] = base.mean(axis=1).rolling(7, min_periods=1).mean().shift(1).reindex(dates)
        out["search_anxiety_delta_d1"] = (base.mean(axis=1).shift(1)
                                          - base.mean(axis=1).rolling(7, min_periods=1).mean().shift(1)).reindex(dates)
    for c in ("天氣", "高乘載", "雪隧", "國道5號"):
        if c in num.columns:
            key = {"天氣": "weather", "高乘載": "hov", "雪隧": "tunnel", "國道5號": "freeway5"}[c]
            out[f"trend_{key}_d1"] = num[c].shift(1).reindex(dates)
    # 新關鍵字
    extra_map = {"塞車": "jam", "國道": "freeway", "返鄉": "return", "出遊": "trip"}
    extra_cols = [c for c in extra_map if c in num.columns]
    for c in extra_cols:
        out[f"trend_{extra_map[c]}_d1"] = num[c].shift(1).reindex(dates)
    if extra_cols:
        out["trend_extra_mean_d1"] = num[extra_cols].mean(axis=1).shift(1).reindex(dates)
        out["trend_extra_delta_d1"] = (num[extra_cols].mean(axis=1).shift(1)
                                       - num[extra_cols].mean(axis=1).rolling(7, min_periods=1).mean().shift(1)).reindex(dates)
    return out.reset_index().rename(columns={"index": "date"})


# ---------------------------------------------------------------------------
# 5. 歷史同期統計（含流量、旅行時間 P90、空間結構）
# ---------------------------------------------------------------------------
HISTORY_COLUMNS = {
    "hist_mean_speed": "speed_kmh",
    "hist_mean_level": "congestion_level",
    "hist_severe_rate": "severe_flag",
    "hist_mean_heavy_share": "heavy_share",
    "hist_mean_volume": "volume_15m",
    "hist_mean_travel": "travel_time_min",
    "hist_sec_speed_min": "sec_speed_min",
    "hist_sec_speed_std": "sec_speed_std",
    "hist_sec_slow_share": "sec_slow_share",
    "hist_sec_gradient": "sec_speed_gradient",
    "hist_sec_bottleneck_pos": "sec_bottleneck_pos",
    "hist_sec_volume_cv": "sec_volume_cv",
}


def historical_quantile(train: pd.DataFrame, target: pd.DataFrame, source: str,
                        q: float, name: str, leave_one_out: bool) -> pd.Series:
    """以 corridor×slot（再退到 corridor）計算歷史分位數；train 用 LOO。"""
    out = pd.Series(np.nan, index=target.index, dtype=float)
    for keys in (("corridor_id", "time_slot_15m"), ("corridor_id",)):
        gb = train.groupby(list(keys), sort=False, dropna=False)
        for key, g in gb:
            key = key if isinstance(key, tuple) else (key,)
            mask = np.ones(len(target), dtype=bool)
            for k, v in zip(keys, key):
                mask &= target[k].eq(v).to_numpy()
            sel = target.index[mask]
            if len(sel) == 0:
                continue
            if leave_one_out:
                if len(g) <= 1:
                    continue
                for i in sel:
                    if pd.notna(out.at[i]):
                        continue
                    rest = g.drop(index=i)[source].dropna()
                    if len(rest):
                        out.at[i] = float(rest.quantile(q))
            else:
                rest = g[source].dropna()
                if len(rest):
                    missing = out.loc[sel].isna()
                    if missing.any():
                        out.loc[sel[missing.to_numpy()]] = float(rest.quantile(q))
        # 下一層只補仍為 NaN 的列
        if out.notna().all():
            break
    return out


def add_historical_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """只在 train 擬合，映射到 test；train 以 LOO 避免自洩漏。"""
    hist_train = mf.historical_features(train, train, HISTORY_COLUMNS, leave_one_out=True)
    hist_test = mf.historical_features(train, test, HISTORY_COLUMNS, leave_one_out=False)
    for col in hist_train.columns:
        train[col] = hist_train[col].to_numpy()
        test[col] = hist_test[col].to_numpy()
    for q, tag in ((0.9, "p90"),):
        train[f"hist_{tag}_volume"] = historical_quantile(
            train, train, "volume_15m", q, f"hist_{tag}_volume", leave_one_out=True).to_numpy()
        test[f"hist_{tag}_volume"] = historical_quantile(
            train, test, "volume_15m", q, f"hist_{tag}_volume", leave_one_out=False).to_numpy()
        train[f"hist_{tag}_travel"] = historical_quantile(
            train, train, "travel_time_min", q, f"hist_{tag}_travel", leave_one_out=True).to_numpy()
        test[f"hist_{tag}_travel"] = historical_quantile(
            train, test, "travel_time_min", q, f"hist_{tag}_travel", leave_one_out=False).to_numpy()
    return train, test


# ---------------------------------------------------------------------------
# 6. 短期動態特徵（nowcast 專用；day-ahead 不使用）
# ---------------------------------------------------------------------------
def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["corridor_id", "date", "time_slot_15m"]).copy()
    g = df.groupby(["corridor_id", "date"], sort=False)
    for lag in (1, 2, 3, 4, 8):
        df[f"lag_speed_{lag}"] = g["speed_kmh"].shift(lag)
        df[f"lag_volume_{lag}"] = g["volume_15m"].shift(lag)
    df["lag_heavy_1"] = g["heavy_share"].shift(1)
    df["lag_level_1"] = g["congestion_level"].shift(1)
    df["roll_speed_4_mean"] = g["speed_kmh"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    df["roll_speed_4_std"] = g["speed_kmh"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).std())
    df["roll_speed_8_mean"] = g["speed_kmh"].transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    df["roll_volume_4_mean"] = g["volume_15m"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    df["diff_speed_1"] = g["speed_kmh"].diff(1)
    df["diff_speed_4"] = g["speed_kmh"].diff(4)
    # 前一日同時段、前一週同時段（以 merge 對齊，避免跨日 shift）
    prev = df[["date", "corridor_id", "time_slot_15m", "speed_kmh", "volume_15m"]].copy()
    prev["date"] = prev["date"] + pd.Timedelta(days=1)
    prev = prev.rename(columns={"speed_kmh": "prev_day_speed_same_slot",
                                "volume_15m": "prev_day_volume_same_slot"})
    df = df.merge(prev, on=["date", "corridor_id", "time_slot_15m"], how="left")
    prev7 = df[["date", "corridor_id", "time_slot_15m", "speed_kmh"]].copy()
    prev7["date"] = prev7["date"] + pd.Timedelta(days=7)
    prev7 = prev7.rename(columns={"speed_kmh": "prev_week_speed_same_slot"})
    df = df.merge(prev7, on=["date", "corridor_id", "time_slot_15m"], how="left")
    # 當前觀測（nowcast 的特徵，不是 target）
    df["speed_now"] = df["speed_kmh"]
    df["volume_now"] = df["volume_15m"]
    df["heavy_now"] = df["heavy_share"]
    df["travel_now"] = df["travel_time_min"]
    df["level_now"] = df["congestion_level"]
    return df
