# -*- coding: utf-8 -*-
"""極簡、零共線特徵模組（22 個正交核心特徵，覆蓋 2021–2026 全年）。

去重原則：
  - 時間：移除重複的 hour_sin/cos、日出經過分鐘、距日落分鐘；只留 time_slot_15m + slot_sin/cos。
  - 日曆：移除重複的 is_friday/sunday/monday/weekend/month/week_of_year；只留 weekday + doy_sin/cos + is_day_off + is_school_break。
  - 連假與農曆：以單一 event_code 取代 7 個 one-hot；保留核心結構與農曆精確日序（days_from_cny_eve, days_from_qingming, is_long_hol_last_day）。
  - 歷史統計：只留 3 個嚴格防洩漏（Leave-One-Date-Out）之純旅行時間基準，不混入壅塞等級。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from lunar_python import Solar

ROOT = Path(__file__).resolve().parent.parent

HOLIDAY_EVENTS_21_26: list[dict] = [
    dict(event="中秋", year=2021, start="2021-09-18", end="2021-09-21"),
    dict(event="國慶", year=2021, start="2021-10-09", end="2021-10-11"),
    dict(event="元旦", year=2022, start="2021-12-31", end="2022-01-02"),
    dict(event="春節", year=2022, start="2022-01-29", end="2022-02-06"),
    dict(event="228", year=2022, start="2022-02-26", end="2022-02-28"),
    dict(event="清明", year=2022, start="2022-04-02", end="2022-04-05"),
    dict(event="端午", year=2022, start="2022-06-03", end="2022-06-05"),
    dict(event="中秋", year=2022, start="2022-09-09", end="2022-09-11"),
    dict(event="國慶", year=2022, start="2022-10-08", end="2022-10-10"),
    dict(event="元旦", year=2023, start="2022-12-31", end="2023-01-02"),
    dict(event="春節", year=2023, start="2023-01-20", end="2023-01-29"),
    dict(event="228", year=2023, start="2023-02-25", end="2023-02-28"),
    dict(event="清明", year=2023, start="2023-04-01", end="2023-04-05"),
    dict(event="端午", year=2023, start="2023-06-22", end="2023-06-25"),
    dict(event="中秋", year=2023, start="2023-09-29", end="2023-10-01"),
    dict(event="國慶", year=2023, start="2023-10-07", end="2023-10-10"),
    dict(event="元旦", year=2024, start="2023-12-30", end="2024-01-01"),
    dict(event="春節", year=2024, start="2024-02-08", end="2024-02-14"),
    dict(event="228", year=2024, start="2024-02-28", end="2024-03-03"),
    dict(event="清明", year=2024, start="2024-04-04", end="2024-04-07"),
    dict(event="端午", year=2024, start="2024-06-08", end="2024-06-10"),
    dict(event="中秋", year=2024, start="2024-09-15", end="2024-09-17"),
    dict(event="國慶", year=2024, start="2024-10-10", end="2024-10-13"),
    dict(event="春節", year=2025, start="2025-01-25", end="2025-02-02"),
    dict(event="228", year=2025, start="2025-02-28", end="2025-03-02"),
    dict(event="清明", year=2025, start="2025-04-03", end="2025-04-06"),
    dict(event="端午", year=2025, start="2025-05-30", end="2025-06-01"),
    dict(event="中秋", year=2025, start="2025-10-04", end="2025-10-06"),
    dict(event="國慶", year=2025, start="2025-10-10", end="2025-10-12"),
    dict(event="春節", year=2026, start="2026-02-14", end="2026-02-22"),
    dict(event="228", year=2026, start="2026-02-27", end="2026-03-01"),
    dict(event="清明", year=2026, start="2026-04-03", end="2026-04-06"),
    dict(event="端午", year=2026, start="2026-06-19", end="2026-06-21"),
    dict(event="中秋", year=2026, start="2026-09-25", end="2026-09-27"),
    dict(event="國慶", year=2026, start="2026-10-09", end="2026-10-11"),
    # 2027 Taiwan National Holidays (verified via lunar_python)
    dict(event="元旦", year=2027, start="2027-01-01", end="2027-01-03"),
    dict(event="春節", year=2027, start="2027-02-05", end="2027-02-10"),
    dict(event="228", year=2027, start="2027-02-27", end="2027-03-01"),
    dict(event="清明", year=2027, start="2027-04-03", end="2027-04-06"),
    dict(event="端午", year=2027, start="2027-06-09", end="2027-06-09"),
    dict(event="中秋", year=2027, start="2027-09-15", end="2027-09-15"),
    dict(event="國慶", year=2027, start="2027-10-09", end="2027-10-11"),
]

EVENT_CODE_MAP = {"春節": 1, "228": 2, "清明": 3, "端午": 4, "中秋": 5, "國慶": 6, "元旦": 7}

# 17 個零歷史、零共線純原因核心特徵清單（經 2025 全年消融移除共線欄位 event_total_days 與 days_from_qingming）
PURE_CAUSE_FEATURES: list[str] = [
    # 1. 時間（3 欄：單調時鐘 + 跨午夜週期）
    "time_slot_15m", "slot_sin", "slot_cos",
    # 2. 星期與季節日曆（5 欄）
    "weekday", "doy_sin", "doy_cos", "is_day_off", "is_school_break",
    # 3. 雙向放假預期心理（3 欄）
    "consec_off_so_far", "consec_off_remaining", "is_eve_of_dayoff",
    # 4. 連假結構與農曆日序（6 欄）
    "is_holiday_period", "event_code",
    "event_day_index", "days_to_event_end", "is_long_hol_last_day",
    "days_from_cny_eve",
]
CLEAN_FEATURES: list[str] = list(PURE_CAUSE_FEATURES)

FEATURE_GROUPS: dict[str, list[str]] = {
    "當日時段（幾點幾分）": ["time_slot_15m", "slot_sin", "slot_cos"],
    "星期與季節日曆": ["weekday", "doy_sin", "doy_cos", "is_day_off", "is_school_break"],
    "放假預期心理": ["consec_off_so_far", "consec_off_remaining", "is_eve_of_dayoff"],
    "連假結構與農曆日序": [
        "is_holiday_period", "event_code",
        "event_day_index", "days_to_event_end", "is_long_hol_last_day",
        "days_from_cny_eve",
    ],
}

FEATURE_ZH: dict[str, str] = {
    "hist_hol_tt": "歷史同期旅行時間（連假/平日×時段）",
    "hist_wkd_tt": "歷史同星期旅行時間（星期×時段）",
    "hist_ev_day_tt": "歷史同連假天序旅行時間（節日×第幾天）",
    "time_slot_15m": "當日時段（00:00–23:45）",
    "slot_sin": "時段週期（正弦）",
    "slot_cos": "時段週期（餘弦）",
    "weekday": "星期幾（週一～週日）",
    "doy_sin": "年內季節（正弦）",
    "doy_cos": "年內季節（餘弦）",
    "is_day_off": "是否為放假日（週末或連假）",
    "is_school_break": "是否為寒暑假",
    "consec_off_so_far": "已連續放假天數",
    "consec_off_remaining": "剩餘連假天數（0=明天上班）",
    "is_eve_of_dayoff": "放假前夕（明天放假今晚出發）",
    "is_holiday_period": "是否為連假期間",
    "event_code": "連假類別（春節/228/清明/端午/中秋/國慶）",
    "event_total_days": "連假總天數",
    "event_day_index": "連假第幾天",
    "days_to_event_end": "距連假結束天數",
    "is_long_hol_last_day": "長連假末日旗標（>=8天末日）",
    "days_from_cny_eve": "農曆距除夕天數（初一～初六）",
    "days_from_qingming": "距清明節氣正日天數",
}


def build_clean_calendar_table(start: str = "2021-01-01", end: str = "2027-12-31") -> pd.DataFrame:
    """建立 2021–2026 每日精簡確定性日曆表（零外部依賴、0% 缺失）。"""
    dates = pd.date_range(start, end, freq="D")
    ev_info = {}
    hol_set = set()
    for ev in HOLIDAY_EVENTS_21_26:
        s, e = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])
        tot = int((e - s).days) + 1
        for d in pd.date_range(s, e):
            hol_set.add(d.normalize())
        for d in pd.date_range(s - pd.Timedelta(days=1), e + pd.Timedelta(days=1)):
            dn = d.normalize()
            is_in = (s <= dn <= e)
            if dn not in ev_info or is_in:
                ev_info[dn] = (
                    EVENT_CODE_MAP.get(ev["event"], 0),
                    int(is_in),
                    tot,
                    int((dn - s).days),
                    int((e - dn).days),
                )

    def is_off(d: pd.Timestamp) -> bool:
        return (d in hol_set) or (d.weekday() >= 5)

    cny_eve, qm_day = {}, {}
    for yr in range(2020, 2027):
        for d in pd.date_range(f"{yr}-01-15", f"{yr}-02-25"):
            l = Solar.fromYmd(d.year, d.month, d.day).getLunar()
            if l.getMonth() == 1 and l.getDay() == 1:
                cny_eve[yr] = (d - pd.Timedelta(days=1)).normalize()
                break
        for d in pd.date_range(f"{yr}-04-01", f"{yr}-04-08"):
            if Solar.fromYmd(d.year, d.month, d.day).getLunar().getJieQi() == "清明":
                qm_day[yr] = d.normalize()
                break

    rows = []
    for d in dates:
        dn = d.normalize()
        doy = dn.timetuple().tm_yday
        off_t = is_off(dn)
        off_n = is_off(dn + pd.Timedelta(days=1))
        so_far = 0
        cur = dn
        while is_off(cur) and so_far < 15:
            so_far += 1
            cur -= pd.Timedelta(days=1)
        rem = 0
        cur = dn
        while is_off(cur) and rem < 15:
            rem += 1
            cur += pd.Timedelta(days=1)

        ev_code, is_hol, tot, d_idx, d_end = ev_info.get(dn, (0, 0, 0, -1, -1))
        eve = cny_eve.get(dn.year)
        d_cny = int((dn - eve).days) if eve is not None else 99
        d_cny = d_cny if -5 <= d_cny <= 10 else 20
        qm = qm_day.get(dn.year)
        d_qm = int((dn - qm).days) if qm is not None else 99
        d_qm = d_qm if -4 <= d_qm <= 4 else 20

        is_school = int((dn.month in (7, 8)) or (dn.month == 1 and dn.day >= 20) or (dn.month == 2 and dn.day <= 15))
        rows.append({
            "date": dn,
            "weekday": float(dn.weekday()),
            "doy_sin": math.sin(2.0 * math.pi * doy / 365.25),
            "doy_cos": math.cos(2.0 * math.pi * doy / 365.25),
            "is_day_off": float(off_t),
            "is_school_break": float(is_school),
            "consec_off_so_far": float(so_far),
            "consec_off_remaining": float(rem),
            "is_eve_of_dayoff": float((not off_t) and off_n),
            "is_holiday_period": float(is_hol),
            "event_code": float(ev_code),
            "event_total_days": float(tot),
            "event_day_index": float(d_idx),
            "days_to_event_end": float(d_end),
            "is_long_hol_last_day": float(is_hol and tot >= 8 and d_end == 0),
            "days_from_cny_eve": float(d_cny),
            "days_from_qingming": float(d_qm),
        })
    return pd.DataFrame(rows)


def add_slot_trig(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    sl = d["time_slot_15m"].astype(float)
    d["slot_sin"] = np.sin(2.0 * np.pi * sl / 96.0)
    d["slot_cos"] = np.cos(2.0 * np.pi * sl / 96.0)
    return d


def add_lodo_travel_profiles(train: pd.DataFrame, test: pd.DataFrame, entity_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """嚴格 Leave-One-Date-Out + Empirical Bayes 平滑之 3 欄歷史旅行時間基準（零洩漏）。"""
    tr, te = train.copy(), test.copy()
    for d in (tr, te):
        d["_hr"] = (d["time_slot_15m"] // 4).astype(int)
        d["_hol"] = d["is_holiday_period"].astype(int)
        d["_wkd"] = d["weekday"].astype(int)
        d["_ev"] = d["event_code"].astype(int)
        d["_evd"] = d["event_day_index"].astype(int)

    ent_prior = tr.groupby(entity_col)["travel_time_min"].mean().to_dict()
    specs = [
        ("hist_hol_tt", [entity_col, "_hol", "time_slot_15m"], 8.0),
        ("hist_wkd_tt", [entity_col, "_wkd", "time_slot_15m"], 8.0),
        ("hist_ev_day_tt", [entity_col, "_ev", "_evd", "_hr"], 6.0),
    ]
    for col_out, gkeys, m_sm in specs:
        agg_all = tr.groupby(gkeys, sort=False)["travel_time_min"].agg(["count", "sum"]).reset_index()
        agg_day = tr.groupby(["date"] + gkeys, sort=False)["travel_time_min"].agg(["count", "sum"]).reset_index().rename(
            columns={"count": "d_cnt", "sum": "d_sum"}
        )
        tr_m = tr[gkeys + ["date"]].merge(agg_all, on=gkeys, how="left").merge(agg_day, on=["date"] + gkeys, how="left")
        te_m = te[gkeys].merge(agg_all, on=gkeys, how="left")

        p_tr = tr[entity_col].map(ent_prior).fillna(tr["travel_time_min"].mean()).to_numpy(float)
        p_te = te[entity_col].map(ent_prior).fillna(tr["travel_time_min"].mean()).to_numpy(float)

        c_tr = (tr_m["count"].fillna(0) - tr_m["d_cnt"].fillna(0)).to_numpy(float)
        s_tr = (tr_m["sum"].fillna(0) - tr_m["d_sum"].fillna(0)).to_numpy(float)
        tr[col_out] = (s_tr + m_sm * p_tr) / (c_tr + m_sm)

        c_te = te_m["count"].fillna(0).to_numpy(float)
        s_te = te_m["sum"].fillna(0).to_numpy(float)
        te[col_out] = (s_te + m_sm * p_te) / (c_te + m_sm)

    drop_tmp = ["_hr", "_hol", "_wkd", "_ev", "_evd"]
    return tr.drop(columns=drop_tmp), te.drop(columns=drop_tmp)


def aggregate_corridor_year(yr: int) -> pd.DataFrame:
    fp = ROOT / "data/processed" / f"section_features_{yr}.parquet"
    s = pd.read_parquet(fp, columns=["date", "corridor_id", "time_slot_15m", "dist_km", "speed_kmh", "travel_time_min"])
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    s["w_spd"] = s["speed_kmh"].astype(float) * s["dist_km"].astype(float)
    agg = s.groupby(["date", "corridor_id", "time_slot_15m"], as_index=False, sort=False).agg(
        w_spd=("w_spd", "sum"), dist=("dist_km", "sum"), travel_time_min=("travel_time_min", "sum")
    )
    agg["speed_kmh"] = agg["w_spd"] / np.maximum(agg["dist"], 1e-6)
    return agg[["date", "corridor_id", "time_slot_15m", "speed_kmh", "travel_time_min"]]
