# -*- coding: utf-8 -*-
"""抓 Open-Meteo ERA5 延伸氣象變數（多測站、多欄位），供第二版特徵工程使用。

輸出：data/external/weather/hourly_ext_{station}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

STATIONS = {
    "TPE": (25.0330, 121.5654),  # 台北
    "NTP": (25.0114, 121.4618),  # 板橋
    "TAY": (24.9936, 121.3010),  # 桃園
    "HSC": (24.8138, 120.9675),  # 新竹
    "YLP": (24.9918, 121.6300),  # 宜蘭
    "SUA": (24.5960, 121.8500),  # 蘇澳
}
VARIABLES = (
    "temperature_2m,relative_humidity_2m,dew_point_2m,apparent_temperature,"
    "precipitation,rain,showers,weather_code,pressure_msl,cloud_cover,"
    "cloud_cover_low,cloud_cover_mid,cloud_cover_high,wind_speed_10m,"
    "wind_gusts_10m,wind_direction_10m,visibility,soil_moisture_0_to_7cm"
)
START, END = "2022-12-01", "2025-12-31"
URL = "https://archive-api.open-meteo.com/v1/archive"
OUT = Path("data/external/weather")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (lat, lon) in STATIONS.items():
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": START, "end_date": END,
            "hourly": VARIABLES,
            "timezone": "Asia/Taipei",
        }
        r = requests.get(URL, params=params, timeout=180)
        r.raise_for_status()
        h = r.json()["hourly"]
        df = pd.DataFrame({"datetime": pd.to_datetime(h["time"])})
        for key, values in h.items():
            if key == "time":
                continue
            df[key] = pd.to_numeric(pd.Series(values), errors="coerce")
        fp = OUT / f"hourly_ext_{name}.csv"
        df.to_csv(fp, index=False, encoding="utf-8-sig")
        print(f"{name}: {len(df)} 列 × {len(df.columns)} 欄 -> {fp}")


if __name__ == "__main__":
    main()
