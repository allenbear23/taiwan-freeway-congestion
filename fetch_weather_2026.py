# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import requests

STATIONS = {
    "TPE": (25.0330, 121.5654),
    "NTP": (25.0114, 121.4618),
    "TAY": (24.9936, 121.3010),
    "HSC": (24.8138, 120.9675),
    "YLP": (24.9918, 121.6300),
    "SUA": (24.5960, 121.8500),
}
VARIABLES = (
    "temperature_2m,relative_humidity_2m,dew_point_2m,apparent_temperature,"
    "precipitation,rain,showers,weather_code,pressure_msl,cloud_cover,"
    "cloud_cover_low,cloud_cover_mid,cloud_cover_high,wind_speed_10m,"
    "wind_gusts_10m,wind_direction_10m,visibility,soil_moisture_0_to_7cm"
)
START, END = "2026-01-01", "2026-11-20"
URL = "https://archive-api.open-meteo.com/v1/archive"
OUT = Path("data/external/weather")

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
    # append to existing
    existing = OUT / f"hourly_ext_{name}.csv"
    if existing.exists():
        old = pd.read_csv(existing)
        old["datetime"] = pd.to_datetime(old["datetime"])
        combined = pd.concat([old, df], ignore_index=True).drop_duplicates("datetime")
        combined.to_csv(existing, index=False, encoding="utf-8-sig")
        print(f"{name}: +{len(df)} rows, total {len(combined)}")
    else:
        df.to_csv(existing, index=False, encoding="utf-8-sig")
        print(f"{name}: {len(df)} rows")
