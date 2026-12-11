from __future__ import annotations
import pandas as pd, requests
from pathlib import Path
STATIONS = {"TPE": (25.0330, 121.5654), "YLP": (24.9918, 121.6300), "TAY": (24.9936, 121.3010)}
START, END = "2026-01-01", "2026-11-20"
URL = "https://archive-api.open-meteo.com/v1/archive"
OUT = Path("data/external/weather")
for name, (lat, lon) in STATIONS.items():
    r = requests.get(URL, params={"latitude": lat, "longitude": lon, "start_date": START, "end_date": END, "hourly": "precipitation,temperature_2m", "timezone": "Asia/Taipei"}, timeout=120)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame({"datetime": pd.to_datetime(h["time"]), "precip_mm": h["precipitation"], "temp_c": h["temperature_2m"]})
    existing = OUT / f"hourly_{name}.csv"
    old = pd.read_csv(existing)
    old["datetime"] = pd.to_datetime(old["datetime"])
    combined = pd.concat([old, df], ignore_index=True).drop_duplicates("datetime")
    combined.to_csv(existing, index=False, encoding="utf-8-sig")
    print(f"{name}: total {len(combined)}")
