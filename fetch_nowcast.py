# -*- coding: utf-8 -*-
from __future__ import annotations
import sys, os, json, time
from pathlib import Path
import requests
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; use env vars directly

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"

def get_tdx_token(client_id, client_secret):
    url = "https://tdx.transportdata.tw/auth/realms/TDXConnect/protocol/openid-connect/token"
    resp = requests.post(url, data={
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
    }, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=15)
    resp.raise_for_status()
    return resp.json()["access_token"]

def fetch_live_freeway(token):
    url = "https://tdx.transportdata.tw/api/basic/v2/Road/Traffic/Live/Freeway"
    headers = {"Authorization": f"Bearer {token}"}
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()

def nowcast_to_df(data):
    rows = []
    items = data.get("LiveTraffics", data) if isinstance(data, dict) else data
    for item in items:
        rows.append({
            "section_id": item.get("SectionID"),
            "travel_speed": item.get("TravelSpeed"),
            "travel_time": item.get("TravelTime"),
            "congestion_level": int(item.get("CongestionLevel", 0)),
            "congestion_level_id": item.get("CongestionLevelID"),
            "data_collect_time": item.get("DataCollectTime"),
        })
    return pd.DataFrame(rows)

def fallback_nowcast():
    """Use most recent day's predictions as pseudo-nowcast when no API available."""
    preds_dir = OUT
    # Find most recent section predictions file
    files = sorted(preds_dir.glob("section_predictions*.csv"))
    if not files:
        return None
    latest = files[-1]
    df = pd.read_csv(latest)
    # Use current hour's data as proxy
    from datetime import datetime
    current_hour = datetime.now().hour
    current_slot = current_hour * 4
    sub = df[df["time_slot_15m"].between(current_slot, current_slot + 3)]
    if sub.empty:
        sub = df
    # Aggregate by section
    agg = sub.groupby("section_id").agg(
        travel_speed=("p50", lambda x: (sub.loc[x.index, "dist_km"] * 60 / x).mean() if x.mean() > 0 else 60),
    ).reset_index()
    agg["data_collect_time"] = f"Proxy from {latest.name}"
    agg["congestion_level"] = 0
    agg["congestion_level_id"] = 0
    agg["travel_time"] = 0
    agg.to_csv(OUT / "nowcast_live.csv", index=False, encoding="utf-8-sig")
    print(f"使用代理資料：{latest.name}，{len(agg)} 筆")
    return agg

def main():
    client_id = os.environ.get("TDX_CLIENT_ID")
    client_secret = os.environ.get("TDX_CLIENT_SECRET")
    
    if client_id and client_secret:
        try:
            print("取得 TDX token...")
            token = get_tdx_token(client_id, client_secret)
            print("取得即時路況...")
            data = fetch_live_freeway(token)
            df = nowcast_to_df(data)
            df.to_csv(OUT / "nowcast_live.csv", index=False, encoding="utf-8-sig")
            print(f"已儲存 {len(df)} 筆即時路況")
            return df
        except Exception as e:
            print(f"TDX API 失敗: {e}")
    
    # Fallback
    print("使用代理模式（最近一天的預測資料）...")
    return fallback_nowcast()

if __name__ == "__main__":
    main()
