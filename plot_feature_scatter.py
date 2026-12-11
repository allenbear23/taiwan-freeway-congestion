# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(".").resolve()
OUT = ROOT / "outputs/optimized"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(ROOT / "data/processed/section_features.parquet")
df["date"] = pd.to_datetime(df["date"]).dt.normalize()

# Sample for speed
sample = df.sample(n=50000, random_state=42).reset_index(drop=True)

# Features to plot
features = [
    ("hist_sec_speed_p10", "歷史速度 P10 (km/h)"),
    ("hist_sec_speed_mean", "歷史平均速度 (km/h)"),
    ("next_day_cong", "隔天預期壅塞"),
    ("is_anticipatory", "預期心理旗標"),
    ("time_slot_15m", "時段 (15-min)"),
    ("km_from", "位置 (km)"),
    ("volume_15m", "車流量"),
    ("holiday_progress", "連假進度"),
]

fig = make_subplots(rows=2, cols=4, subplot_titles=[f[1] for f in features])

for idx, (feat, label) in enumerate(features):
    row = idx // 4 + 1
    col = idx % 4 + 1
    # Bin by feature value and compute mean congestion
    if feat in sample.columns:
        # For continuous, bin into 20 quantiles
        if sample[feat].nunique() > 20:
            sample[f"{feat}_bin"] = pd.qcut(sample[feat], q=20, duplicates="drop")
            agg = sample.groupby(f"{feat}_bin", observed=True).agg(
                x=(feat, "mean"),
                y=("congestion_level", "mean"),
                n=("congestion_level", "size"),
            ).reset_index(drop=True)
        else:
            agg = sample.groupby(feat).agg(
                x=(feat, "mean"),
                y=("congestion_level", "mean"),
                n=("congestion_level", "size"),
            ).reset_index(drop=True)
        
        fig.add_trace(go.Scatter(
            x=agg["x"], y=agg["y"], mode="markers+lines",
            marker=dict(size=agg["n"]/agg["n"].max()*20 + 5, color=agg["y"],
                        colorscale="RdYlGn_r", cmin=0, cmax=3),
            name=label, showlegend=False,
            hovertemplate=f"{label}=%{{x:.1f}}<br>平均壅塞=%{{y:.2f}}<br>n=%{{marker.size:.0f}}<extra></extra>",
        ), row=row, col=col)
        fig.update_xaxes(title_text=label, row=row, col=col)
        fig.update_yaxes(title_text="平均壅塞等級", row=row, col=col, range=[0, 3.2])

fig.update_layout(height=600, width=1200, title_text="特徵 vs 壅塞等級 散佈圖 (n=50,000)")
fig.write_html(str(OUT / "feature_scatter.html"))
print(f"Saved: {OUT / 'feature_scatter.html'}")

# Also print correlation
print("\n=== Correlation with congestion_level ===")
for feat, label in features:
    if feat in sample.columns:
        corr = sample[feat].corr(sample["congestion_level"])
        print(f"  {feat:25s}: r = {corr:+.4f}")
