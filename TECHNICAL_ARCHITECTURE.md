# 台灣國道壅塞預測系統 — 技術架構文件

## 1. 專案概述

本系統預測台灣國道（N1/N3/N5）的壅塞狀況，提供：
- **路段級別**（交流道間）的壅塞預測
- **全時段**壅塞視覺化（熱力圖 + 長條圖）
- **出發時段推薦**（考慮行程時間）
- **即時路況** (Nowcast) 整合
- **歷史同期參考**（高公局實際資料）

## 2. 資料來源

### 2.1 高公局 TDCS 資料
- **M05A** (站間平均車速): 每 5 分鐘，每路段
- **M04A** (站間旅行時間): 每 5 分鐘
- **M03A** (通行量統計): 每 5 分鐘
- 來源: tisvcloud.freeway.gov.tw/history/TDCS/M05A/
- 格式: 每日 tar.gz，解壓後為 CSV (每小時一個資料夾)

### 2.2 天氣資料
- 來源: 中央氣象署 (CWA)
- 測站: tpe, tay, ntp, hsc, sua, ylp (6 站)
- 欄位: 降水、溫度、風速、濕度、能見度、氣壓

### 2.3 Google Trends
- 關鍵字: search_anxiety, yi_travel, yi_ritual, yi_marriage 等
- 頻率: 每日

### 2.4 日曆/事件
- 節日、連假、週末、發薪日
- 選舉日 (2024-01-13, 2026-11-28)
- 交管規則 (holiday_controls.csv)

## 3. 資料處理流程

```
原始資料 (TDCS M05A tar.gz)
    ↓ build_section_panel.py
section_panel.parquet (路段級 15-min 面板)
    ↓ build_section_features.py
section_features.parquet (6.28M 行 × 196 欄)
    ↓ train_section_model.py
section_clf.cbm (分類器) + section_reg.cbm (迴歸器)
    ↓ generate_section_predictions.py / predict_section_future.py
section_predictions_YYYY.csv (每路段 × 每 15-min 的預測)
    ↓ app.py
Streamlit 網站
```

### 3.1 面板建構 (build_section_panel.py)
- 從 TDCS M05A 解壓資料計算路段車速
- 壅塞等級: speed >= 80 → 0, 60-80 → 1, 40-60 → 2, <40 → 3
- 輸出: section_panel.parquet (corridor_id, section_id, km_from, dist_km, speed_kmh, volume_15m, travel_time_min, congestion_level)

### 3.2 特徵工程 (build_section_features.py)
- 時間特徵: slot_sin/cos, hour_sin/cos, weekday, month, is_weekend, is_holiday_period
- 節日特徵: event_day_index, days_to_event_start, is_departure_window, is_return_window, holiday_progress
- 天氣特徵: 各測站降水/溫度/風速/濕度 + 差異特徵 (precip_scissors, temp_diff 等)
- Google Trends: search_anxiety, yi_travel 等
- 歷史統計: hist_sec_speed_mean/p10/p90, hist_sec_volume_mean, hist_sec_travel_mean
- 預期心理: next_day_cong, is_anticipatory
- 選舉: is_election_day, days_to_election
- 路段: km_from, dist_km, n_sections, corridor one-hot

### 3.3 特徵數量
- 總計 ~193 個特徵
- 訓練使用其中 ~185 個 (排除 ID/日期/目標欄位)

## 4. 模型架構

### 4.1 兩個模型

| 模型 | 檔案 | 目標 | 演算法 |
|---|---|---|---|
| 分類器 | section_clf.cbm | 壅塞等級 (0-3) | CatBoost MultiClass |
| 迴歸器 | section_reg.cbm | 車速 (km/h) | CatBoost RMSE |

### 4.2 訓練設定
- 訓練: 2023-2024
- 驗證: 2025
- 測試: 2026
- 取樣: 30% (記憶體限制)
- 超參數: iterations=200, depth=6, lr=0.05, l2=3.0
- 早停: 30 輪

### 4.3 預測流程
1. 載入特徵 (section_features.parquet)
2. 填充缺失值
3. 分類器 → y_pred_class (壅塞等級)
4. 迴歸器 → pred_speed (車速)
5. 計算 travel_time = dist / speed × 60
6. 輸出: section_predictions_YYYY.csv

## 5. 網站架構 (app.py)

### 5.1 技術棧
- Streamlit (Python web framework)
- Plotly (互動式圖表)
- Pandas (資料處理)

### 5.2 主要功能
1. **日期選擇**: 今天或未來 7 天
2. **走廊選擇**: N1/N3/N5 × 北/南向
3. **交流道選擇**: 起點/終點 (km 範圍)
4. **壅塞熱力圖**: 各路段 × 時段
5. **每小時長條圖**: 旅行時間 (顏色 = 壅塞等級)
6. **嚴重壅塞路段**: Level 2+ 清單
7. **推薦出發時段**: 考慮行程時間，評分 = 最高壅塞 × 1000 + 總旅行時間
8. **歷史同期參考**: 高公局歷史平均 vs 預測
9. **即時路況 (Nowcast)**: TDX API 或代理資料

### 5.3 資料流
```
使用者選擇 → 載入 section_predictions CSV → 篩選走廊/日期/區間 → 計算車速 → 顯示
```

## 6. 檔案結構

```
highwaypredict/
├── app.py                          # Streamlit 網站
├── train_section_model.py          # 模型訓練
├── predict_section_future.py       # 未來預測
├── generate_section_predictions.py # 歷史預測批次生成
├── build_section_features.py       # 特徵工程
├── build_section_panel.py          # 面板建構
├── fetch_nowcast.py                # 即時路況
├── download_historical.py          # 歷史資料下載
├── add_anticipatory_features.py    # 預期心理特徵
├── TECHNICAL_ARCHITECTURE.md       # 本文件
├── data/
│   ├── processed/
│   │   ├── section_features.parquet    # 特徵 (6.28M × 196)
│   │   ├── section_panel.parquet       # 面板
│   │   ├── historical_ref.parquet      # 歷史參考
│   │   ├── interchange_ref.json        # 交流道 km 對照
│   │   └── days/                       # 每日原始資料
│   └── raw/M05A/                       # 原始 tar.gz
├── outputs/optimized/
│   ├── section_clf.cbm                 # 分類器
│   ├── section_reg.cbm                 # 迴歸器
│   ├── section_feat_cols.json          # 特徵清單
│   ├── section_predictions_YYYY.csv    # 歷史預測
│   ├── section_predictions_future_*.csv # 未來預測
│   └── nowcast_live.csv                # 即時路況
└── src/
    ├── features_v2.py                  # 特徵建構 v2
    └── model_features.py               # 模型特徵
```

## 7. 模型效能

| 指標 | 值 |
|---|---|
| Macro F1 | 0.5343 |
| Speed MAE | 5.51 km/h |
| Severe Recall | ~0.71 |

### 限制
- 95% 準確率不可達 (day-ahead 預測)
- 事故、天氣變化等隨機因素無法預測
- 資料量有限 (4 年)
- 建議改為 nowcast (即時預測) 以提升準確率

## 8. 未來改進方向

1. **下載更多歷史資料** (2016-2022, 需網路)
2. **TDX API 整合** (需註冊)
3. **Nowcast 模式** (即時路況 → 1-2 小時預測)
4. **Ensemble 模型** (CB + LGB + XGB)
5. **深度學習** (需 10+ 年資料)
