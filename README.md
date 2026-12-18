# 台灣國道旅行時間事前預測系統（7 欄極簡純因果架構）

基於交通部高公局 TDCS M05A（2021–2026 年、314 門架路段、5,713 萬筆實測資料），以**僅 7 個白話純因果特徵（零歷史塞車時間、零 `sin/cos`、零冗餘）＋ 對數壅塞倍率 `log(T / FF_past30)` ＋ 單一 LightGBM ＋ Conformal P90 ＋ 20 行 Ridge H-1h 即時修正**，在嚴格跨年度 2026 外部 47 天（27,072 筆）留出測試達成：

- **全體 D-1 MAE**：**`6.55 分`**（`MAPE 4.48%`、P90 涵蓋 `92.5%`），勝過 100 欄複雜模型 V11（`6.93 分`）
- **連假 D-1 MAE**：**`7.33 分`**（`MAPE 4.78%`），勝過 V11（`7.74 分`）與 8 欄版（`7.42 分`）
- **出發前 1 小時即時修正（H-1h）**：**`4.11 分`**（`MAPE 3.13%`）；春節初六國 5 北向 **`2.09 分`**
- **長途 >200km `<20%` 達標率**：**`98.5%`**（超越高公局 1968 公開基準 `97.7%`）
- **防洩漏擾動檢核**：未來資料注入 `+500 分` 變動量 **`diff = 0.0`**

### 線上互動與一鍵執行
- **公開預報網站**：https://allenbear23.github.io/taiwan-freeway-congestion/
- **Google Colab 一鍵執行**：https://colab.research.google.com/github/allenbear23/taiwan-freeway-congestion/blob/main/Taiwan_Freeway_PureCause_Final_Colab.ipynb

---

## 專案結構

```text
highwaypredict/
├── REPORT_WRITING_GUIDE.md                 # 期末報告撰寫指南與數據總表
├── Taiwan_Freeway_PureCause_Final_Colab.ipynb  # Colab 執行與驗證筆記本
├── Taiwan_Freeway_Final_Presentation.pptx  # 極簡宋體簡報檔（10 頁）
├── app.py                                  # 本地 Streamlit 互動查詢網站
├── data/                                   # 2021–2026 原始與整理後 TDCS 資料
├── simple_pipeline/                        # 核心建模與驗證程式（7 支）
│   ├── features.py                         # 7 欄純因果特徵＋2021–2027 確定性日曆
│   ├── train_corridor.py                   # 6 條走廊主模型（LightGBM + P90 + H-1h）
│   ├── train_section.py                    # 314 路段模型＋超額延滯對帳
│   ├── train_section_h1.py                 # 314 路段 H-1h 即時修正
│   ├── shap_waterfall.py                   # 單時段 TreeSHAP 分鐘數歸因＋2027 推論
│   ├── ablation_8to3.py                    # 8→3 欄特徵消融驗證
│   └── make_figures.py                     # 300-DPI 報告圖表生成
├── outputs/simple_v1/                      # 訓練成品、圖表、消融結果與影片
│   ├── Taiwan_Freeway_Blender_3D_Final.mp4 # 3 分 13 秒 1080p Blender 3D 簡報影片
│   ├── corridor/                           # 6 條走廊 .joblib 模型、2026 預測與權重表
│   ├── section/                            # 314 路段預測與驗證指標
│   ├── figures/                            # 報告用圖表（sfig1–sfig8）
│   └── minimal_ablation/                   # 8→3 欄消融對照圖與數據表
├── web/ + scripts/                         # GitHub Pages 靜態網站與 JSON 匯出
└── video_blender/ + video_remotion/        # Blender 5.3 3D 動畫與 Remotion 合成專案
```

## 快速執行
```bash
# 重新訓練 7 欄走廊主模型並執行 2026 外部驗證
.venv/bin/python -m simple_pipeline.train_corridor

# 啟動本地互動網站（含 2027 即時推論與 SHAP 歸因瀑布圖）
./run_website.sh
```
