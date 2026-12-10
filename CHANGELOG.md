# CHANGELOG — 期末報告改進（2026-12-10）

依據：`../期末報告改進研究.md`（方向一第 1 優先、方向二第 2 優先、方向五第 5 優先低成本部分）。
**本批次未推到 GitHub，僅改本機工作副本；真實 2026 數字尚未產生（見 §4 缺席說明）。**

## 1. 2026 日曆修正（已核對官方來源）

- `config.py`：2026 連假由暫定改為核定版，移除全部 `tentative=True`；
  新增勞動節 5/1–5/3、光復節 10/24–10/26、行憲紀念日 12/25–12/27；
  中秋結束日由 9/27 改為 9/28（9/25–9/28，含教師節）。
  依據：行政院人事行政總處核定之 115 年政府行政機關辦公日曆表
  （data.gov.tw 資料集 14718 之 115 年 CSV，2026-12-10 實測下載 HTTP 200、
  6,499 bytes、365 列、放假日 120 天、補班日 0 天；9 個連假窗口逐一核對全數放假）。
  2025 年修法後取消補班制度，2026 年無補班日，故 `makeup_week_flag` 在 2026 年恆為 0
  （以真實 2026 日曆 CSV 跑 `build_events` 驗證：9 場連假 makeup 旗標全為 0）。
- `fetch_calendar_once.py`：補上 2026 年檔案 ID `a52331bd-a189-466b-b0f0-cae3062bbf74`
  （data.gov.tw 資料集 14718）；官方 CSV 已下載至
  `data/external/calendar/office_calendar_2026.csv`（SHA256
  `0edd80d368626eb73caa05b6c33400ec9d87691b46834d03936efb91e6a0f00d`）。
  注意：`data/external/` 在 `.gitignore` 內，**不會進版控**，重跑時請用
  `python fetch_calendar_once.py` 重新下載。
- `src/model_features.py`：`YEARS` 由 (2023, 2024, 2025) 擴為 (2023, 2024, 2025, 2026)，
  使日曆載入與事件建構涵蓋 2026 年。
- `generate_policy_rules.py`：`YEARS` 同步擴為 (2023, 2024, 2025, 2026)；
  2026 年交管表沿用同一套規則重建，**仍非官方逐日公告**，檔頭聲明不變。

## 2. 2026 前瞻驗證腳本（新檔，管線備妥、真實數字待資料）

- `prospective_2026.py`：凍結截至 2025 年訓練的模型 C（`--train-years 2023,2024,2025
  --test-years 2026`，沿用 `phase2_model.py` 同一套參數，不重調參），
  對 2026 年連假做真正前瞻測試；分層報告連假場次／走廊／新舊假日型態／尖峰時段；
  與 2025 test 指標並排對照；檢查 `makeup_week_flag` 在 2026 年的行為。
  用法：`python prospective_2026.py --dry-run`（只列計畫，不需資料）、
  `python prospective_2026.py --check-only`（只檢查資料可用性）、
  `python prospective_2026.py`（完整執行，輸出 `outputs/phase2_2026/`）。
  資料缺席時直接結束並報缺席，不編造數字。
- `phase2_model.py`：預測檔名改為跟著測試年份走
  （`predictions_2026.csv` / `predictions_2026_all_models.csv`，原寫死 2025）；
  報告 §7「僅至 11 月 23 日」寫死文字改為面板實際日期範圍。
  其餘建模邏輯、參數、防洩漏設計皆未動。
- `tests/test_prospective_2026.py`（`[MOCK_TEST_ONLY]`）：合成面板端到端測試，
  驗證 2026 有 9 場連假、makeup 恆為 0、中秋 4 天、檔名跟年份走、分層表與報告產出。
  **合成測試跑出的指標不是研究結果，不得引用。**

## 3. 區間校準 CQR（新檔，待真實預測檔重跑）

- `src/calibration.py`：保形分位數回歸。`conformalize_calibration`（校準集 nonconformity
  分數 `max(q_lo−y, y−q_hi)` 的 `ceil((n+1)(1−α))/n` 分位數）、`apply_correction`、
  `interval_metrics`（覆蓋率／平均寬度／Winkler score）、`stratified_coverage`
  （按走廊／壅塞等級／尖峰時段分層）。方法論註解：保形保證依賴可交換性，
  時序資料須用時間在前的校準集（建議 2024 校準、2025 測試），為近似保證；
  覆蓋率須與寬度、Winkler score 一起報。
- 建議用法：train 2023 → calibration 2024 → test 2025（或 train 2023–2024 前半 →
  calibration 後半），校準集與訓練集不重疊且時間在測試集之前；α 事先決定，
  不可在測試集上反覆試 α。

## 4. 決策導向評估＋SHAP（新檔，待真實預測檔重跑）

- `decision_eval.py`：`threshold_scan`（掃描嚴重等級決策閾值，選 recall≥0.7 且
  precision 最高者，無人達標時回 None，不默默放寬）、
  `counterfactual_departure_savings`（p50 最不塞前 3 時段 vs 當日實際最塞時段，
  報平均節省分鐘數與建議有效率，按走廊分層；建議只能用 D-1 前可取得的預測產生）、
  `shap_summary`（TreeExplainer，mean|SHAP| 排序與 dependence 資料，只回傳數字不畫圖）。
  SHAP 解釋的是模型行為而非因果效應。
- `tests/test_calibration_decision.py`（`[MOCK_TEST_ONLY]`）：合成資料測試校準、
  閾值、反事實、SHAP 形狀。

## 5. 缺席說明（誠實揭露，未完成的部分）

- **2026 真實車流面板：缺席。** 2026-12-10 實測，本機 VM 無法連上 TISVCLOUD
  （`tisvcloud.freeway.gov.tw`：Python requests 經出口 proxy 報
  `ProxyError(RemoteDisconnected)`；curl 報 empty reply；不經 proxy 直連報 SSL
  wrong version number；一般網站如 example.com 正常 200）。
  故 2026 年 M05A tar.gz 無法在本機下載，前瞻驗證的真實指標、2026 分層表、
  CQR 校準後數字、SHAP 與出發建議評估皆**尚未產生**。
  請在可連線 TISVCLOUD 的機器上依 README 流程下載 2026 資料、跑清洗管線後，
  執行 `python prospective_2026.py`，再用 `src/calibration.py` 與
  `decision_eval.py` 重跑第 3、4 節。
- **2026 行憲紀念日連假（12/25–12/27）在 2026-12-10 時尚未發生**，
  前瞻驗證當下只能涵蓋已發生的 8 場，該場留作報告繳交後的真正未來預測展示。
- **未動的部分**：`src/final_figures.py` 仍寫死 `predictions_2025.csv`
  （畫 2026 圖前需先加年份參數）；DiD 因果評估（方向三）與門架級時空特徵
  （方向四）本次未做，見研究報告 §6（不要用規則重建表硬做 DiD、不要硬上 GNN）。

## 6. 測試紀錄（2026-12-10，本機 venv：lightgbm 4.7.0 / scikit-learn 1.10.0 / shap 0.54.1 / pyarrow 26.0.1）

- 全套測試（`python -m unittest discover -s tests`，venv 已補齊 requirements.txt）：
  **共 18 項，17 通過、1 跳過、0 失敗，退出碼 0**。
  - `tests/test_prospective_2026.py`：1 項通過（合成面板端到端，含 phase2 訓練約 44 秒）。
    注意：合成面板跑出的 2026 指標（如 Macro F1 0.65、P90 覆蓋率 0.88）**不是研究結果**。
  - `tests/test_calibration_decision.py`：14 項，13 通過、1 跳過（shap 未安裝時拋錯的測試，
    因 shap 已裝而正確跳過）、0 失敗。
  - `tests/test_clean.py`（既有）：3 項全通過。註：系統 python（pandas 2.1.4）下曾出現
    `include_groups` 相容性問題，venv（pandas 隨 lightgbm/scikit-learn 裝入的新版）下無此問題，
    故以 venv 為準；未改 `src/clean.py`。
- `prospective_2026.py --dry-run`：通過，列出 9 場 2026 連假。
- `prospective_2026.py --check-only`：如預期退出碼 1，報面板缺席。
- 2026 日曆邏輯驗證：真實官方 CSV 跑 `build_events`，9 場連假 makeup 旗標全為 0、
  rest_days 與總天數一致、中秋 4 天。
