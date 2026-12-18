import { useState } from "react";
import { TreeExplainer } from "./TreeExplainer";

const FIG_BASE = "./figures/";

interface PaperFigure {
  id: string;
  file: string;
  title: string;
  caption: string;
}

const PAPER_FIGURES: PaperFigure[] = [
  {
    id: "fig1",
    file: "sfig1_simple_vs_complex.png",
    title: "圖 1｜極簡純因果架構 vs 百欄複雜版（2026 外部 47 天）",
    caption:
      "單一 LightGBM 結合 7 欄零冗餘純因果特徵，全體 D-1 MAE 達 6.55 分（連假 7.33 分），全面超越 100 欄 4 家族複雜研究版 V11（6.93 分）；加上 20 行 Ridge H-1h 即時殘差修正後更壓低至 4.11 分。",
  },
  {
    id: "fig2",
    file: "sfig2_clean_feature_weights.png",
    title: "圖 2｜7 欄零冗餘純因果特徵精確權重（Gain %，總和 100%）",
    caption:
      "移除搶佔 78.9% 權重的歷史塞車時間與三角函數後，模型權重完全透明：當日時段（75.0%）、放假預期心理（11.2%）、星期與月份日曆（9.1%）、連假類別與農曆日序（4.8%）。",
  },
  {
    id: "fig3",
    file: "ablation_8to3_chart.png",
    title: "圖 3｜8 欄 → 3 欄系統性消融實驗（2026 外部留出）",
    caption:
      "移除與 consec_off_so_far > 0 數學等價的 is_day_off 後，7 欄版反創全體 6.55 分、連假 7.33 分最佳表現；再刪除農曆日序（5 欄）或剩餘放假天數（3 欄）時，連假誤差分別跳升至 8.66 分與 11.43 分。",
  },
  {
    id: "fig4",
    file: "sfig6_pure_cause_analysis.png",
    title: "圖 4｜西部幹線 vs 國 5 雪隧因果權重與異常殘差拆解",
    caption:
      "扣除日常週期後，證實連假結構與放假預期心理為造成異常塞車的真正主因，且移除歷史平均表反而消除了跨年基準漂移。",
  },
  {
    id: "fig5",
    file: "sfig3_2026_holidays_d1_vs_h1.png",
    title: "圖 5｜2026 五大連假（春節／228／清明／端午／中秋）D-1 vs H-1h 表現",
    caption:
      "跨五大連假與 6 條走廊全面檢驗：春節 MAE 6.04 分、端午 4.86 分，套用 20 行 Ridge H-1h 即時修正後各連假誤差穩定降至 3.7–5.5 分。",
  },
  {
    id: "fig6",
    file: "sfig4_2026_cny_simple.png",
    title: "圖 6｜2026 春節國道 5 號北向（初一至初六）實測對照",
    caption:
      "模型精準捕捉初三～初五午後北返尖峰，同時準確預測長連假末日初六（2/22）因提早北返分流而順暢（MAE 2.22 分、H-1h 2.09 分、P90 涵蓋率 100%）。",
  },
  {
    id: "fig7",
    file: "sfig5_per_corridor_and_trips.png",
    title: "圖 7｜各走廊全線與 6 條代表性局部交流道表現（超額延滯對帳）",
    caption:
      "以對數壅塞倍率＋超額延滯對帳鎖定自由流底座，全線 314 路段車速 MAE 降至 3.58 km/h（MAPE 4.07%），套用 H-1h 後台北→新竹、台中→高雄等局部區間誤差再降 25–44%。",
  },
  {
    id: "fig8",
    file: "sfig7_shap_case_waterfall.png",
    title: "圖 8｜單時段 TreeSHAP 分鐘數歸因瀑布圖（初四 vs 初六 15:00）",
    caption:
      "透過 LightGBM 原生 pred_contrib 將單一預測拆解為具體分鐘數加減項（可加性誤差 < 10⁻⁶），清楚呈現初四收假心理推升塞車、初六末日回落的量化貢獻。",
  },
  {
    id: "fig9",
    file: "sfig8_rain_mediation_proof.png",
    title: "圖 9｜連假降雨非線性門檻與車流中介效應實證（N = 13,851）",
    caption:
      "小雨～中雨（0.1–20 mm，佔 60.9%）因出遊車流下降反而比晴天快 1.7–4.1 分；惟極端大雨（> 20 mm，佔 5.3%）視線與行車間距惡化壓過減量效應，瞬間反轉慢 +14.0 分。",
  },
];

export function AcademicPaperTab() {
  const [zoomFig, setZoomFig] = useState<PaperFigure | null>(null);

  return (
    <div className="paper-wrap">
      {/* Abstract / Header */}
      <section className="card paper-section">
        <div className="paper-kicker">TECHNICAL METHODOLOGY & EMPIRICAL STUDY</div>
        <h2 className="paper-h1">
          台灣國道旅行時間與風險區間事前預測：基於 7 欄極簡純因果特徵與對數壅塞倍率之架構
        </h2>
        <p className="paper-lead">
          本研究以交通部高速公路局 TDCS M05A（2021–2026 年、國道 1/3/5 號共 314 個門架路段、
          <strong>57,131,712 筆</strong>實測紀錄）建立嚴格跨年度預測系統。透過移除搶佔 78.9%
          權重的歷史旅行時間表與共線三角函數，收斂出<strong>僅 7 個白話純因果特徵</strong>的單一
          LightGBM 架構，在完全未見的 2026 年 47 天（27,072 筆）外部測試中，全體 MAE 達{" "}
          <strong>6.55 分（MAPE 4.48%）</strong>、連假 <strong>7.33 分</strong>、出發前 1 小時即時修正{" "}
          <strong>4.11 分</strong>，長途（&gt;200 km）誤差 &lt;20% 達標率 <strong>98.5%</strong>，
          超越 100 欄複雜模型 V11（6.93 分）與高公局 1968 公開基準（97.7%）。
        </p>

        <div className="paper-stats-grid">
          <div className="pstat">
            <div className="pstat-val">5,713 萬</div>
            <div className="pstat-lbl">2021–2026 M05A 路段樣本</div>
          </div>
          <div className="pstat">
            <div className="pstat-val">7 欄</div>
            <div className="pstat-lbl">零歷史・零 sin/cos 純因果特徵</div>
          </div>
          <div className="pstat">
            <div className="pstat-val">6.55 / 4.11 分</div>
            <div className="pstat-lbl">2026 全體 D-1 / H-1h MAE</div>
          </div>
          <div className="pstat">
            <div className="pstat-val">98.5%</div>
            <div className="pstat-lbl">長途 &gt;200km 達標率（1968: 97.7%）</div>
          </div>
        </div>
      </section>

      {/* Interactive Decision Tree & LightGBM Explainer */}
      <TreeExplainer />

      {/* Section 1: Mathematical Formulation */}
      <section className="card paper-section">
        <h3 className="paper-h2">一、核心數學原理與四階段建模架構</h3>

        <div className="formula-grid">
          <div className="formula-card">
            <div className="formula-title">1. 對數壅塞倍率正規化（Log Congestion Ratio）</div>
            <div className="formula-box">
              <code>y(c, d, t) = ln( T(c, d, t) / FF_past30(c, d) )</code>
            </div>
            <p className="formula-desc">
              其中 <code>FF_past30(c, d)</code> 為嚴格因果 <code>shift(1)</code> 之過去 30 日（
              <code>d-30 .. d-1</code>）凌晨 02:00–05:00 中位數旅行時間。此設計自動消除
              2021–2026 跨年門架校正與車速底盤漂移（2.3%–2.5%），並將長度懸殊 15 倍的 314 門架統一至無因次倍率尺度（
              <code>y = 0</code> 表完全順暢，<code>y = 0.69</code> 表耗時 2 倍）。
            </p>
          </div>

          <div className="formula-card">
            <div className="formula-title">2. 單一任務連續目標 ＋ 樣本加權（LightGBM）</div>
            <div className="formula-box">
              <code>w(d) = 1.25^(yr − max_yr) × (2.5 if 連假 else 1) × (1.8 if 長連假末日 else 1)</code>
            </div>
            <p className="formula-desc">
              捨棄易產生邏輯矛盾的 4 級壅塞分類器，僅以單一 LightGBM 同時預測連續中位數（
              <code>regression_l1</code>，抗突發車禍極端值）與 90 分位上界（<code>quantile α=0.90</code>
              ）。車速由 <code>距離 ÷ 預測時間</code> 反推，確保時間與燈號 100% 物理一致。
            </p>
          </div>

          <div className="formula-card">
            <div className="formula-title">3. 保形風險區間校準（Split Conformal P90）</div>
            <div className="formula-box">
              <code>P90_cal = P90_raw + Quantile_0.90( T_val − P90_raw_val )</code>
            </div>
            <p className="formula-desc">
              校準量 <code>q</code> 嚴格僅在 Stage A（2021–2024 訓練 → 2025 驗證集）上分「連假／非連假」獨立估計，
              凍結後套用至 2026 未見測試集，達成 <strong>92.5%</strong>（連假 93.0%）穩定涵蓋率，不碰任何 2026 標籤。
            </p>
          </div>

          <div className="formula-card">
            <div className="formula-title">4. 出發前 1 小時即時修正（20 行 Ridge H-1h）＋ 超額延滯對帳</div>
            <div className="formula-box">
              <code>r̂(t) = Ridge(α=100)[ r(t-4), r(t-5), r(t-6), r(t-8), r(t-4)-r(t-6), roll4(t-4) ]</code>
            </div>
            <p className="formula-desc">
              嚴格僅讀取出發前 1 小時以前（<code>lag ≥ 4</code>）的實際殘差，線性微調 D-1 預測以捕捉突發事故；
              314 路段層級則採「超額延滯對帳」，鎖定底層自由流時間不動、僅將塞車延滯等比例對齊走廊總和，局部誤差再降 25–44%。
            </p>
          </div>
        </div>
      </section>

      {/* Section 2: Hyperparameters & Validation Protocol */}
      <section className="card paper-section">
        <h3 className="paper-h2">二、完整超參數與嚴格防洩漏驗證規格</h3>
        <div className="two-col-tables">
          <div className="table-wrap">
            <h4 className="sub-h3">LightGBM &amp; Ridge 核心超參數</h4>
            <table className="data-table">
              <thead>
                <tr>
                  <th>參數項目</th>
                  <th>設定值</th>
                  <th>設計目的</th>
                </tr>
              </thead>
              <tbody>
                <tr><td><code>objective</code></td><td><code>regression_l1</code> / <code>quantile(0.90)</code></td><td>MAE 損失抗突發車禍極端值</td></tr>
                <tr><td><code>n_estimators</code></td><td><code>700</code></td><td>小步殘差接力收斂</td></tr>
                <tr><td><code>learning_rate (η)</code></td><td><code>0.03</code></td><td>避免單棵樹過度修正</td></tr>
                <tr><td><code>num_leaves</code></td><td><code>31</code></td><td>限制樹複雜度、防過擬合</td></tr>
                <tr><td><code>min_child_samples</code></td><td><code>50</code></td><td>確保葉節點統計穩定性</td></tr>
                <tr><td><code>subsample / colsample</code></td><td><code>0.80 / 0.85</code></td><td>降低樹間相關性與變異</td></tr>
                <tr><td><code>reg_alpha / reg_lambda</code></td><td><code>0.5 / 5.0</code></td><td>L1/L2 葉權重正則化</td></tr>
                <tr><td><code>categorical_feature</code></td><td><code>weekday, event_code</code></td><td>原生最優子集合分裂</td></tr>
                <tr><td><code>Ridge alpha (H-1h)</code></td><td><code>100.0</code>（僅 2025 擬合）</td><td>防即時殘差過度外推</td></tr>
              </tbody>
            </table>
          </div>

          <div className="table-wrap">
            <h4 className="sub-h3">7 欄零冗餘純因果特徵權重（Gain %）</h4>
            <table className="data-table">
              <thead>
                <tr>
                  <th>特徵欄位</th>
                  <th>群組</th>
                  <th>白話定義</th>
                  <th>Gain %</th>
                </tr>
              </thead>
              <tbody>
                <tr><td><code>time_slot_15m</code></td><td>當日時段</td><td>0–95（00:00–23:45）</td><td><strong>74.98%</strong></td></tr>
                <tr><td><code>consec_off_so_far</code></td><td>預期心理</td><td>已連放天數（0=平日）</td><td><strong>7.21%</strong></td></tr>
                <tr><td><code>weekday</code></td><td>星期月份</td><td>星期幾（0=週一～6=週日）</td><td><strong>5.30%</strong></td></tr>
                <tr><td><code>consec_off_remaining</code></td><td>預期心理</td><td>剩餘放假天數（0=明上班）</td><td><strong>3.95%</strong></td></tr>
                <tr><td><code>month</code></td><td>星期月份</td><td>月份（1～12 月）</td><td><strong>3.78%</strong></td></tr>
                <tr><td><code>days_from_cny_eve</code></td><td>連假農曆</td><td>農曆距除夕天數（初一～初六）</td><td><strong>2.92%</strong></td></tr>
                <tr><td><code>event_code</code></td><td>連假農曆</td><td>連假類別（春節/228/清明等）</td><td><strong>1.87%</strong></td></tr>
              </tbody>
            </table>
            <p className="table-note">
              * 全部 7 欄皆由日期與時間確定性計算（0% 缺失、無需外部即時 API）；未來擾動防洩漏測試 <code>diff = 0.0e+00</code>。
            </p>
          </div>
        </div>
      </section>

      {/* Section 3: Systematic Ablation & 2026 Holdout Benchmark */}
      <section className="card paper-section">
        <h3 className="paper-h2">三、系統性特徵消融與 2026 外部留出基準對照（47 天 / 27,072 筆）</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>模型與特徵組合</th>
                <th>特徵數</th>
                <th>全體 D-1 MAE</th>
                <th>MAPE</th>
                <th>連假 MAE</th>
                <th>非連假 MAE</th>
                <th>長途 &gt;200km &lt;20%</th>
                <th>初六國5北 MAE</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>複雜研究版 V11（4 家族含歷史表）</td>
                <td>100 欄</td>
                <td>6.93 分</td>
                <td>4.86%</td>
                <td>7.74 分</td>
                <td>6.21 分</td>
                <td>97.7%（1968 基準）</td>
                <td>4.99 分</td>
              </tr>
              <tr>
                <td>純因果版（含 sin/cos 與旗標）</td>
                <td>17 欄</td>
                <td>6.42 分</td>
                <td>4.57%</td>
                <td>7.69 分</td>
                <td>5.31 分</td>
                <td>98.9%</td>
                <td>2.66 分</td>
              </tr>
              <tr>
                <td>極簡純白話版（零 sin/cos）</td>
                <td>8 欄</td>
                <td>6.57 分</td>
                <td>4.50%</td>
                <td>7.42 分</td>
                <td>5.82 分</td>
                <td>98.5%</td>
                <td>2.40 分</td>
              </tr>
              <tr className="row-highlight">
                <td><strong>最終採用：零冗餘極簡版（去 is_day_off）</strong></td>
                <td><strong>7 欄</strong></td>
                <td><strong>6.55 分</strong></td>
                <td><strong>4.48%</strong></td>
                <td><strong>7.33 分</strong></td>
                <td>5.87 分</td>
                <td><strong>98.5%</strong></td>
                <td><strong>2.22 分</strong></td>
              </tr>
              <tr className="row-highlight">
                <td><strong>最終 7 欄 ＋ 20 行 Ridge H-1h 即時修正</strong></td>
                <td><strong>7 欄 + H-1h</strong></td>
                <td><strong>4.11 分</strong></td>
                <td><strong>3.13%</strong></td>
                <td><strong>4.47 分</strong></td>
                <td><strong>3.80 分</strong></td>
                <td><strong>99.8%</strong></td>
                <td><strong>2.09 分</strong></td>
              </tr>
              <tr>
                <td>消融：再移除 <code>event_code</code></td>
                <td>6 欄</td>
                <td>6.86 分</td>
                <td>4.62%</td>
                <td>7.33 分</td>
                <td>6.45 分</td>
                <td>98.0%</td>
                <td>2.21 分</td>
              </tr>
              <tr>
                <td>消融：再移除農曆 <code>days_from_cny_eve</code></td>
                <td>5 欄</td>
                <td>7.54 分</td>
                <td>5.01%</td>
                <td>8.66 分</td>
                <td>6.54 分</td>
                <td>97.6%</td>
                <td>3.55 分</td>
              </tr>
              <tr>
                <td>消融：再移除 <code>month</code></td>
                <td>4 欄</td>
                <td>7.78 分</td>
                <td>5.18%</td>
                <td>8.98 分</td>
                <td>6.71 分</td>
                <td>97.3%</td>
                <td>4.12 分</td>
              </tr>
              <tr>
                <td>消融：僅留時段＋星期＋已連放</td>
                <td>3 欄</td>
                <td>8.98 分</td>
                <td>6.04%</td>
                <td>11.43 分</td>
                <td>6.82 分</td>
                <td>95.4%</td>
                <td>3.94 分</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 4: Complete 9 Academic Figures Gallery */}
      <section className="card paper-section">
        <h3 className="paper-h2">四、完整實證圖表（點擊任一圖表可全螢幕放大）</h3>
        <div className="fig-grid">
          {PAPER_FIGURES.map((fig) => (
            <figure key={fig.id} className="fig-card" onClick={() => setZoomFig(fig)}>
              <div className="fig-img-wrap">
                <img src={`${FIG_BASE}${fig.file}`} alt={fig.title} loading="lazy" />
              </div>
              <figcaption className="fig-cap">
                <div className="fig-title">{fig.title}</div>
                <p className="fig-desc">{fig.caption}</p>
              </figcaption>
            </figure>
          ))}
        </div>
      </section>

      {/* Section 5: Reproducibility Links */}
      <section className="card paper-section">
        <h3 className="paper-h2">五、開放資料來源與完全可重現連結</h3>
        <ul className="repro-list">
          <li>
            <strong>主資料集</strong>：交通部高速公路局 TDCS M05A 歷史車流資料（2021–2026，5,713 萬筆路段觀測）
          </li>
          <li>
            <strong>開源程式碼與完整實驗紀錄</strong>：{" "}
            <a href="https://github.com/allenbear23/taiwan-freeway-congestion" target="_blank" rel="noreferrer">
              github.com/allenbear23/taiwan-freeway-congestion
            </a>
          </li>
          <li>
            <strong>Google Colab 一鍵重現驗證</strong>：{" "}
            <a
              href="https://colab.research.google.com/github/allenbear23/taiwan-freeway-congestion/blob/main/Taiwan_Freeway_PureCause_Final_Colab.ipynb"
              target="_blank"
              rel="noreferrer"
            >
              開啟 Taiwan_Freeway_PureCause_Final_Colab.ipynb
            </a>
          </li>
        </ul>
      </section>

      {/* Lightbox Modal for Full-Resolution Zoom */}
      {zoomFig && (
        <div className="lightbox-backdrop" onClick={() => setZoomFig(null)}>
          <div className="lightbox-dialog" onClick={(e) => e.stopPropagation()}>
            <div className="lightbox-header">
              <div className="fig-title">{zoomFig.title}</div>
              <button className="lightbox-close" onClick={() => setZoomFig(null)}>
                關閉 ✕
              </button>
            </div>
            <img
              className="lightbox-img"
              src={`${FIG_BASE}${zoomFig.file}`}
              alt={zoomFig.title}
            />
            <p className="fig-desc" style={{ marginTop: 10 }}>
              {zoomFig.caption}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
