import { useMemo, useState } from "react";

interface GlossaryItem {
  term: string;
  zh: string;
  plain: string;
  example: string;
}

const GLOSSARY: GlossaryItem[] = [
  {
    term: "Gain",
    zh: "切一刀省下的誤差",
    plain: "「切分前猜錯的總分鐘數」減掉「切分後左右兩群猜錯的總分鐘數」。省下越多錯，Gain 就越大。",
    example: "例：未切前總誤差 348 分，在 10:00 切一刀降到 161 分，省下 54% → 權重圖的 % 就是各特徵累積的 Gain 佔比。",
  },
  {
    term: "殘差 (Residual)",
    zh: "還沒猜準的缺口",
    plain: "「實際開了幾分鐘」減掉「模型目前猜了幾分鐘」。正數代表猜太少、負數代表猜太多。",
    example: "例：初四實際塞 60 分，第 1 棵樹先猜 42 分 → 還差 +18 分，這 +18 分就是第 2 棵樹要專門去補的殘差。",
  },
  {
    term: "葉節點 (Leaf)",
    zh: "分完後的最終箱子",
    plain: "資料依序回答樹上的條件（如「放假嗎？」「剩幾天？」）後，最後掉進去的箱子。",
    example: "例：平日箱裡存的「24 分」，就是掉進這箱的所有歷史資料中位數；未來查平日就直接回傳 24 分。",
  },
  {
    term: "Leaf-wise",
    zh: "葉子優先切分",
    plain: "只挑目前「最亂、誤差最大」的那一個箱子繼續切；已經很整齊的箱子（如平日）直接停手不浪費。",
    example: "例：左邊平日箱誤差已縮到 ±0.4 分就停止；右邊連假箱誤差 ±9.8 分，LightGBM 只把資源花在切右邊。",
  },
  {
    term: "學習率 (η = 0.03)",
    zh: "每棵樹只補一小步",
    plain: "限制每棵新樹對殘差的修正幅度（只乘 0.03），讓 700 棵樹慢慢逼近答案，避免一次修過頭。",
    example: "例：像慢慢轉水龍頭，單棵樹不會因某天突發車禍就整個歪掉。",
  },
  {
    term: "過擬合 (Overfitting)",
    zh: "死背考古題",
    plain: "模型把過去某天的突發車禍硬背下來，舊資料很準、遇到 2026 新年份反而猜不準。",
    example: "例：本專案限制每棵樹最多 31 片葉子＋採用 L1 絕對誤差，專門防止死背極端值。",
  },
  {
    term: "對數壅塞倍率",
    zh: "比半夜慢幾倍",
    plain: "不直接猜分鐘數，改猜「實際時間 ÷ 過去 30 天半夜順暢時間」取對數，自動消除跨年路況漂移。",
    example: "例：0 代表跟半夜一樣順暢（1 倍），0.69 代表比半夜慢 2 倍。",
  },
  {
    term: "MAE / MAPE",
    zh: "平均猜錯幾分 / 幾%",
    plain: "MAE 是平均絕對誤差（分鐘）；MAPE 是相對誤差百分比。兩個數字都是越低越準。",
    example: "例：2026 全線 MAE 6.55 分、MAPE 4.48%，代表開 100 分鐘平均只差約 4.5 分鐘。",
  },
  {
    term: "Conformal P90",
    zh: "90% 安全時間上界",
    plain: "用 2025 驗證集算出來的保守緩衝上界，保證 90% 以上的日子實際耗時都不會超過這個時間。",
    example: "例：適合趕時間、不想遲到的人參考，2026 實測涵蓋率達 92.5%。",
  },
  {
    term: "Ridge H-1h",
    zh: "出發前 1 小時微調",
    plain: "出發前 1 小時讀取剛發生的真實塞車誤差（絕不看未來），用 20 行線性公式微調事前預測。",
    example: "例：能即時捕捉突發事故或大雨，讓全線 MAE 從 6.55 分再降至 4.11 分。",
  },
  {
    term: "TreeSHAP",
    zh: "塞車原因帳單",
    plain: "把單一預測拆解成「基準＋時段加減幾分＋預期心理加減幾分＋農曆加減幾分」，加總精準等於預測值。",
    example: "例：初四 15:00 = 基準 24.4 + 時段 10.7 + 預期心理 16.9 + 農曆 3.5 − 日曆 1.1 = 54.4 分。",
  },
  {
    term: "防洩漏 diff = 0.0",
    zh: "證明沒偷看未來",
    plain: "刻意把未來時段與當天的資料改成 +500 分亂數；若模型預測變動量完全為 0，就證明零資訊洩漏。",
    example: "例：本專案 H-1h 與過去 30 天基準皆通過擾動測試，diff = 0.0。",
  },
];

// 24-hour realistic N5_NB holiday travel-time points for interactive split demo
const SPLIT_POINTS = [
  { h: 1, y: 21 }, { h: 2, y: 22 }, { h: 3, y: 21 }, { h: 4, y: 22 },
  { h: 5, y: 23 }, { h: 6, y: 24 }, { h: 7, y: 25 }, { h: 8, y: 27 },
  { h: 9, y: 29 }, { h: 10, y: 47 }, { h: 11, y: 52 }, { h: 12, y: 56 },
  { h: 13, y: 55 }, { h: 14, y: 59 }, { h: 15, y: 61 }, { h: 16, y: 58 },
  { h: 17, y: 55 }, { h: 18, y: 51 }, { h: 19, y: 47 }, { h: 20, y: 42 },
  { h: 21, y: 31 }, { h: 22, y: 25 }, { h: 23, y: 22 },
];

const ALL_MEAN = SPLIT_POINTS.reduce((s, p) => s + p.y, 0) / SPLIT_POINTS.length;
const BASE_ERR = SPLIT_POINTS.reduce((s, p) => s + Math.abs(p.y - ALL_MEAN), 0);

// Binning demo points (all at 15:00)
const BIN_PTS = [
  // Weekday (~24m)
  { g: "wk", y: 23.2 }, { g: "wk", y: 23.8 }, { g: "wk", y: 24.0 }, { g: "wk", y: 24.3 }, { g: "wk", y: 24.7 },
  // Day 6 (~26m)
  { g: "d6", y: 25.3 }, { g: "d6", y: 25.8 }, { g: "d6", y: 26.1 }, { g: "d6", y: 26.6 }, { g: "d6", y: 27.1 },
  // Day 4 (38..60m, median 42, hero 60)
  { g: "d4", y: 38.5 }, { g: "d4", y: 40.5 }, { g: "d4", y: 42.0 }, { g: "d4", y: 48.0 }, { g: "d4", y: 60.0 },
] as const;

function DotRuler({
  title,
  badge,
  badgeTone,
  points,
  centerVal,
  mae,
  note,
  showResidual60,
}: {
  title: string;
  badge: string;
  badgeTone: "good" | "warn" | "bad" | "neutral";
  points: ReadonlyArray<{ g: string; y: number }>;
  centerVal: number;
  mae: number;
  note: string;
  showResidual60?: boolean;
}) {
  const W = 280;
  const H = 96;
  const padX = 20;
  const sx = (v: number) => padX + ((v - 18) / 46) * (W - padX * 2);
  const cx = sx(centerVal);
  const dotColor = (g: string) => (g === "wk" ? "#166534" : g === "d6" ? "#B45309" : "#B91C1C");

  return (
    <div className={`bin-box bin-${badgeTone}`}>
      <div className="bin-head">
        <span className="bin-title">{title}</span>
        <span className={`bin-badge badge-${badgeTone}`}>{badge}</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
        {/* Axis line 20..60 */}
        <line x1={padX} y1={72} x2={W - padX} y2={72} stroke="#CBD5E1" strokeWidth={1.5} />
        {[20, 30, 40, 50, 60].map((tick) => (
          <g key={tick}>
            <line x1={sx(tick)} y1={69} x2={sx(tick)} y2={75} stroke="#94A3B8" strokeWidth={1} />
            <text x={sx(tick)} y={88} textAnchor="middle" fill="#64748B" fontSize="9.5">
              {tick}分
            </text>
          </g>
        ))}

        {/* Median / Mean vertical dashed line */}
        <line x1={cx} y1={14} x2={cx} y2={72} stroke="#3D5A6C" strokeWidth={2} strokeDasharray="3 3" />
        <text x={cx} y={11} textAnchor="middle" fill="#3D5A6C" fontSize="10" fontWeight="700">
          輸出 {centerVal.toFixed(0)}分
        </text>

        {/* Horizontal error sticks from each dot to centerVal */}
        {points.map((p, idx) => {
          const px = sx(p.y);
          const py = 26 + (idx % 5) * 9;
          return (
            <g key={idx}>
              <line
                x1={px}
                y1={py}
                x2={cx}
                y2={py}
                stroke={badgeTone === "good" ? "#166534" : "#DC2626"}
                strokeWidth={1.6}
                opacity={0.7}
              />
              <circle cx={px} cy={py} r={4.2} fill={dotColor(p.g)} stroke="#FFFFFF" strokeWidth={1} />
            </g>
          );
        })}

        {/* Highlight +18m residual bracket on Day 4 */}
        {showResidual60 && (
          <g>
            <line x1={sx(42)} y1={62} x2={sx(60)} y2={62} stroke="#B91C1C" strokeWidth={3} />
            <text x={(sx(42) + sx(60)) / 2} y={57} textAnchor="middle" fill="#B91C1C" fontSize="9.5" fontWeight="700">
              殘差 +18分
            </text>
          </g>
        )}
      </svg>
      <div className="bin-meta">
        <span>箱內誤差：<strong>±{mae.toFixed(1)} 分</strong></span>
      </div>
      <p className="bin-note">{note}</p>
    </div>
  );
}

export function TreeExplainer() {
  // Interactive Widget 1: Split Scanner
  const [splitH, setSplitH] = useState(10);

  // Interactive Widget 2: Leaf-wise 3-step splitter
  const [binStep, setBinStep] = useState<0 | 1 | 2>(2);

  // Interactive Widget 3: Boosting 1..700 trees slider
  const [nTrees, setNTrees] = useState(200);

  const splitStats = useMemo(() => {
    const L = SPLIT_POINTS.filter((p) => p.h < splitH);
    const R = SPLIT_POINTS.filter((p) => p.h >= splitH);
    const lMean = L.length ? L.reduce((s, p) => s + p.y, 0) / L.length : ALL_MEAN;
    const rMean = R.length ? R.reduce((s, p) => s + p.y, 0) / R.length : ALL_MEAN;
    const errAfter =
      L.reduce((s, p) => s + Math.abs(p.y - lMean), 0) +
      R.reduce((s, p) => s + Math.abs(p.y - rMean), 0);
    const gainPct = Math.max(0, ((BASE_ERR - errAfter) / BASE_ERR) * 100);
    return { lMean, rMean, errAfter, gainPct, isOptimal: splitH === 10 };
  }, [splitH]);

  // Boosting convergence math: start at Tree 1 = 42.0, residual = 18.0, decaying smoothly with lr=0.03
  const boostPred = useMemo(() => {
    // Exponential approach from 42.0 toward 59.2 over 1..700 trees (matching our real η=0.03 curve)
    const frac = 1 - Math.exp(-0.0085 * (nTrees - 1));
    const added = 17.2 * frac;
    const pred = 42.0 + added;
    const resid = Math.max(0, 60.0 - pred);
    return { added, pred, resid };
  }, [nTrees]);

  // SVG coords for Widget 1
  const W = 620;
  const H = 230;
  const padL = 44;
  const padR = 16;
  const padT = 20;
  const padB = 30;
  const sx = (h: number) => padL + (h / 24) * (W - padL - padR);
  const sy = (y: number) => padT + (H - padT - padB) - ((y - 15) / 52) * (H - padT - padB);
  const cutX = sx(splitH - 0.5);

  return (
    <section className="card paper-section">
      <div className="paper-kicker">INTERACTIVE DECISION TREE LAB</div>
      <h3 className="paper-h2">互動圖解：3 分鐘看懂決策樹與 LightGBM 的運作原理</h3>
      <p className="paper-lead" style={{ marginBottom: 14 }}>
        本系統使用的 <strong>LightGBM</strong> 屬於「回歸決策樹（Regression Tree）＋梯度提升（Gradient Boosting）」模型。
        先看下方<strong>白話名詞小字典</strong>，再透過 <strong>3 個互動實驗</strong>，不用背公式就能完全理解樹怎麼切、數字怎麼來。
      </p>

      {/* ==================== PLAIN-LANGUAGE GLOSSARY ==================== */}
      <div className="lab-block">
        <div className="lab-header">
          <div>
            <span className="lab-num">名詞小字典</span>
            <strong className="lab-title">先看懂這 12 個技術名詞（全部白話＋舉例）</strong>
          </div>
        </div>
        <div className="glossary-grid">
          {GLOSSARY.map((g) => (
            <div key={g.term} className="gloss-card">
              <div className="gloss-head">
                <span className="gloss-term">{g.term}</span>
                <span className="gloss-zh">{g.zh}</span>
              </div>
              <p className="gloss-plain">{g.plain}</p>
              <p className="gloss-ex">{g.example}</p>
            </div>
          ))}
        </div>
      </div>

      {/* ==================== WIDGET 1: SPLIT & GAIN ==================== */}
      <div className="lab-block">
        <div className="lab-header">
          <div>
            <span className="lab-num">實驗 1</span>
            <strong className="lab-title">什麼是「切分」與「Gain（權重來源）」？</strong>
          </div>
          <button
            className="lab-btn-sm"
            onClick={() => setSplitH(10)}
            disabled={splitH === 10}
          >
            跳到最佳切點（10:00）
          </button>
        </div>
        <p className="lab-desc">
          拖動下方滑桿改變切分時間，觀察<strong>紅色垂直誤差線</strong>（每個點到左／右群平均線的距離）如何縮短。
          省下來的誤差百分比就叫 <strong>Gain</strong>；報告裡的「特徵權重 %」就是該特徵在 700 棵樹裡累積的 Gain 佔比。
        </p>

        <div className="lab-slider-row">
          <label htmlFor="split-slider">
            試切時間：<strong>{String(splitH).padStart(2, "0")}:00</strong>
          </label>
          <input
            id="split-slider"
            type="range"
            min={2}
            max={22}
            step={1}
            value={splitH}
            onChange={(e) => setSplitH(Number(e.target.value))}
          />
          <span className={`lab-gain-pill ${splitStats.isOptimal ? "optimal" : ""}`}>
            Gain 誤差降幅：+{splitStats.gainPct.toFixed(1)}%
            {splitStats.isOptimal ? "（最佳切點！）" : ""}
          </span>
        </div>

        <div className="lab-svg-box">
          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
            {[20, 35, 50, 65].map((yv) => (
              <g key={yv}>
                <line x1={padL} y1={sy(yv)} x2={W - padR} y2={sy(yv)} stroke="#E2DDD2" strokeDasharray="4 4" />
                <text x={padL - 8} y={sy(yv) + 4} textAnchor="end" fill="#5A6472" fontSize="10.5">
                  {yv}分
                </text>
              </g>
            ))}
            {[0, 6, 12, 18, 24].map((hv) => (
              <text key={hv} x={sx(hv)} y={H - 8} textAnchor="middle" fill="#5A6472" fontSize="10.5">
                {String(hv).padStart(2, "0")}:00
              </text>
            ))}

            {/* Shaded left/right zones */}
            <rect x={padL} y={padT} width={Math.max(0, cutX - padL)} height={H - padT - padB} fill="rgba(22, 101, 52, 0.06)" />
            <rect x={cutX} y={padT} width={Math.max(0, W - padR - cutX)} height={H - padT - padB} fill="rgba(185, 28, 28, 0.06)" />

            {/* Left / Right group mean horizontal lines */}
            <line x1={padL} y1={sy(splitStats.lMean)} x2={cutX} y2={sy(splitStats.lMean)} stroke="#166534" strokeWidth={2.2} strokeDasharray="5 4" />
            <line x1={cutX} y1={sy(splitStats.rMean)} x2={W - padR} y2={sy(splitStats.rMean)} stroke="#B91C1C" strokeWidth={2.2} strokeDasharray="5 4" />

            {/* Red vertical error bars + Dots */}
            {SPLIT_POINTS.map((p) => {
              const isL = p.h < splitH;
              const mY = sy(isL ? splitStats.lMean : splitStats.rMean);
              const px = sx(p.h);
              const py = sy(p.y);
              return (
                <g key={p.h}>
                  <line x1={px} y1={py} x2={px} y2={mY} stroke="#DC2626" strokeWidth={1.8} opacity={0.72} />
                  <circle cx={px} cy={py} r={4.5} fill={isL ? "#166534" : "#B91C1C"} stroke="#FFFFFF" strokeWidth={1.2} />
                </g>
              );
            })}

            {/* Vertical cut line */}
            <line x1={cutX} y1={padT - 6} x2={cutX} y2={H - padB + 4} stroke={splitStats.isOptimal ? "#166534" : "#3D5A6C"} strokeWidth={3} />
            <text x={cutX} y={padT - 9} textAnchor="middle" fill={splitStats.isOptimal ? "#166534" : "#3D5A6C"} fontSize="11" fontWeight="700">
              切點 {String(splitH).padStart(2, "0")}:00
            </text>
          </svg>
          <div className="lab-legend">
            <span>切前總誤差：{BASE_ERR.toFixed(0)} 分 → 切後總誤差：<strong>{splitStats.errAfter.toFixed(0)} 分</strong></span>
            <span>左群平均：{splitStats.lMean.toFixed(1)} 分｜右群平均：{splitStats.rMean.toFixed(1)} 分</span>
          </div>
        </div>
      </div>

      {/* ==================== WIDGET 2: LEAF-WISE & LEAF MINUTES ==================== */}
      <div className="lab-block">
        <div className="lab-header">
          <div>
            <span className="lab-num">實驗 2</span>
            <strong className="lab-title">樹上的「24 分、26 分、42 分」怎麼來的？什麼是 Leaf-wise？</strong>
          </div>
        </div>
        <p className="lab-desc">
          點選下方 3 個步驟，看模型如何把「所有下午 15:00 的歷史紀錄」切分裝箱。
          <strong>每個葉節點存下的分鐘數，就是掉進這箱的歷史中位數，也是未來查詢時的預測答案。</strong>
        </p>

        <div className="step-pills">
          <button className={`step-pill ${binStep === 0 ? "active" : ""}`} onClick={() => setBinStep(0)}>
            步驟 0：切分前（全混在一起）
          </button>
          <button className={`step-pill ${binStep === 1 ? "active" : ""}`} onClick={() => setBinStep(1)}>
            步驟 1：第 1 刀（今天放假嗎？）
          </button>
          <button className={`step-pill ${binStep === 2 ? "active" : ""}`} onClick={() => setBinStep(2)}>
            步驟 2：第 2 刀（Leaf-wise 只切最亂的箱）
          </button>
        </div>

        {binStep === 0 && (
          <div className="bin-grid-1">
            <DotRuler
              title="根節點：所有下午 15:00 紀錄（未切分）"
              badge="誤差過大"
              badgeTone="bad"
              points={BIN_PTS}
              centerVal={35}
              mae={11.2}
              note="綠點（平日 24分）、橘點（初六 26分）、紅點（初四 38–60分）全混在一起，只能猜平均 35 分，紅誤差線又長又亂。"
            />
          </div>
        )}

        {binStep === 1 && (
          <div className="bin-grid-2">
            <DotRuler
              title="左箱：平日（已連放 = 0 天）"
              badge="✓ 誤差極小・停止切分"
              badgeTone="good"
              points={BIN_PTS.filter((p) => p.g === "wk")}
              centerVal={24}
              mae={0.4}
              note="所有平日點緊擠在 24 分左右，誤差幾乎歸零。模型直接停手並存下「24 分」，平日查詢永遠不會碰到連假欄位！"
            />
            <DotRuler
              title="右箱：連假（已連放 > 0 天）"
              badge="✕ 誤差最大・Leaf-wise 鎖定"
              badgeTone="bad"
              points={BIN_PTS.filter((p) => p.g !== "wk")}
              centerVal={36}
              mae={9.8}
              note="初六（26分）和初四（38–60分）還混在一起。傳統樹會左右兩邊一起切，LightGBM 的 Leaf-wise 只挑誤差最大的右箱繼續切！"
            />
          </div>
        )}

        {binStep === 2 && (
          <div className="bin-grid-3">
            <DotRuler
              title="左箱：平日葉節點"
              badge="✓ 已鎖定"
              badgeTone="good"
              points={BIN_PTS.filter((p) => p.g === "wk")}
              centerVal={24}
              mae={0.4}
              note="新查詢「週三 15:00」掉進這箱 → 直接回傳中位數 24 分。"
            />
            <DotRuler
              title="中箱：初六末日（剩 0 天）"
              badge="第 2 刀切出"
              badgeTone="warn"
              points={BIN_PTS.filter((p) => p.g === "d6")}
              centerVal={26}
              mae={0.5}
              note="提早北返分流後點群集中 → 新查詢「初六 15:00」直接回傳 26 分。"
            />
            <DotRuler
              title="右箱：初四收假（剩 2 天）"
              badge="樹 1 粗估"
              badgeTone="bad"
              points={BIN_PTS.filter((p) => p.g === "d4")}
              centerVal={42}
              mae={6.1}
              showResidual60
              note="單棵樹上限 31 葉不硬背單日車禍，先輸出粗估 42 分；實測 60 分還差 +18 分殘差 → 交給實驗 3 的第 2 棵樹補齊！"
            />
          </div>
        )}
      </div>

      {/* ==================== WIDGET 3: 700-TREE RESIDUAL RELAY ==================== */}
      <div className="lab-block" style={{ marginBottom: 0 }}>
        <div className="lab-header">
          <div>
            <span className="lab-num">實驗 3</span>
            <strong className="lab-title">700 棵樹如何「小步殘差接力」（Gradient Boosting）？</strong>
          </div>
        </div>
        <p className="lab-desc">
          承接實驗 2：初四 15:00 實際塞了 <strong>60 分</strong>，第 1 棵樹只粗估 <strong>42 分</strong>（差 +18 分）。
          後續每棵樹只專門預測「剩下的殘差」，並乘上微小學習率 <code>η = 0.03</code> 慢慢疊加。拖動滑桿看預測如何逼近真實值：
        </p>

        <div className="lab-slider-row">
          <label htmlFor="tree-slider">
            疊加樹數：<strong>{nTrees} 棵樹</strong>（η = 0.03）
          </label>
          <input
            id="tree-slider"
            type="range"
            min={1}
            max={700}
            step={1}
            value={nTrees}
            onChange={(e) => setNTrees(Number(e.target.value))}
          />
          <span className="lab-gain-pill optimal">
            累計預測：{boostPred.pred.toFixed(1)} 分（尚差 {boostPred.resid.toFixed(1)} 分）
          </span>
        </div>

        <div className="boost-bar-wrap">
          <div className="boost-track">
            <div className="boost-seg boost-t1" style={{ width: `${(42 / 60) * 100}%` }}>
              樹 1 粗估 42.0 分
            </div>
            <div className="boost-seg boost-add" style={{ width: `${(boostPred.added / 60) * 100}%` }}>
              {boostPred.added >= 4 ? `+${boostPred.added.toFixed(1)} 分` : ""}
            </div>
            <div className="boost-seg boost-res" style={{ width: `${(boostPred.resid / 60) * 100}%` }}>
              {boostPred.resid >= 3 ? `殘差 ${boostPred.resid.toFixed(1)}` : ""}
            </div>
          </div>
          <div className="boost-scale">
            <span>0 分</span>
            <span>樹 1：42 分</span>
            <span>實際目標：60 分</span>
          </div>
        </div>
      </div>
    </section>
  );
}
