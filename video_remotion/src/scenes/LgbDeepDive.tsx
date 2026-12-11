import React from "react";
import { Audio, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { TransitionSeries, linearTiming } from "@remotion/transitions";
import { fade } from "@remotion/transitions/fade";
import { LGB_SCENES } from "../data/lgbData";
import { SceneShell } from "../components/Layout";

export const LGB_TRANSITION = 15;

/* ==================== LGB SCENE 1: Best Split Scanner + Gain Meter ==================== */
const SCATTER_PTS = [
  { h: 1.0, y: 21 }, { h: 2.0, y: 22 }, { h: 3.0, y: 21 }, { h: 4.0, y: 22 },
  { h: 5.0, y: 23 }, { h: 6.0, y: 24 }, { h: 7.0, y: 25 }, { h: 8.0, y: 27 },
  { h: 9.0, y: 29 }, { h: 10.2, y: 48 }, { h: 11.0, y: 53 }, { h: 12.0, y: 56 },
  { h: 13.0, y: 54 }, { h: 14.0, y: 59 }, { h: 15.0, y: 61 }, { h: 16.0, y: 58 },
  { h: 17.0, y: 55 }, { h: 18.0, y: 52 }, { h: 19.0, y: 47 }, { h: 20.0, y: 44 },
  { h: 21.2, y: 31 }, { h: 22.2, y: 25 }, { h: 23.2, y: 22 },
];

const computeGain = (splitH: number) => {
  const allMean = SCATTER_PTS.reduce((a, p) => a + p.y, 0) / SCATTER_PTS.length;
  const baseErr = SCATTER_PTS.reduce((a, p) => a + Math.abs(p.y - allMean), 0);
  const L = SCATTER_PTS.filter((p) => p.h < splitH);
  const R = SCATTER_PTS.filter((p) => p.h >= splitH);
  if (L.length === 0 || R.length === 0) return { gain: 0, lMean: allMean, rMean: allMean };
  const lMean = L.reduce((a, p) => a + p.y, 0) / L.length;
  const rMean = R.reduce((a, p) => a + p.y, 0) / R.length;
  const err = L.reduce((a, p) => a + Math.abs(p.y - lMean), 0) + R.reduce((a, p) => a + Math.abs(p.y - rMean), 0);
  return { gain: Math.max(0, (baseErr - err) / baseErr) * 100, lMean, rMean };
};

export const LgbScene01SplitGain: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Scanner sweeps 3.0 -> 19.5 (frames 80..360), then snaps & locks to optimal 9.8 (frames 360..430)
  let scanH = 3.0;
  if (frame < 80) {
    scanH = 3.0;
  } else if (frame < 360) {
    scanH = interpolate(frame, [80, 360], [3.0, 19.5]);
  } else if (frame < 430) {
    const snap = spring({ frame: frame - 360, fps, config: { damping: 14, stiffness: 110 } });
    scanH = interpolate(snap, [0, 1], [19.5, 9.8]);
  } else {
    scanH = 9.8;
  }

  const locked = frame >= 425;
  const { gain, lMean, rMean } = computeGain(scanH);

  const W = 1140;
  const H = 610;
  const padL = 84;
  const padR = 36;
  const padT = 56;
  const padB = 64;
  const sx = (h: number) => padL + (h / 24) * (W - padL - padR);
  const sy = (y: number) => padT + (H - padT - padB) - ((y - 15) / 55) * (H - padT - padB);
  const scanX = sx(scanH);

  return (
    <div style={{ display: "flex", gap: 30, flex: 1 }}>
      {/* Left: Animated Scatter Plot + Sweeping Split Line */}
      <div style={{ flex: 1.45, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: "1px solid #334155", padding: "16px 20px" }}>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "100%" }}>
          {/* Grid */}
          {[20, 35, 50, 65].map((yv) => (
            <g key={yv}>
              <line x1={padL} y1={sy(yv)} x2={W - padR} y2={sy(yv)} stroke="#1E293B" strokeWidth={2} strokeDasharray="6 6" />
              <text x={padL - 14} y={sy(yv) + 7} textAnchor="end" fill="#94A3B8" fontSize="20" fontWeight="700">{yv}分</text>
            </g>
          ))}
          {[0, 6, 12, 18, 24].map((hv) => (
            <text key={hv} x={sx(hv)} y={H - 18} textAnchor="middle" fill="#94A3B8" fontSize="21" fontWeight="700">{hv}:00</text>
          ))}

          {/* Shaded Left & Right Split Zones */}
          <rect x={padL} y={padT} width={Math.max(0, scanX - padL)} height={H - padT - padB} fill="rgba(59,130,246,0.10)" />
          <rect x={scanX} y={padT} width={Math.max(0, W - padR - scanX)} height={H - padT - padB} fill="rgba(239,68,68,0.10)" />

          {/* Group Mean Horizontal Lines */}
          <line x1={padL} y1={sy(lMean)} x2={scanX} y2={sy(lMean)} stroke="#60A5FA" strokeWidth={4} strokeDasharray="8 6" />
          <line x1={scanX} y1={sy(rMean)} x2={W - padR} y2={sy(rMean)} stroke="#F87171" strokeWidth={4} strokeDasharray="8 6" />

          {/* Data Dots */}
          {SCATTER_PTS.map((pt, idx) => {
            const isLeft = pt.h < scanH;
            const col = isLeft ? "#60A5FA" : "#F87171";
            return (
              <g key={idx}>
                <circle cx={sx(pt.h)} cy={sy(pt.y)} r={11} fill={col} stroke="#070D1A" strokeWidth={2.5} />
              </g>
            );
          })}

          {/* Sweeping Vertical Cut Line */}
          <line x1={scanX} y1={padT - 12} x2={scanX} y2={H - padB + 8} stroke={locked ? "#10B981" : "#38BDF8"} strokeWidth={locked ? 7 : 5} />
          <rect x={scanX - 78} y={padT - 44} width="156" height="38" rx="10" fill={locked ? "#059669" : "#0284C7"} />
          <text x={scanX} y={padT - 19} textAnchor="middle" fill="#FFFFFF" fontSize="20" fontWeight="900">
            {locked ? "最佳切點 10:00" : `試切 ${Math.floor(scanH)}:00`}
          </text>

          {/* Left / Right mean badges */}
          {locked && (
            <>
              <rect x={padL + 30} y={sy(lMean) - 52} width="180" height="40" rx="10" fill="#1E3A8A" />
              <text x={padL + 120} y={sy(lMean) - 25} textAnchor="middle" fill="#93C5FD" fontSize="21" fontWeight="800">左群平均 {Math.round(lMean)} 分</text>
              <rect x={scanX + 40} y={sy(rMean) - 52} width="180" height="40" rx="10" fill="#7F1D1D" />
              <text x={scanX + 130} y={sy(rMean) - 25} textAnchor="middle" fill="#FCA5A5" fontSize="21" fontWeight="800">右群平均 {Math.round(rMean)} 分</text>
            </>
          )}
        </svg>
      </div>

      {/* Right: Live Gain Meter + Weight Explanation */}
      <div style={{ flex: 0.65, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: `2px solid ${locked ? "#10B981" : "#334155"}`, padding: "30px 32px", display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
        <div>
          <div style={{ fontSize: 28, fontWeight: 900, color: "#93C5FD" }}>即時誤差降幅（Gain）</div>
          <div style={{ fontSize: 78, fontWeight: 900, color: locked ? "#34D399" : "#38BDF8", marginTop: 14, fontVariantNumeric: "tabular-nums", lineHeight: 1 }}>
            +{gain.toFixed(1)}%
          </div>
          {/* Vertical Gain Gauge Bar */}
          <div style={{ height: 28, background: "#1E293B", borderRadius: 12, overflow: "hidden", marginTop: 22 }}>
            <div style={{ width: `${Math.min(100, gain * 1.45)}%`, height: "100%", background: locked ? "linear-gradient(90deg,#059669,#34D399)" : "linear-gradient(90deg,#0284C7,#38BDF8)", borderRadius: 12 }} />
          </div>
        </div>

        <div style={{ background: "#0B1220", borderRadius: 18, padding: "22px 24px", border: "1px solid #334155" }}>
          <div style={{ fontSize: 22, color: "#94A3B8", fontWeight: 700 }}>切分狀態</div>
          <div style={{ fontSize: 30, fontWeight: 900, color: locked ? "#6EE7B7" : "#F8FAFC", marginTop: 8 }}>
            {locked ? "✓ 鎖定最大 Gain 切點" : "掃描所有特徵與時間..."}
          </div>
        </div>

        <div style={{ padding: "18px 22px", borderRadius: 16, background: "rgba(59,130,246,0.16)", border: "1px solid #3B82F6", fontSize: 23, fontWeight: 800, color: "#93C5FD", lineHeight: 1.45 }}>
          權重圖的 % ＝ 該特徵累積的總 Gain 佔比
        </div>
      </div>
    </div>
  );
};

/* ==================== LGB SCENE 2: Dual-Case Tree + Leaf-wise Growth ==================== */
export const LgbScene02LeafWise: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const lvl2 = spring({ frame: Math.max(0, frame - 40), fps, config: { damping: 16 } });
  const leafWiseSprout = spring({ frame: Math.max(0, frame - 260), fps, config: { damping: 14, stiffness: 100 } });

  // Blue ball (週三 15:00): top (880, 40) -> root (880, 120) -> left leaf (400, 320) -> bucket (400, 390)
  const bProg = interpolate(frame, [60, 200], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const bx = interpolate(bProg, [0, 0.35, 1], [880, 880, 400]);
  const by = interpolate(bProg, [0, 0.35, 1], [40, 120, 424]);

  // Red ball (初四 15:00): top (880, 40) -> root (880, 120) -> right branch (1280, 310) -> deep right leaf (1480, 632)
  const rProg = interpolate(frame, [90, 450], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const rx = interpolate(rProg, [0, 0.25, 0.6, 1], [880, 880, 1280, 1480]);
  const ry = interpolate(rProg, [0, 0.25, 0.6, 1], [40, 120, 310, 632]);

  return (
    <div style={{ flex: 1, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: "1px solid #334155", overflow: "hidden", position: "relative" }}>
      {/* Top 2 Concrete Case Badges */}
      <div style={{ position: "absolute", top: 20, left: 32, display: "flex", gap: 18 }}>
        <div style={{ padding: "10px 22px", borderRadius: 14, background: "rgba(59,130,246,0.2)", border: "2px solid #3B82F6", fontSize: 22, fontWeight: 900, color: "#93C5FD" }}>
          🔵 案例 A：週三 15:00（實際 24 分）
        </div>
        <div style={{ padding: "10px 22px", borderRadius: 14, background: "rgba(239,68,68,0.2)", border: "2px solid #EF4444", fontSize: 22, fontWeight: 900, color: "#FCA5A5" }}>
          🔴 案例 B：初四 15:00（實際 60 分）
        </div>
      </div>

      <svg viewBox="0 0 1760 680" style={{ width: "100%", height: "100%" }}>
        {/* Level 1 -> Level 2 paths */}
        <g opacity={lvl2}>
          <path d="M 880 175 C 880 235, 400 220, 400 278" fill="none" stroke="#3B82F6" strokeWidth={5} strokeDasharray="10 6" />
          <path d="M 880 175 C 880 235, 1280 220, 1280 278" fill="none" stroke="#EF4444" strokeWidth={5} strokeDasharray="10 6" />
          <rect x="490" y="200" width="160" height="36" rx="10" fill="#1E3A8A" />
          <text x="570" y="225" textAnchor="middle" fill="#93C5FD" fontSize="21" fontWeight="800">否（平日）</text>
          <rect x="1080" y="200" width="160" height="36" rx="10" fill="#7F1D1D" />
          <text x="1160" y="225" textAnchor="middle" fill="#FCA5A5" fontSize="21" fontWeight="800">是（連假）</text>
        </g>

        {/* Root Node */}
        <rect x="640" y="75" width="480" height="100" rx="20" fill="#1E293B" stroke="#60A5FA" strokeWidth={3.5} />
        <text x="880" y="120" textAnchor="middle" fill="#F8FAFC" fontSize="30" fontWeight="900">今天放假嗎？</text>
        <text x="880" y="156" textAnchor="middle" fill="#93C5FD" fontSize="21" fontWeight="700">is_day_off == 1 ?</text>

        {/* Left Leaf: Weekday (Pure -> STOP!) */}
        <g opacity={lvl2}>
          <rect x="170" y="278" width="460" height="145" rx="20" fill="#064E3B" stroke="#10B981" strokeWidth={3.5} />
          <text x="400" y="328" textAnchor="middle" fill="#6EE7B7" fontSize="28" fontWeight="900">平日葉節點 → 輸出 24 分</text>
          <text x="400" y="368" textAnchor="middle" fill="#A7F3D0" fontSize="22" fontWeight="700">✓ 誤差已夠小，直接停止切分</text>
          <text x="400" y="402" textAnchor="middle" fill="#CBD5E1" fontSize="19">（完全不碰連假欄位）</text>
        </g>

        {/* Right Node: Holiday (High Variance -> Leaf-wise DEEP SPLIT!) */}
        <g opacity={lvl2}>
          <rect x="1030" y="278" width="500" height="110" rx="20" fill="#450A0A" stroke="#F59E0B" strokeWidth={3.5} />
          <text x="1280" y="325" textAnchor="middle" fill="#FDE68A" fontSize="27" fontWeight="900">連假節點：誤差仍大！</text>
          <text x="1280" y="364" textAnchor="middle" fill="#FCA5A5" fontSize="22" fontWeight="700">Leaf-wise 只挑這裡繼續深切 ↓</text>
        </g>

        {/* Level 3: Sprouts ONLY on the Right (Leaf-wise!) */}
        <g opacity={leafWiseSprout} transform={`translate(0, ${interpolate(leafWiseSprout, [0, 1], [-24, 0])})`}>
          <path d="M 1220 388 C 1180 445, 1080 445, 1060 510" fill="none" stroke="#F59E0B" strokeWidth={5} />
          <path d="M 1340 388 C 1380 445, 1460 445, 1480 510" fill="none" stroke="#EF4444" strokeWidth={5} />
          <rect x="1145" y="425" width="270" height="38" rx="10" fill="#78350F" />
          <text x="1280" y="451" textAnchor="middle" fill="#FDE68A" fontSize="21" fontWeight="800">農曆初幾 / 剩餘天數？</text>

          <rect x="860" y="510" width="380" height="122" rx="20" fill="#1E293B" stroke="#F59E0B" strokeWidth={3} />
          <text x="1050" y="560" textAnchor="middle" fill="#FDE68A" fontSize="27" fontWeight="900">初六末日（剩 0 天）</text>
          <text x="1050" y="602" textAnchor="middle" fill="#F8FAFC" fontSize="26" fontWeight="800">輸出：26 分</text>

          <rect x="1285" y="510" width="405" height="122" rx="20" fill="#7F1D1D" stroke="#EF4444" strokeWidth={3.5} />
          <text x="1487" y="560" textAnchor="middle" fill="#FCA5A5" fontSize="27" fontWeight="900">初四收假（剩 2 天）</text>
          <text x="1487" y="602" textAnchor="middle" fill="#FFFFFF" fontSize="26" fontWeight="900">樹 1 初估：42 分</text>
        </g>

        {/* Animated Balls */}
        <g>
          <circle cx={bx} cy={by} r={24} fill="#3B82F6" opacity={0.32} />
          <circle cx={bx} cy={by} r={13} fill="#60A5FA" stroke="#FFFFFF" strokeWidth={2.5} />
          <circle cx={rx} cy={ry} r={24} fill="#EF4444" opacity={0.32} />
          <circle cx={rx} cy={ry} r={13} fill="#F87171" stroke="#FFFFFF" strokeWidth={2.5} />
        </g>
      </svg>
    </div>
  );
};

/* ==================== LGB SCENE 3: 700-Tree Small-Step Residual Relay + Overfitting ==================== */
export const LgbScene03Boosting: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const s1 = spring({ frame: Math.max(0, frame - 20), fps, config: { damping: 16 } });
  const s2 = spring({ frame: Math.max(0, frame - 240), fps, config: { damping: 16 } });
  const s3 = spring({ frame: Math.max(0, frame - 420), fps, config: { damping: 16 } });
  const ovS = spring({ frame: Math.max(0, frame - 540), fps, config: { damping: 15 } });

  const v1 = 42.0 * s1;
  const v2 = 13.0 * s2;
  const v3 = 4.2 * s3;
  const total = v1 + v2 + v3;
  const resid = Math.max(0, 60.0 - total);

  // Height scale: 60 min -> 390 px
  const sc = 390 / 60;
  const h1 = v1 * sc;
  const h2 = v2 * sc;
  const h3 = v3 * sc;
  const hRes = resid * sc;
  const yBase = 480;

  return (
    <div style={{ display: "flex", gap: 30, flex: 1 }}>
      {/* LEFT: Concrete Arithmetic Residual Stack for 實際 = 60 分 */}
      <div style={{ flex: 1.15, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: "1px solid #334155", padding: "22px 28px", display: "flex", flexDirection: "column" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontSize: 28, fontWeight: 900, color: "#93C5FD" }}>初四 15:00（實際 = 60 分）</span>
          <span style={{ padding: "6px 18px", borderRadius: 999, background: "rgba(245,158,11,0.2)", color: "#FDE68A", fontSize: 21, fontWeight: 800 }}>
            學習率 η = 0.03（小步微調）
          </span>
        </div>

        <svg viewBox="0 0 920 530" style={{ width: "100%", flex: 1 }}>
          {/* Target 60 min dashed line */}
          <line x1="60" y1={yBase - 60 * sc} x2="860" y2={yBase - 60 * sc} stroke="#F8FAFC" strokeWidth={3} strokeDasharray="10 6" />
          <text x="855" y={yBase - 60 * sc - 12} textAnchor="end" fill="#F8FAFC" fontSize="22" fontWeight="900">實際目標：60 分</text>

          {/* Column 1: Stacked Cumulative Prediction */}
          <rect x="130" y={yBase - h1} width="190" height={h1} rx="8" fill="#2563EB" />
          {h1 > 40 && <text x="225" y={yBase - h1 / 2 + 8} textAnchor="middle" fill="#FFFFFF" fontSize="24" fontWeight="900">樹 1：{v1.toFixed(0)}分</text>}

          {h2 > 2 && (
            <>
              <rect x="130" y={yBase - h1 - h2} width="190" height={h2} rx="6" fill="#10B981" />
              {h2 > 28 && <text x="225" y={yBase - h1 - h2 / 2 + 7} textAnchor="middle" fill="#070D1A" fontSize="21" fontWeight="900">+0.03×樹2~200</text>}
            </>
          )}
          {h3 > 2 && (
            <rect x="130" y={yBase - h1 - h2 - h3} width="190" height={h3} rx="4" fill="#38BDF8" />
          )}

          {/* Red Residual Bar sitting right on top of prediction up to 60 */}
          {hRes > 3 && (
            <>
              <rect x="130" y={yBase - 60 * sc} width="190" height={hRes} rx="6" fill="rgba(239,68,68,0.28)" stroke="#EF4444" strokeWidth={3.5} strokeDasharray="8 5" />
              <text x="340" y={Math.max(yBase - 60 * sc + hRes / 2 + 8, yBase - 60 * sc + 28)} fill="#FCA5A5" fontSize="26" fontWeight="900">
                ← 殘差 +{resid.toFixed(1)} 分
              </text>
            </>
          )}

          {/* Big Live Sum Display on right of SVG */}
          <rect x="545" y="150" width="320" height="230" rx="20" fill="#0B1220" stroke="#3B82F6" strokeWidth={3} />
          <text x="705" y="205" textAnchor="middle" fill="#94A3B8" fontSize="23" fontWeight="700">累計疊加預測</text>
          <text x="705" y="295" textAnchor="middle" fill="#60A5FA" fontSize="72" fontWeight="900">{total.toFixed(1)}分</text>
          <text x="705" y="348" textAnchor="middle" fill={resid < 2 ? "#34D399" : "#FCA5A5"} fontSize="23" fontWeight="800">
            {resid < 2 ? "✓ 誤差收斂至 0.8 分" : `尚差 ${resid.toFixed(1)} 分待補`}
          </text>

          {/* Bottom formula */}
          <text x="460" y="518" textAnchor="middle" fill="#CBD5E1" fontSize="22" fontWeight="800">
            預測 ＝ 樹1 ＋ 0.03×樹2 ＋ 0.03×樹3 ＋ … ＋ 0.03×樹700
          </text>
        </svg>
      </div>

      {/* RIGHT: Overfitting (255 leaves) vs Regularized (31 leaves + L1) */}
      <div style={{ flex: 0.85, display: "flex", flexDirection: "column", gap: 22, opacity: ovS, transform: `translateX(${interpolate(ovS, [0, 1], [30, 0])}px)` }}>
        {/* Overfit box */}
        <div style={{ flex: 1, background: "rgba(15,23,42,0.92)", borderRadius: 22, border: "2px solid rgba(239,68,68,0.5)", padding: "18px 24px", display: "flex", flexDirection: "column" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 24, fontWeight: 900, color: "#FCA5A5" }}>✕ 255 葉（過擬合）</span>
            <span style={{ fontSize: 19, color: "#FCA5A5", fontWeight: 700 }}>硬背單日車禍雜訊</span>
          </div>
          <svg viewBox="0 0 640 210" style={{ width: "100%", flex: 1 }}>
            {/* True smooth white curve */}
            <path d="M 30 165 Q 190 155, 320 95 T 610 165" fill="none" stroke="#64748B" strokeWidth={3} strokeDasharray="6 6" />
            {/* Freak accident outlier */}
            <circle cx="430" cy="28" r="10" fill="#F59E0B" />
            <text x="448" y="34" fill="#FDE68A" fontSize="18" fontWeight="800">突發車禍</text>
            {/* Jagged red overfitting line */}
            <path d="M 30 175 L 95 148 L 155 170 L 220 120 L 280 105 L 325 82 L 380 135 L 430 28 L 475 148 L 540 125 L 610 172" fill="none" stroke="#EF4444" strokeWidth={4.5} strokeLinejoin="round" />
          </svg>
        </div>

        {/* Regularized box */}
        <div style={{ flex: 1, background: "rgba(15,23,42,0.92)", borderRadius: 22, border: "2px solid rgba(16,185,129,0.65)", padding: "18px 24px", display: "flex", flexDirection: "column" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 24, fontWeight: 900, color: "#6EE7B7" }}>✓ 31 葉 ＋ L1 損失（本專案）</span>
            <span style={{ fontSize: 19, color: "#6EE7B7", fontWeight: 700 }}>抗極端值・泛化最準</span>
          </div>
          <svg viewBox="0 0 640 210" style={{ width: "100%", flex: 1 }}>
            <path d="M 30 165 Q 190 155, 320 95 T 610 165" fill="none" stroke="#F8FAFC" strokeWidth={3} strokeDasharray="6 6" />
            <circle cx="430" cy="28" r="9" fill="#F59E0B" opacity={0.45} />
            <text x="448" y="34" fill="#94A3B8" fontSize="18" fontWeight="700">自動忽略極端值</text>
            <path d="M 30 166 Q 190 154, 320 97 T 610 166" fill="none" stroke="#3B82F6" strokeWidth={5.5} />
          </svg>
        </div>
      </div>
    </div>
  );
};

const LGB_COMPONENTS = [LgbScene01SplitGain, LgbScene02LeafWise, LgbScene03Boosting];

export const LgbDeepDiveVideo: React.FC = () => {
  return (
    <TransitionSeries>
      {LGB_SCENES.map((sc, idx) => {
        const Comp = LGB_COMPONENTS[idx];
        return (
          <React.Fragment key={sc.id}>
            <TransitionSeries.Sequence durationInFrames={sc.durationInFrames}>
              <Audio src={staticFile(sc.audio)} />
              <SceneShell
                badge={sc.badge}
                title={sc.title}
                subtitle=""
                cues={sc.cues}
                sceneIndex={idx}
                totalScenes={LGB_SCENES.length}
              >
                <Comp />
              </SceneShell>
            </TransitionSeries.Sequence>
            {idx < LGB_SCENES.length - 1 && (
              <TransitionSeries.Transition
                presentation={fade()}
                timing={linearTiming({ durationInFrames: LGB_TRANSITION })}
              />
            )}
          </React.Fragment>
        );
      })}
    </TransitionSeries>
  );
};
