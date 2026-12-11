import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { FEATURE_GROUPS } from "../data/projectData";

/* ==================== SCENE 1: Glowing 3-Freeway Gantry Flow ==================== */
export const Scene01Overview: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const roads = [
    { name: "國道 1 號", km: "375 km", y: 150, color: "#3B82F6", gates: 9, speed: 6.2 },
    { name: "國道 3 號", km: "427 km", y: 315, color: "#10B981", gates: 10, speed: 5.4 },
    { name: "國道 5 號", km: "31 km", y: 480, color: "#F59E0B", gates: 4, speed: 7.4 },
  ];

  const kpiS = spring({ frame: Math.max(0, frame - 30), fps, config: { damping: 14 } });
  const tlProg = interpolate(frame, [90, 260], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 22 }}>
      {/* Animated Highway & eTag Gantry Map */}
      <div style={{ flex: 1.25, background: "rgba(15,23,42,0.85)", borderRadius: 24, border: "1px solid #1E293B", position: "relative", overflow: "hidden" }}>
        <svg viewBox="0 0 1790 610" style={{ width: "100%", height: "100%" }}>
          {roads.map((r, ri) => {
            const roadS = spring({ frame: Math.max(0, frame - ri * 14), fps, config: { damping: 16 } });
            const xStart = 280;
            const xEnd = 1660;
            const span = xEnd - xStart;
            return (
              <g key={r.name} opacity={roadS}>
                {/* Label badge */}
                <rect x="44" y={r.y - 36} width="196" height="72" rx="16" fill="#0F172A" stroke={r.color} strokeWidth={2.5} />
                <text x="142" y={r.y - 4} textAnchor="middle" fill="#F8FAFC" fontSize="27" fontWeight="800">{r.name}</text>
                <text x="142" y={r.y + 24} textAnchor="middle" fill={r.color} fontSize="19" fontWeight="700">{r.km}</text>

                {/* Highway asphalt track */}
                <line x1={xStart} y1={r.y} x2={xStart + span * roadS} y2={r.y} stroke="#1E293B" strokeWidth={28} strokeLinecap="round" />
                <line x1={xStart} y1={r.y} x2={xStart + span * roadS} y2={r.y} stroke={r.color} strokeWidth={4} strokeOpacity={0.5} strokeDasharray="18 14" />

                {/* eTag Gantry Gates */}
                {Array.from({ length: r.gates }).map((_, gi) => {
                  const gx = xStart + ((gi + 0.5) / r.gates) * span;
                  // Pulse when a car passes near gx
                  const car1 = xStart + ((frame * r.speed + ri * 240) % span);
                  const car2 = xStart + ((frame * r.speed + ri * 240 + span * 0.5) % span);
                  const near = Math.abs(car1 - gx) < 28 || Math.abs(car2 - gx) < 28;
                  return (
                    <g key={gi}>
                      <line x1={gx} y1={r.y - 34} x2={gx} y2={r.y + 34} stroke={near ? "#FFFFFF" : r.color} strokeWidth={near ? 5 : 2.5} strokeOpacity={near ? 1 : 0.6} />
                      <circle cx={gx} cy={r.y - 38} r={near ? 9 : 5} fill={near ? "#FFFFFF" : r.color} />
                      {near && (
                        <g>
                          <rect x={gx - 28} y={r.y - 78} width="56" height="28" rx="7" fill={r.color} />
                          <text x={gx} y={r.y - 59} textAnchor="middle" fill="#070D1A" fontSize="15" fontWeight="900">15m</text>
                        </g>
                      )}
                    </g>
                  );
                })}

                {/* Moving Light-Dot Cars */}
                {[0, 0.33, 0.66].map((offset, ci) => {
                  const cx = xStart + ((frame * r.speed + ri * 240 + span * offset) % span);
                  return (
                    <g key={ci}>
                      <circle cx={cx} cy={r.y} r={18} fill={r.color} opacity={0.28} />
                      <circle cx={cx} cy={r.y} r={8} fill="#FFFFFF" />
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Bottom Visual Timeline + 3 Big Numbers */}
      <div style={{ display: "flex", gap: 24, alignItems: "center", opacity: kpiS, transform: `translateY(${interpolate(kpiS, [0, 1], [24, 0])}px)` }}>
        <div style={{ flex: 1.5, background: "rgba(15,23,42,0.9)", borderRadius: 20, border: "1px solid #334155", padding: "22px 32px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 23, fontWeight: 800, marginBottom: 12 }}>
            <span style={{ color: "#60A5FA" }}>2021 – 2025 訓練（5 年）</span>
            <span style={{ color: "#34D399" }}>2026 未見測試</span>
          </div>
          <div style={{ height: 22, background: "#1E293B", borderRadius: 11, overflow: "hidden", display: "flex" }}>
            <div style={{ width: `${78 * tlProg}%`, background: "linear-gradient(90deg,#2563EB,#3B82F6)", height: "100%" }} />
            <div style={{ width: `${22 * tlProg}%`, background: "linear-gradient(90deg,#059669,#34D399)", height: "100%" }} />
          </div>
        </div>
        {[
          { val: "314", lbl: "門架", col: "#3B82F6" },
          { val: "17 欄", lbl: "純原因", col: "#F59E0B" },
          { val: "6.42 分", lbl: "2026 MAE", col: "#10B981" },
        ].map((k) => (
          <div key={k.lbl} style={{ width: 210, background: "rgba(15,23,42,0.9)", borderRadius: 20, border: `2px solid ${k.col}`, padding: "16px 20px", textAlign: "center" }}>
            <div style={{ fontSize: 42, fontWeight: 900, color: k.col }}>{k.val}</div>
            <div style={{ fontSize: 21, color: "#94A3B8", fontWeight: 700, marginTop: 2 }}>{k.lbl}</div>
          </div>
        ))}
      </div>
    </div>
  );
};

/* ==================== SCENE 2: Coarse Buckets vs Continuous Speedometer ==================== */
export const Scene02SingleTask: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const leftS = spring({ frame: Math.max(0, frame - 10), fps, config: { damping: 16 } });
  const rightS = spring({ frame: Math.max(0, frame - 85), fps, config: { damping: 14 } });

  // Animated continuous speed oscillating smoothly between 92 km/h (green) -> 32 km/h (red)
  const wave = (Math.sin(frame * 0.045) + 1) / 2; // 0..1
  const liveSpeed = Math.round(32 + wave * 62); // 32..94 km/h
  const liveMin = (60 / liveSpeed * 10).toFixed(1); // for 10 km
  const lightIdx = liveSpeed >= 80 ? 0 : liveSpeed >= 60 ? 1 : liveSpeed >= 40 ? 2 : 3;
  const lightCols = ["#22C55E", "#EAB308", "#F97316", "#EF4444"];

  // Contradiction shake on left
  const shake = frame > 70 && frame < 130 ? Math.sin(frame * 1.4) * 6 : 0;

  return (
    <div style={{ display: "flex", gap: 36, flex: 1 }}>
      {/* LEFT: 4 Coarse Buckets (Old) */}
      <div style={{ flex: 1, background: "rgba(15,23,42,0.88)", borderRadius: 24, border: "2px solid rgba(239,68,68,0.45)", padding: 32, display: "flex", flexDirection: "column", justifyContent: "space-between", opacity: leftS, transform: `translateX(${shake}px)` }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontSize: 32, fontWeight: 900, color: "#FCA5A5" }}>✕ 舊做法：4 級粗分類</span>
          <span style={{ padding: "6px 16px", borderRadius: 999, background: "rgba(239,68,68,0.2)", color: "#FCA5A5", fontSize: 20, fontWeight: 800 }}>細節流失・易矛盾</span>
        </div>

        {/* 4 Buckets SVG */}
        <svg viewBox="0 0 760 410" style={{ width: "100%", height: 410 }}>
          {[
            { x: 40, col: "#22C55E", lbl: "順暢 ≥80" },
            { x: 215, col: "#EAB308", lbl: "輕度 60–79" },
            { x: 390, col: "#F97316", lbl: "中度 40–59" },
            { x: 565, col: "#EF4444", lbl: "嚴重 <40" },
          ].map((b, i) => (
            <g key={b.lbl}>
              <rect x={b.x} y={145} width={150} height={190} rx={18} fill={`${b.col}22`} stroke={b.col} strokeWidth={3.5} />
              <text x={b.x + 75} y={372} textAnchor="middle" fill="#CBD5E1" fontSize="22" fontWeight="700">{b.lbl}</text>
              {i === 1 && (
                <>
                  {/* Two very different speeds crushed into the same Yellow bucket */}
                  <circle cx={b.x + 48} cy={225} r={28} fill="#EAB308" />
                  <text x={b.x + 48} y={233} textAnchor="middle" fill="#070D1A" fontSize="20" fontWeight="900">79</text>
                  <circle cx={b.x + 106} cy={285} r={28} fill="#EAB308" />
                  <text x={b.x + 106} y={293} textAnchor="middle" fill="#070D1A" fontSize="20" fontWeight="900">61</text>
                  <text x={b.x + 75} y={118} textAnchor="middle" fill="#FDE047" fontSize="22" fontWeight="800">硬塞同桶！</text>
                </>
              )}
            </g>
          ))}
        </svg>

        {/* Contradiction badge */}
        <div style={{ display: "flex", justifyContent: "space-around", alignItems: "center", background: "rgba(239,68,68,0.14)", borderRadius: 16, padding: "18px 24px", border: "1px solid #EF4444" }}>
          <span style={{ fontSize: 26, fontWeight: 800, color: "#93C5FD" }}>時間模型：順暢 22 分</span>
          <span style={{ fontSize: 34, fontWeight: 900, color: "#EF4444" }}>⚡ 矛盾</span>
          <span style={{ fontSize: 26, fontWeight: 800, color: "#FCA5A5" }}>分類模型：🔴 嚴重</span>
        </div>
      </div>

      {/* RIGHT: Single Continuous Time -> Speed -> Light */}
      <div style={{ flex: 1.08, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: "2px solid rgba(16,185,129,0.6)", padding: 32, display: "flex", flexDirection: "column", justifyContent: "space-between", opacity: rightS, transform: `scale(${interpolate(rightS, [0, 1], [0.94, 1])})` }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontSize: 32, fontWeight: 900, color: "#6EE7B7" }}>✓ 最終設計：單一連續時間</span>
          <span style={{ padding: "6px 16px", borderRadius: 999, background: "rgba(16,185,129,0.2)", color: "#6EE7B7", fontSize: 20, fontWeight: 800 }}>100% 邏輯一致</span>
        </div>

        {/* Live Animated Dial + Traffic Light */}
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-around", flex: 1 }}>
          {/* Continuous Time Pill */}
          <div style={{ textAlign: "center", background: "#172554", border: "3px solid #3B82F6", borderRadius: 22, padding: "30px 36px", minWidth: 210 }}>
            <div style={{ fontSize: 22, color: "#93C5FD", fontWeight: 700 }}>預測旅行時間</div>
            <div style={{ fontSize: 64, fontWeight: 900, color: "#FFFFFF", fontVariantNumeric: "tabular-nums", marginTop: 8 }}>{liveMin}</div>
            <div style={{ fontSize: 24, color: "#93C5FD", fontWeight: 700 }}>分鐘（10 km）</div>
          </div>

          <div style={{ fontSize: 42, color: "#64748B", fontWeight: 900 }}>→</div>

          {/* Live Speedometer SVG */}
          <svg viewBox="0 0 260 220" style={{ width: 260, height: 220 }}>
            <path d="M 30 170 A 100 100 0 0 1 230 170" fill="none" stroke="#1E293B" strokeWidth={22} strokeLinecap="round" />
            <path d="M 30 170 A 100 100 0 0 1 230 170" fill="none" stroke={lightCols[lightIdx]} strokeWidth={22} strokeLinecap="round" strokeDasharray={`${(liveSpeed / 100) * 314} 314`} />
            <text x="130" y="145" textAnchor="middle" fill="#FFFFFF" fontSize="52" fontWeight="900">{liveSpeed}</text>
            <text x="130" y="182" textAnchor="middle" fill="#94A3B8" fontSize="22" fontWeight="700">km / h</text>
          </svg>

          <div style={{ fontSize: 42, color: "#64748B", fontWeight: 900 }}>→</div>

          {/* Synchronized Traffic Light */}
          <div style={{ background: "#0B1220", border: "3px solid #334155", borderRadius: 26, padding: "18px 22px", display: "flex", flexDirection: "column", gap: 14 }}>
            {lightCols.map((c, idx) => (
              <div
                key={c}
                style={{
                  width: 48,
                  height: 48,
                  borderRadius: "50%",
                  background: c,
                  opacity: idx === lightIdx ? 1 : 0.16,
                  boxShadow: idx === lightIdx ? `0 0 28px ${c}` : "none",
                }}
              />
            ))}
          </div>
        </div>

        <div style={{ textAlign: "center", fontSize: 26, fontWeight: 800, color: "#6EE7B7", background: "rgba(16,185,129,0.12)", borderRadius: 14, padding: "14px 20px" }}>
          車速 = 路段距離 ÷ 預測時間 → 自動換燈號
        </div>
      </div>
    </div>
  );
};

/* ==================== SCENE 3: Animated Ruler Normalization & 30d Window ==================== */
export const Scene03LogRatio: React.FC = () => {
  const frame = useCurrentFrame();

  // Morph 0 -> 1 aligns 1 km & 15 km bars to identical 2.0x scale
  const norm = interpolate(frame, [95, 195], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const eased = norm * norm * (3 - 2 * norm);
  const wShort = interpolate(eased, [0, 1], [10, 76]);
  const wLong = interpolate(eased, [0, 1], [94, 76]);

  // Sliding 30-day window flattening the 2024 -> 2026 drift
  const winProg = interpolate(frame, [260, 420], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const winX = interpolate(winProg, [0, 1], [180, 1380]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 26, flex: 1 }}>
      {/* TOP: Length Scale Morph */}
      <div style={{ flex: 1.05, background: "rgba(15,23,42,0.9)", borderRadius: 24, border: "1px solid #334155", padding: "26px 40px", display: "flex", flexDirection: "column", justifyContent: "space-around" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontSize: 30, fontWeight: 900, color: "#93C5FD" }}>1. 兩條路段同樣塞 2 倍 → 除以凌晨時間對齊同一把尺</span>
          <span style={{ padding: "8px 20px", borderRadius: 999, background: eased > 0.5 ? "#065F46" : "#1E293B", color: eased > 0.5 ? "#6EE7B7" : "#94A3B8", fontSize: 22, fontWeight: 800 }}>
            {eased > 0.5 ? "對齊完成：2.0× (log = 0.69)" : "原始分鐘數（尺度差 15 倍）"}
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
          {/* 1 km lane */}
          <div style={{ display: "flex", alignItems: "center", gap: 24 }}>
            <div style={{ width: 220, fontSize: 25, fontWeight: 800, color: "#60A5FA" }}>1 km 短門架</div>
            <div style={{ flex: 1, height: 42, background: "#1E293B", borderRadius: 12, overflow: "hidden", position: "relative" }}>
              <div style={{ width: `${wShort}%`, height: "100%", background: "linear-gradient(90deg,#2563EB,#60A5FA)", borderRadius: 12 }} />
            </div>
            <div style={{ width: 170, fontSize: 26, fontWeight: 900, color: "#60A5FA", textAlign: "right" }}>
              {eased > 0.5 ? "2.0×" : "1.2 分"}
            </div>
          </div>

          {/* 15 km lane */}
          <div style={{ display: "flex", alignItems: "center", gap: 24 }}>
            <div style={{ width: 220, fontSize: 25, fontWeight: 800, color: "#34D399" }}>15 km 長門架</div>
            <div style={{ flex: 1, height: 42, background: "#1E293B", borderRadius: 12, overflow: "hidden", position: "relative" }}>
              <div style={{ width: `${wLong}%`, height: "100%", background: "linear-gradient(90deg,#059669,#34D399)", borderRadius: 12 }} />
            </div>
            <div style={{ width: 170, fontSize: 26, fontWeight: 900, color: "#34D399", textAlign: "right" }}>
              {eased > 0.5 ? "2.0×" : "18.0 分"}
            </div>
          </div>
        </div>
      </div>

      {/* BOTTOM: Sliding 30-Day Window Fixing Cross-Year Drift */}
      <div style={{ flex: 0.95, background: "rgba(15,23,42,0.9)", borderRadius: 24, border: "1px solid #334155", padding: "22px 40px", display: "flex", flexDirection: "column" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
          <span style={{ fontSize: 30, fontWeight: 900, color: "#FBBF24" }}>2. 近 30 日凌晨滑動視窗 → 自動修正跨年漂移（-2.4%）</span>
          <span style={{ fontSize: 24, fontWeight: 800, color: "#34D399" }}>314 路段車速誤差：4.24 → 3.58 km/h</span>
        </div>
        <svg viewBox="0 0 1700 220" style={{ width: "100%", flex: 1 }}>
          {/* Drifting raw baseline 2024 -> 2026 */}
          <line x1="120" y1="68" x2="1580" y2="148" stroke="#F59E0B" strokeWidth={5} strokeDasharray="10 8" />
          <text x="120" y="48" fill="#FBBF24" fontSize="22" fontWeight="800">2024 凌晨 (246.5 分)</text>
          <text x="1580" y="182" textAnchor="end" fill="#FBBF24" fontSize="22" fontWeight="800">2026 凌晨 (241.1 分，快 2.4%)</text>

          {/* Corrected flat horizontal line behind sliding window */}
          <line x1="120" y1="108" x2={winX + 120} y2="108" stroke="#10B981" strokeWidth={6} />
          <text x="120" y="142" fill="#34D399" fontSize="22" fontWeight="800">校正後基準：恆定 1.0×</text>

          {/* Sliding 30-day window box */}
          <rect x={winX} y="30" width="170" height="150" rx="16" fill="rgba(16,185,129,0.18)" stroke="#10B981" strokeWidth={3.5} />
          <text x={winX + 85} y="112" textAnchor="middle" fill="#6EE7B7" fontSize="23" fontWeight="900">近 30 日</text>
          <text x={winX + 85} y="140" textAnchor="middle" fill="#A7F3D0" fontSize="18" fontWeight="700">02:00–05:00</text>
        </svg>
      </div>
    </div>
  );
};

/* ==================== SCENE 4: Eject Gray History Block -> Reveal 4 Pure Causes ==================== */
export const Scene04Weights: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Phase 1 (0..100): Gray history block dominates 78.9%
  // Phase 2 (100..170): Gray block slides up & fades out!
  const eject = interpolate(frame, [100, 165], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const reveal = spring({ frame: Math.max(0, frame - 150), fps, config: { damping: 14, stiffness: 95 } });
  const maeVal = interpolate(reveal, [0, 1], [7.29, 6.42]);

  const colors: Record<string, string> = {
    "當日時段（幾點幾分）": "#3B82F6",
    "星期與季節日曆": "#F59E0B",
    "放假預期心理": "#10B981",
    "連假結構與農曆日序": "#A855F7",
  };

  return (
    <div style={{ display: "flex", gap: 36, flex: 1 }}>
      {/* Left: Animated Weight Transformation */}
      <div style={{ flex: 1.4, background: "rgba(15,23,42,0.9)", borderRadius: 24, border: "1px solid #334155", padding: "30px 40px", display: "flex", flexDirection: "column", justifyContent: "space-around", overflow: "hidden" }}>
        {/* Ejecting Gray History Bar */}
        <div
          style={{
            opacity: 1 - eject,
            transform: `translateX(${eject * 460}px) scale(${1 - eject * 0.2})`,
            height: `${(1 - eject) * 92}px`,
            overflow: "hidden",
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 26, fontWeight: 800, color: "#94A3B8", marginBottom: 8 }}>
            <span>✕ 歷史同期平均表（過去的結果）</span>
            <span>78.9%</span>
          </div>
          <div style={{ height: 40, background: "#1E293B", borderRadius: 12, overflow: "hidden" }}>
            <div style={{ width: "78.9%", height: "100%", background: "#64748B", borderRadius: 12 }} />
          </div>
        </div>

        {/* 4 Pure Cause Bars springing open */}
        {FEATURE_GROUPS.map((g, idx) => {
          const oldShare = [9.8, 5.4, 1.9, 4.0][idx];
          const curPct = interpolate(reveal, [0, 1], [oldShare, g.gain_pct]);
          const col = colors[g.name] || "#3B82F6";
          return (
            <div key={g.name}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 29, fontWeight: 800, marginBottom: 10 }}>
                <span style={{ color: "#F8FAFC" }}>{g.name}</span>
                <span style={{ color: col, fontSize: 34, fontWeight: 900, fontVariantNumeric: "tabular-nums" }}>
                  {curPct.toFixed(1)}%
                </span>
              </div>
              <div style={{ height: 42, background: "#1E293B", borderRadius: 12, overflow: "hidden" }}>
                <div style={{ width: `${(curPct / 76) * 100}%`, height: "100%", background: col, borderRadius: 12 }} />
              </div>
            </div>
          );
        })}
      </div>

      {/* Right: Live Accuracy Dial dropping 7.29 -> 6.42 */}
      <div style={{ flex: 0.65, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: `2px solid ${reveal > 0.5 ? "#10B981" : "#64748B"}`, padding: 36, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "space-around" }}>
        <div style={{ fontSize: 28, fontWeight: 800, color: "#94A3B8" }}>2026 全線平均誤差</div>
        <div style={{ textAlign: "center" }}>
          <div style={{ fontSize: 96, fontWeight: 900, color: reveal > 0.5 ? "#34D399" : "#94A3B8", fontVariantNumeric: "tabular-nums", lineHeight: 1 }}>
            {maeVal.toFixed(2)}
          </div>
          <div style={{ fontSize: 34, fontWeight: 800, color: "#CBD5E1", marginTop: 10 }}>分鐘</div>
        </div>
        <div style={{ padding: "14px 26px", borderRadius: 14, background: reveal > 0.5 ? "rgba(16,185,129,0.2)" : "rgba(100,116,139,0.2)", color: reveal > 0.5 ? "#6EE7B7" : "#CBD5E1", fontSize: 25, fontWeight: 900 }}>
          {reveal > 0.5 ? "↓ 誤差反降 0.87 分！" : "含歷史平均表"}
        </div>
      </div>
    </div>
  );
};
