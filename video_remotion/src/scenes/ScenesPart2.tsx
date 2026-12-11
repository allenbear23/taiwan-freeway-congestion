import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { CNY_SERIES, LOCAL_TRIPS } from "../data/projectData";

/* ==================== SCENE 5: Decision Tree Split + Gradient Boosting Residual Relay ==================== */
export const Scene05Tree: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Left: flowing dots (blue weekday vs red holiday)
  const cyc = (frame % 120) / 120;
  const bx = cyc < 0.5 ? interpolate(cyc, [0, 0.5], [390, 185]) : 185;
  const by = cyc < 0.5 ? interpolate(cyc, [0, 0.5], [120, 320]) : interpolate(cyc, [0.5, 1], [320, 520]);
  const rx = cyc < 0.5 ? interpolate(cyc, [0, 0.5], [390, 595]) : 595;
  const ry = cyc < 0.5 ? interpolate(cyc, [0, 0.5], [120, 320]) : interpolate(cyc, [0.5, 1], [320, 520]);

  // Right: Boosting 3-step residual relay
  const t1 = spring({ frame: Math.max(0, frame - 90), fps, config: { damping: 16 } });
  const t2 = spring({ frame: Math.max(0, frame - 200), fps, config: { damping: 16 } });
  const t3 = spring({ frame: Math.max(0, frame - 310), fps, config: { damping: 16 } });

  // Stylized true curve points (x: 70..760, y: 120..460)
  const xs = [70, 160, 250, 340, 430, 520, 610, 700, 770];
  const yTrue = [420, 405, 320, 175, 145, 225, 340, 400, 425];
  const yStep1 = [380, 380, 300, 240, 240, 240, 340, 380, 380];
  const yStep2 = [410, 400, 315, 195, 170, 230, 340, 395, 415];
  const yStep3 = [419, 406, 321, 178, 149, 226, 341, 401, 423];

  const curY = xs.map((_, i) => {
    const a = interpolate(t1, [0, 1], [440, yStep1[i]]);
    const b = interpolate(t2, [0, 1], [a, yStep2[i]]);
    return interpolate(t3, [0, 1], [b, yStep3[i]]);
  });

  const toPath = (ys: number[]) =>
    xs.map((x, i) => `${i === 0 ? "M" : "L"} ${x} ${ys[i].toFixed(1)}`).join(" ");

  const activeStage = t3 > 0.5 ? "第 3 棵樹：精準貼合 ✓" : t2 > 0.5 ? "第 2 棵樹：修補紅色殘差" : "第 1 棵樹：畫出粗略輪廓";

  return (
    <div style={{ display: "flex", gap: 30, flex: 1 }}>
      {/* LEFT: Conditional Branching */}
      <div style={{ flex: 0.92, background: "rgba(15,23,42,0.9)", borderRadius: 24, border: "1px solid #334155", padding: "22px 24px", display: "flex", flexDirection: "column" }}>
        <div style={{ fontSize: 28, fontWeight: 900, color: "#93C5FD", textAlign: "center", marginBottom: 6 }}>條件分流（互不干擾）</div>
        <svg viewBox="0 0 780 600" style={{ width: "100%", flex: 1 }}>
          <path d="M 390 130 C 390 210, 185 190, 185 270" fill="none" stroke="#3B82F6" strokeWidth={5} strokeDasharray="10 6" />
          <path d="M 390 130 C 390 210, 595 190, 595 270" fill="none" stroke="#EF4444" strokeWidth={5} strokeDasharray="10 6" />
          <line x1="185" y1="365" x2="185" y2="475" stroke="#3B82F6" strokeWidth={5} />
          <line x1="595" y1="365" x2="595" y2="475" stroke="#EF4444" strokeWidth={5} />

          <rect x="200" y="36" width="380" height="94" rx="18" fill="#1E293B" stroke="#60A5FA" strokeWidth={3} />
          <text x="390" y="92" textAnchor="middle" fill="#F8FAFC" fontSize="29" fontWeight="900">今天放假嗎？</text>

          <rect x="45" y="270" width="280" height="95" rx="18" fill="#172554" stroke="#3B82F6" strokeWidth={3} />
          <text x="185" y="326" textAnchor="middle" fill="#93C5FD" fontSize="28" fontWeight="900">否：平日分支</text>

          <rect x="455" y="270" width="280" height="95" rx="18" fill="#450A0A" stroke="#EF4444" strokeWidth={3} />
          <text x="595" y="326" textAnchor="middle" fill="#FCA5A5" fontSize="28" fontWeight="900">是：連假 2.5×</text>

          <rect x="45" y="475" width="280" height="90" rx="18" fill="#0F172A" stroke="#3B82F6" strokeWidth={3} />
          <text x="185" y="528" textAnchor="middle" fill="#60A5FA" fontSize="25" fontWeight="800">不碰連假欄位</text>

          <rect x="455" y="475" width="280" height="90" rx="18" fill="#0F172A" stroke="#EF4444" strokeWidth={3} />
          <text x="595" y="528" textAnchor="middle" fill="#FCA5A5" fontSize="25" fontWeight="800">看剩餘天數/初幾</text>

          <circle cx={bx} cy={by} r={22} fill="#3B82F6" opacity={0.3} />
          <circle cx={bx} cy={by} r={12} fill="#60A5FA" />
          <circle cx={rx} cy={ry} r={22} fill="#EF4444" opacity={0.3} />
          <circle cx={rx} cy={ry} r={12} fill="#F87171" />
        </svg>
      </div>

      {/* RIGHT: Gradient Boosting Residual Relay */}
      <div style={{ flex: 1.08, background: "rgba(15,23,42,0.9)", borderRadius: 24, border: "1px solid #334155", padding: "22px 28px", display: "flex", flexDirection: "column" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
          <span style={{ fontSize: 28, fontWeight: 900, color: "#6EE7B7" }}>Boosting 殘差接力</span>
          <span style={{ padding: "6px 18px", borderRadius: 999, background: "rgba(16,185,129,0.2)", color: "#6EE7B7", fontSize: 21, fontWeight: 800 }}>
            {activeStage}
          </span>
        </div>
        <svg viewBox="0 0 840 560" style={{ width: "100%", flex: 1 }}>
          {/* Grid */}
          {[160, 260, 360, 460].map((gy) => (
            <line key={gy} x1="50" y1={gy} x2="800" y2={gy} stroke="#1E293B" strokeWidth={2} strokeDasharray="6 6" />
          ))}
          {/* Red residual vertical error bars */}
          {xs.map((x, i) => (
            <line
              key={x}
              x1={x}
              y1={yTrue[i]}
              x2={x}
              y2={curY[i]}
              stroke="#EF4444"
              strokeWidth={6}
              strokeOpacity={0.75}
              strokeLinecap="round"
            />
          ))}
          {/* True White Curve */}
          <path d={toPath(yTrue)} fill="none" stroke="#F8FAFC" strokeWidth={5} strokeLinejoin="round" />
          {/* Boosting Combined Blue Curve */}
          <path d={toPath(curY)} fill="none" stroke="#3B82F6" strokeWidth={6} strokeLinejoin="round" />

          {/* Legend */}
          <text x="70" y="62" fill="#F8FAFC" fontSize="22" fontWeight="800">━ 實際塞車曲線</text>
          <text x="310" y="62" fill="#60A5FA" fontSize="22" fontWeight="800">━ 疊加預測</text>
          <text x="510" y="62" fill="#F87171" fontSize="22" fontWeight="800">┃ 剩餘誤差（殘差）</text>

          {/* 3 Tree Pills at bottom */}
          {[
            { x: 130, lbl: "樹 1", on: t1 > 0.2 },
            { x: 370, lbl: "＋ 樹 2", on: t2 > 0.2 },
            { x: 610, lbl: "＋ 樹 3", on: t3 > 0.2 },
          ].map((tp) => (
            <g key={tp.lbl} opacity={tp.on ? 1 : 0.25}>
              <rect x={tp.x - 70} y="492" width="140" height="48" rx="14" fill="#064E3B" stroke="#10B981" strokeWidth={2.5} />
              <text x={tp.x} y="524" textAnchor="middle" fill="#6EE7B7" fontSize="24" fontWeight="900">{tp.lbl}</text>
            </g>
          ))}
        </svg>
      </div>
    </div>
  );
};

/* ==================== SCENE 6: Real Animated 2026 CNY SVG Chart ==================== */
export const Scene06CNYChart: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const W = 1720;
  const H = 620;
  const padL = 86;
  const padR = 36;
  const padT = 36;
  const padB = 64;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const n = CNY_SERIES.length;
  const yMin = 18;
  const yMax = 86;

  const sx = (i: number) => padL + (i / (n - 1)) * plotW;
  const sy = (v: number) => padT + plotH - ((Math.min(Math.max(v, yMin), yMax) - yMin) / (yMax - yMin)) * plotH;

  const actualProg = interpolate(frame, [8, 120], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const p50Prog = interpolate(frame, [95, 200], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const bandProg = interpolate(frame, [190, 290], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const h1Prog = interpolate(frame, [310, 420], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const badgeS = spring({ frame: Math.max(0, frame - 210), fps, config: { damping: 14 } });

  const makePath = (key: "y" | "p50" | "h1", prog: number) => {
    const count = Math.max(2, Math.floor(prog * n));
    return CNY_SERIES.slice(0, count)
      .map((pt, idx) => `${idx === 0 ? "M" : "L"} ${sx(idx).toFixed(1)} ${sy(pt[key]).toFixed(1)}`)
      .join(" ");
  };

  const bandCount = Math.max(2, Math.floor(bandProg * n));
  const upperPts = CNY_SERIES.slice(0, bandCount).map((pt, i) => `${sx(i).toFixed(1)},${sy(pt.p90).toFixed(1)}`);
  const lowerPts = CNY_SERIES.slice(0, bandCount).reverse().map((pt, revI) => {
    const i = bandCount - 1 - revI;
    return `${sx(i).toFixed(1)},${sy(pt.p50).toFixed(1)}`;
  });
  const bandPoly = bandProg > 0.01 ? [...upperPts, ...lowerPts].join(" ") : "";
  const dayLabels = ["初一", "初二", "初三", "初四", "初五", "初六 (2.66分)"];

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", gap: 30, fontSize: 23, fontWeight: 800 }}>
          <span style={{ color: "#F8FAFC" }}>━ 實際</span>
          <span style={{ color: "#60A5FA" }}>━ D-1 純原因</span>
          <span style={{ color: "#93C5FD" }}>■ P90 風險帶</span>
          <span style={{ color: "#34D399" }}>┄ H-1h 即時修正</span>
        </div>
        <div style={{ opacity: badgeS, padding: "8px 22px", borderRadius: 12, background: "rgba(16,185,129,0.2)", border: "1px solid #10B981", color: "#6EE7B7", fontSize: 23, fontWeight: 900 }}>
          初六：2.66 分 → H-1h：1.95 分
        </div>
      </div>

      <div style={{ flex: 1, background: "rgba(15,23,42,0.92)", borderRadius: 22, border: "1px solid #334155", padding: "10px 14px" }}>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "100%" }}>
          {[20, 40, 60, 80].map((yv) => (
            <g key={yv}>
              <line x1={padL} y1={sy(yv)} x2={W - padR} y2={sy(yv)} stroke="#1E293B" strokeWidth={2} strokeDasharray="6 6" />
              <text x={padL - 14} y={sy(yv) + 7} textAnchor="end" fill="#94A3B8" fontSize="22" fontWeight="700">{yv}分</text>
            </g>
          ))}
          {dayLabels.map((lbl, d) => {
            const xDiv = sx(d * 48);
            const xMid = sx(d * 48 + 24);
            return (
              <g key={lbl}>
                {d > 0 && <line x1={xDiv} y1={padT} x2={xDiv} y2={H - padB} stroke="#334155" strokeWidth={1.5} strokeDasharray="4 4" />}
                <text x={xMid} y={H - 18} textAnchor="middle" fill={d === 5 ? "#34D399" : "#CBD5E1"} fontSize="24" fontWeight={d === 5 ? "900" : "700"}>{lbl}</text>
              </g>
            );
          })}
          {bandPoly && <polygon points={bandPoly} fill="rgba(96, 165, 250, 0.26)" />}
          {actualProg > 0.01 && <path d={makePath("y", actualProg)} fill="none" stroke="#F8FAFC" strokeWidth={4} strokeLinejoin="round" />}
          {p50Prog > 0.01 && <path d={makePath("p50", p50Prog)} fill="none" stroke="#3B82F6" strokeWidth={4.5} strokeLinejoin="round" />}
          {h1Prog > 0.01 && <path d={makePath("h1", h1Prog)} fill="none" stroke="#10B981" strokeWidth={4} strokeDasharray="10 6" strokeLinejoin="round" />}
        </svg>
      </div>
    </div>
  );
};

/* ==================== SCENE 7: Double-Layer Blocks + 6 Local Trip Bars ==================== */
export const Scene07LocalTrips: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Stretch ONLY the bright top excess-delay blocks while bottom dark free-flow blocks stay 100% locked!
  const recProg = interpolate(frame, [130, 230], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const eased = recProg * recProg * (3 - 2 * recProg);

  const blocks = [
    { lbl: "路段 A", base: 140, ex0: 65, ex1: 95 },
    { lbl: "路段 B", base: 110, ex0: 110, ex1: 162 },
    { lbl: "路段 C", base: 150, ex0: 45, ex1: 66 },
    { lbl: "路段 D", base: 120, ex0: 85, ex1: 125 },
  ];

  return (
    <div style={{ display: "flex", gap: 32, flex: 1 }}>
      {/* LEFT: Double-layer Excess-Delay Reconciliation Blocks */}
      <div style={{ flex: 0.95, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: "1px solid #334155", padding: "24px 30px", display: "flex", flexDirection: "column" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
          <span style={{ fontSize: 27, fontWeight: 900, color: "#60A5FA" }}>雙層積木：只伸縮塞車延滯</span>
          <span style={{ fontSize: 20, fontWeight: 800, color: eased > 0.5 ? "#34D399" : "#94A3B8" }}>
            {eased > 0.5 ? "已對齊走廊模型 ✓" : "對帳前"}
          </span>
        </div>

        <svg viewBox="0 0 740 540" style={{ width: "100%", flex: 1 }}>
          {/* Legend */}
          <rect x="40" y="18" width="24" height="24" rx="6" fill="#334155" stroke="#64748B" strokeWidth={2} />
          <text x="74" y="38" fill="#CBD5E1" fontSize="21" fontWeight="700">🔒 凌晨順暢（鎖死不動）</text>
          <rect x="355" y="18" width="24" height="24" rx="6" fill="#3B82F6" />
          <text x="389" y="38" fill="#93C5FD" fontSize="21" fontWeight="700">↕ 塞車延滯（等比伸縮）</text>

          {/* 4 Stacked Columns */}
          {blocks.map((b, i) => {
            const x = 75 + i * 165;
            const exH = interpolate(eased, [0, 1], [b.ex0, b.ex1]);
            const yBase = 480 - b.base;
            const yTop = yBase - exH;
            return (
              <g key={b.lbl}>
                {/* Locked Bottom Free-Flow Block */}
                <rect x={x} y={yBase} width="105" height={b.base} rx="10" fill="#1E293B" stroke="#475569" strokeWidth={3} />
                <text x={x + 52} y={yBase + b.base / 2 + 8} textAnchor="middle" fill="#94A3B8" fontSize="22" fontWeight="800">🔒</text>

                {/* Elastic Top Excess-Delay Block */}
                <rect x={x} y={yTop} width="105" height={exH} rx="10" fill="#2563EB" stroke="#60A5FA" strokeWidth={3} />
                <text x={x + 52} y={yTop + exH / 2 + 7} textAnchor="middle" fill="#FFFFFF" fontSize="20" fontWeight="900">
                  +{Math.round(exH / 12)}分
                </text>

                <text x={x + 52} y="516" textAnchor="middle" fill="#E2E8F0" fontSize="22" fontWeight="800">{b.lbl}</text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* RIGHT: 6 Local Trips Compact Bars */}
      <div style={{ flex: 1.05, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: "1px solid #334155", padding: "24px 32px", display: "flex", flexDirection: "column", justifyContent: "space-around" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontSize: 27, fontWeight: 900, color: "#6EE7B7" }}>局部區間實測誤差（分）</span>
          <span style={{ fontSize: 20, color: "#94A3B8", fontWeight: 700 }}>灰：舊版 ｜ 藍：純原因</span>
        </div>
        {LOCAL_TRIPS.map((tr, i) => {
          const s = spring({ frame: Math.max(0, frame - (40 + i * 16)), fps, config: { damping: 16 } });
          const pct = Math.round(((tr.old - tr.pure) / tr.old) * 100);
          return (
            <div key={tr.name} style={{ display: "flex", alignItems: "center", gap: 16 }}>
              <div style={{ width: 220, fontSize: 22, fontWeight: 800, textAlign: "right", color: "#F8FAFC" }}>{tr.name}</div>
              <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 6 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <div style={{ height: 14, width: `${(tr.old * s / 13) * 100}%`, background: "#475569", borderRadius: 6 }} />
                  <span style={{ fontSize: 18, color: "#94A3B8" }}>{tr.old.toFixed(1)}</span>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <div style={{ height: 22, width: `${(tr.pure * s / 13) * 100}%`, background: "linear-gradient(90deg,#2563EB,#38BDF8)", borderRadius: 6 }} />
                  <span style={{ fontSize: 22, color: "#60A5FA", fontWeight: 900 }}>{tr.pure.toFixed(1)}分</span>
                </div>
              </div>
              <div style={{ width: 92, textAlign: "center", padding: "6px 8px", borderRadius: 10, background: "rgba(16,185,129,0.18)", color: "#6EE7B7", fontSize: 21, fontWeight: 900 }}>
                -{pct}%
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

/* ==================== SCENE 8: Animated Anti-Leakage Time Wall + Scoreboard ==================== */
export const Scene08Summary: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Red noise projectile fires from right (future x=1560) -> hits wall at x=900 -> bounces back!
  const cyc = (frame % 90) / 90;
  const hit = cyc >= 0.45 && cyc <= 0.65;
  const projX = cyc < 0.5 ? interpolate(cyc, [0, 0.5], [1560, 918]) : interpolate(cyc, [0.5, 1], [918, 1560]);
  const projY = cyc < 0.5 ? 200 : interpolate(cyc, [0.5, 1], [200, 110]);
  const kpiS = spring({ frame: Math.max(0, frame - 80), fps, config: { damping: 14 } });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 24, flex: 1 }}>
      {/* TOP: Animated Anti-Leakage Time Wall */}
      <div style={{ flex: 1.15, background: "rgba(15,23,42,0.92)", borderRadius: 24, border: "1px solid #334155", overflow: "hidden" }}>
        <svg viewBox="0 0 1760 400" style={{ width: "100%", height: "100%" }}>
          {/* Left Zone: Past (Allowed) */}
          <rect x="40" y="34" width="800" height="332" rx="20" fill="rgba(16,185,129,0.08)" stroke="#10B981" strokeWidth={2} />
          <text x="440" y="84" textAnchor="middle" fill="#6EE7B7" fontSize="28" fontWeight="900">昨天以前（≤ D-1 允許存取）</text>

          {/* Prediction Gauge (rock steady!) */}
          <rect x="210" y="135" width="460" height="175" rx="20" fill="#0B1220" stroke="#34D399" strokeWidth={3.5} />
          <text x="440" y="195" textAnchor="middle" fill="#94A3B8" fontSize="24" fontWeight="700">預測結果變動量</text>
          <text x="440" y="272" textAnchor="middle" fill="#34D399" fontSize="64" fontWeight="900">diff = 0.0</text>

          {/* Center Glowing Time Wall */}
          <line x1="880" y1="24" x2="880" y2="376" stroke="#38BDF8" strokeWidth={hit ? 14 : 8} strokeLinecap="round" />
          <rect x="802" y="168" width="156" height="58" rx="14" fill="#0284C7" />
          <text x="880" y="206" textAnchor="middle" fill="#FFFFFF" fontSize="25" fontWeight="900">防洩漏牆</text>

          {/* Right Zone: Future (Blocked) */}
          <rect x="920" y="34" width="800" height="332" rx="20" fill="rgba(239,68,68,0.08)" stroke="#EF4444" strokeWidth={2} />
          <text x="1320" y="84" textAnchor="middle" fill="#FCA5A5" fontSize="28" fontWeight="900">未來資料（注入極端雜訊測試）</text>

          {/* Bouncing Red Noise Projectile */}
          <g transform={`translate(${projX}, ${projY})`}>
            <rect x="-78" y="-28" width="156" height="56" rx="14" fill="#EF4444" />
            <text x="0" y="9" textAnchor="middle" fill="#FFFFFF" fontSize="25" fontWeight="900">+500 分</text>
          </g>
          {hit && <circle cx="888" cy="200" r="52" fill="none" stroke="#38BDF8" strokeWidth={6} opacity={0.85} />}
        </svg>
      </div>

      {/* BOTTOM: 3 Big Final Scoreboard Cards */}
      <div style={{ display: "flex", gap: 28, opacity: kpiS, transform: `translateY(${interpolate(kpiS, [0, 1], [24, 0])}px)` }}>
        {[
          { val: "6.42 分", sub: "全線 D-1（勝複雜版 V11）", col: "#3B82F6" },
          { val: "4.15 分", sub: "出發前 1h Ridge 修正", col: "#10B981" },
          { val: "3.58 km/h", sub: "全線 314 路段（勝 V12）", col: "#F59E0B" },
        ].map((c) => (
          <div key={c.val} style={{ flex: 1, background: "rgba(15,23,42,0.94)", borderRadius: 22, border: `2.5px solid ${c.col}`, padding: "26px 28px", textAlign: "center" }}>
            <div style={{ fontSize: 64, fontWeight: 900, color: c.col, lineHeight: 1.05 }}>{c.val}</div>
            <div style={{ fontSize: 25, color: "#E2E8F0", fontWeight: 800, marginTop: 12 }}>{c.sub}</div>
          </div>
        ))}
      </div>
    </div>
  );
};
