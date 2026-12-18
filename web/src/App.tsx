import React, { useEffect, useMemo, useState } from "react";
import { AcademicPaperTab } from "./AcademicPaperTab";

interface CorridorInfo {
  id: string;
  hw: string;
  dir: string;
  route: string;
  km: number;
}
interface HolidayInfo {
  id: string;
  year: number;
  event: string;
  label: string;
  start: string;
  end: string;
  dates: string[];
}
interface MetaData {
  updated_at: string;
  model_summary: {
    name: string;
    corridor_d1_mae: number;
    corridor_d1_mape: number;
    corridor_h1_mae: number;
    section_spd_mae: number;
    p90_cov: number;
    leakage_diff: number;
  };
  corridors: CorridorInfo[];
  holidays: HolidayInfo[];
  shap_hours: number[];
}
interface DayForecast {
  ff: number;
  p50: number[];
  p90: number[];
  shap: Record<string, { base: number; pred: number; g: Record<string, number> }>;
}
interface VerifyDay {
  mae_d1: number;
  mae_h1: number;
  act: number[];
  d1: number[];
  p90: number[];
  h1: number[];
}

const WD = ["日", "一", "二", "三", "四", "五", "六"];
const fmtDay = (ds: string) => {
  const d = new Date(ds + "T00:00:00");
  return `${ds.slice(5)} (週${WD[d.getDay()]})`;
};

const HourlyChart: React.FC<{
  p50: number[];
  p90: number[];
  act?: number[];
  h1?: number[];
  ff?: number;
}> = ({ p50, p90, act, h1, ff }) => {
  const W = 820;
  const H = 260;
  const padL = 52;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const all = [...p50, ...p90, ...(act || []), ...(h1 || [])];
  const yMin = Math.floor(Math.min(...all) * 0.92);
  const yMax = Math.ceil(Math.max(...all) * 1.06);
  const sx = (i: number) => padL + (i / 23) * (W - padL - padR);
  const sy = (v: number) => padT + (H - padT - padB) - ((v - yMin) / Math.max(yMax - yMin, 1)) * (H - padT - padB);

  const line = (arr: number[]) =>
    arr.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");

  const bandPoly = [
    ...p90.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`),
    ...p50.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).reverse(),
  ].join(" ");

  const yTicks = [yMin, Math.round((yMin + yMax) / 2), yMax];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
      {yTicks.map((yv) => (
        <g key={yv}>
          <line x1={padL} y1={sy(yv)} x2={W - padR} y2={sy(yv)} stroke="#E2DDD2" strokeDasharray="4 4" />
          <text x={padL - 8} y={sy(yv) + 4} textAnchor="end" fill="#5A6472" fontSize="11">
            {yv}分
          </text>
        </g>
      ))}
      {[0, 4, 8, 12, 16, 20, 23].map((h) => (
        <text key={h} x={sx(h)} y={H - 10} textAnchor="middle" fill="#5A6472" fontSize="11">
          {String(h).padStart(2, "0")}:00
        </text>
      ))}
      {ff !== undefined && (
        <line x1={padL} y1={sy(ff)} x2={W - padR} y2={sy(ff)} stroke="#94A3B8" strokeDasharray="3 3" strokeWidth={1.2} />
      )}
      <polygon points={bandPoly} fill="rgba(61, 90, 108, 0.16)" />
      <path d={line(p50)} fill="none" stroke="#3D5A6C" strokeWidth={2.8} strokeLinejoin="round" />
      {h1 && <path d={line(h1)} fill="none" stroke="#166534" strokeWidth={2.2} strokeDasharray="6 4" />}
      {act && <path d={line(act)} fill="none" stroke="#1F242D" strokeWidth={2.4} strokeLinejoin="round" />}
    </svg>
  );
};

export default function App() {
  const [meta, setMeta] = useState<MetaData | null>(null);
  const [forecasts, setForecasts] = useState<Record<string, Record<string, DayForecast>> | null>(null);
  const [verify, setVerify] = useState<Record<string, Record<string, VerifyDay>> | null>(null);

  const [tab, setTab] = useState<"plan" | "shap" | "verify" | "paper">("plan");
  const [corId, setCorId] = useState("N5_NB");
  const [holId, setHolId] = useState("2027_春節");
  const [selDate, setSelDate] = useState("");
  const [shapHr, setShapHr] = useState(15);
  const [verDate, setVerDate] = useState("2026-02-20");

  useEffect(() => {
    Promise.all([
      fetch("./data/meta.json").then((r) => r.json()),
      fetch("./data/holidays_2026_2027.json").then((r) => r.json()),
      fetch("./data/verify_2026.json").then((r) => r.json()),
    ]).then(([m, f, v]) => {
      setMeta(m);
      setForecasts(f);
      setVerify(v);
      const defHol = m.holidays.find((h: HolidayInfo) => h.id === "2027_春節") || m.holidays[0];
      if (defHol) {
        setHolId(defHol.id);
        setSelDate(defHol.dates[Math.min(3, defHol.dates.length - 1)]);
      }
    });
  }, []);

  const curCor = useMemo(() => meta?.corridors.find((c) => c.id === corId), [meta, corId]);
  const curHol = useMemo(() => meta?.holidays.find((h) => h.id === holId), [meta, holId]);

  useEffect(() => {
    if (curHol && !curHol.dates.includes(selDate)) {
      setSelDate(curHol.dates[Math.min(Math.floor(curHol.dates.length / 2), curHol.dates.length - 1)]);
    }
  }, [curHol, selDate]);

  const dayData = forecasts?.[corId]?.[selDate];
  const daySummary = useMemo(() => {
    if (!curHol || !forecasts?.[corId]) return [];
    return curHol.dates.map((ds) => {
      const d = forecasts[corId][ds];
      if (!d) return null;
      // Search best departure hour in 05:00..21:00
      let bestHr = 6;
      let bestVal = 9999;
      let peakHr = 15;
      let peakVal = -1;
      for (let h = 5; h <= 21; h++) {
        if (d.p50[h] < bestVal) {
          bestVal = d.p50[h];
          bestHr = h;
        }
        if (d.p50[h] > peakVal) {
          peakVal = d.p50[h];
          peakHr = h;
        }
      }
      const ratio = peakVal / Math.max(d.ff, 1);
      return { ds, bestHr, bestVal, peakHr, peakVal, peakP90: d.p90[peakHr], ratio };
    }).filter(Boolean) as Array<{
      ds: string; bestHr: number; bestVal: number; peakHr: number; peakVal: number; peakP90: number; ratio: number;
    }>;
  }, [curHol, forecasts, corId]);

  const verDates = useMemo(() => Object.keys(verify?.[corId] || {}).sort().reverse(), [verify, corId]);
  const curVer = verify?.[corId]?.[verDate];

  if (!meta || !forecasts || !verify) {
    return <div className="app-wrap">載入國道預測資料中…</div>;
  }

  return (
    <div className="app-wrap">
      <header className="topbar">
        <div>
          <h1 className="brand-title">台灣國道連假塞車預測</h1>
          <p className="brand-sub">7 欄極簡純因果機器學習模型・2026–2027 全線事前預報</p>
        </div>
        <div className="trust-pills">
          <span className="pill">2026 全線 MAE {meta.model_summary.corridor_d1_mae} 分</span>
          <span className="pill">H-1h 修正 {meta.model_summary.corridor_h1_mae} 分</span>
          <span className="pill">防洩漏 diff = 0.0</span>
        </div>
      </header>

      {tab !== "paper" && (
      <section className="controls">
        <div className="ctrl-box">
          <label className="ctrl-label" htmlFor="cor-sel">國道與方向</label>
          <select id="cor-sel" className="ctrl-select" value={corId} onChange={(e) => setCorId(e.target.value)}>
            {meta.corridors.map((c) => (
              <option key={c.id} value={c.id}>
                {c.hw} {c.dir}（{c.route}）
              </option>
            ))}
          </select>
        </div>
        {tab !== "verify" ? (
          <div className="ctrl-box">
            <label className="ctrl-label" htmlFor="hol-sel">選擇連假（2026–2027）</label>
            <select id="hol-sel" className="ctrl-select" value={holId} onChange={(e) => setHolId(e.target.value)}>
              {meta.holidays.map((h) => (
                <option key={h.id} value={h.id}>
                  {h.label}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <div className="ctrl-box">
            <label className="ctrl-label" htmlFor="ver-sel">選擇 2026 已實測日期</label>
            <select id="ver-sel" className="ctrl-select" value={verDate} onChange={(e) => setVerDate(e.target.value)}>
              {verDates.map((ds) => (
                <option key={ds} value={ds}>
                  {fmtDay(ds)}
                </option>
              ))}
            </select>
          </div>
        )}
      </section>
      )}

      <nav className="tabs">
        <button className={`tab-btn ${tab === "plan" ? "active" : ""}`} onClick={() => setTab("plan")}>
          連假分天規劃
        </button>
        <button className={`tab-btn ${tab === "shap" ? "active" : ""}`} onClick={() => setTab("shap")}>
          塞車原因帳單
        </button>
        <button className={`tab-btn ${tab === "verify" ? "active" : ""}`} onClick={() => setTab("verify")}>
          2026 實測驗證
        </button>
        <button className={`tab-btn ${tab === "paper" ? "active" : ""}`} onClick={() => setTab("paper")}>
          論文與技術原理
        </button>
      </nav>

      {tab === "plan" && dayData && (
        <>
          <section className="card">
            <h2 className="card-title">
              {curCor?.hw} {curCor?.dir}（{curCor?.km} km）— 點選日期看逐小時曲線
            </h2>
            <div className="day-chips">
              {curHol?.dates.map((ds) => (
                <button
                  key={ds}
                  className={`chip ${selDate === ds ? "active" : ""}`}
                  onClick={() => setSelDate(ds)}
                >
                  {fmtDay(ds)}
                </button>
              ))}
            </div>

            {(() => {
              const cur = daySummary.find((r) => r.ds === selDate);
              if (!cur) return null;
              return (
                <div className="kpi-grid" style={{ marginBottom: 14 }}>
                  <div className="kpi">
                    <div className="kpi-lbl">建議最順出發（05–21時）</div>
                    <div className="kpi-val" style={{ color: "var(--good)" }}>
                      {String(cur.bestHr).padStart(2, "0")}:00
                    </div>
                    <div className="kpi-note">預估 {cur.bestVal.toFixed(1)} 分鐘</div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-lbl">當日最塞尖峰</div>
                    <div className="kpi-val" style={{ color: "var(--bad)" }}>
                      {cur.peakVal.toFixed(1)} 分
                    </div>
                    <div className="kpi-note">出現在 {String(cur.peakHr).padStart(2, "0")}:00</div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-lbl">P90 最壞情境上界</div>
                    <div className="kpi-val" style={{ color: "var(--accent)" }}>
                      {cur.peakP90.toFixed(1)} 分
                    </div>
                    <div className="kpi-note">90%+ 涵蓋率風險帶</div>
                  </div>
                </div>
              );
            })()}

            <HourlyChart p50={dayData.p50} p90={dayData.p90} ff={dayData.ff} />
            <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 6 }}>
              實線：事前預測 P50｜陰影：P90 風險區間｜虛線：凌晨順暢基準（{dayData.ff} 分）
            </div>
          </section>

          <section className="card">
            <h2 className="card-title">連假分天比較表（比較哪一天最省時）</h2>
            <table className="data-table">
              <thead>
                <tr>
                  <th>日期</th>
                  <th>最順時段</th>
                  <th>尖峰預估</th>
                  <th>P90 最壞</th>
                  <th>擁擠程度</th>
                </tr>
              </thead>
              <tbody>
                {daySummary.map((r) => {
                  const cls = r.ratio >= 1.45 ? "badge-bad" : r.ratio >= 1.18 ? "badge-warn" : "badge-good";
                  const txt = r.ratio >= 1.45 ? "嚴重壅塞" : r.ratio >= 1.18 ? "中度壅塞" : "相對順暢";
                  return (
                    <tr key={r.ds} onClick={() => setSelDate(r.ds)} style={{ cursor: "pointer" }}>
                      <td><strong>{fmtDay(r.ds)}</strong></td>
                      <td>{String(r.bestHr).padStart(2, "0")}:00（{r.bestVal.toFixed(0)}分）</td>
                      <td>{r.peakVal.toFixed(1)} 分</td>
                      <td>{r.peakP90.toFixed(1)} 分</td>
                      <td><span className={`badge ${cls}`}>{txt}</span></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </section>
        </>
      )}

      {tab === "shap" && dayData && (
        <section className="card">
          <h2 className="card-title">單時段「塞車原因帳單」（TreeSHAP 分鐘數拆解）</h2>
          <div className="day-chips">
            {curHol?.dates.map((ds) => (
              <button key={ds} className={`chip ${selDate === ds ? "active" : ""}`} onClick={() => setSelDate(ds)}>
                {fmtDay(ds)}
              </button>
            ))}
          </div>
          <div className="day-chips">
            {meta.shap_hours.map((h) => (
              <button key={h} className={`chip ${shapHr === h ? "active" : ""}`} onClick={() => setShapHr(h)}>
                {String(h).padStart(2, "0")}:00
              </button>
            ))}
          </div>

          {(() => {
            const info = dayData.shap[String(shapHr)];
            if (!info) return null;
            const entries = Object.entries(info.g);
            const maxAbs = Math.max(...entries.map(([, v]) => Math.abs(v)), 1);
            return (
              <div style={{ marginTop: 12 }}>
                <div className="kpi-grid" style={{ marginBottom: 18 }}>
                  <div className="kpi">
                    <div className="kpi-lbl">全年平均基準</div>
                    <div className="kpi-val">{info.base.toFixed(1)} 分</div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-lbl">{String(shapHr).padStart(2, "0")}:00 最終預測</div>
                    <div className="kpi-val" style={{ color: "var(--accent)" }}>{info.pred.toFixed(1)} 分</div>
                  </div>
                </div>
                {entries.map(([k, v]) => (
                  <div key={k} className="shap-row">
                    <div className="shap-lbl">{k.replace("（幾點幾分）", "")}</div>
                    <div className="shap-track">
                      <div
                        style={{
                          width: `${Math.max((Math.abs(v) / maxAbs) * 100, 4)}%`,
                          height: "100%",
                          background: v >= 0 ? "var(--bad)" : "var(--good)",
                          borderRadius: 6,
                        }}
                      />
                    </div>
                    <div className="shap-val" style={{ color: v >= 0 ? "var(--bad)" : "var(--good)" }}>
                      {v >= 0 ? `+${v.toFixed(1)}` : v.toFixed(1)} 分
                    </div>
                  </div>
                ))}
              </div>
            );
          })()}
        </section>
      )}

      {tab === "verify" && curVer && (
        <section className="card">
          <h2 className="card-title">
            {curCor?.hw} {curCor?.dir} — {fmtDay(verDate)} 高公局實測對照
          </h2>
          <div className="kpi-grid" style={{ marginBottom: 14 }}>
            <div className="kpi">
              <div className="kpi-lbl">D-1 純原因誤差 (MAE)</div>
              <div className="kpi-val" style={{ color: "var(--accent)" }}>{curVer.mae_d1.toFixed(1)} 分</div>
              <div className="kpi-note">出發前一天純事前預測</div>
            </div>
            <div className="kpi">
              <div className="kpi-lbl">H-1h 即時修正 (MAE)</div>
              <div className="kpi-val" style={{ color: "var(--good)" }}>{curVer.mae_h1.toFixed(1)} 分</div>
              <div className="kpi-note">20 行 Ridge 修正</div>
            </div>
          </div>
          <HourlyChart p50={curVer.d1} p90={curVer.p90} act={curVer.act} h1={curVer.h1} />
          <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 6 }}>
            黑線：高公局 TDCS 實際｜灰藍線：事前預測 D-1（含 P90 陰影）｜綠虛線：出發前 1h Ridge 修正
          </div>
        </section>
      )}

      {tab === "paper" && <AcademicPaperTab />}

      <footer className="footer">
        <div>
          <strong>資料來源與免責聲明</strong>：交通資料取自交通部高速公路局電子收費系統交通資料庫（TDCS M05A），採政府資料開放授權條款。本網站預測結果僅供連假行程規劃參考，實際路況受突發事故、施工與管制措施影響，出發前請配合高公局 1968 即時路況。
        </div>
        <div style={{ marginTop: 6 }}>
          開源專案：<a href="https://github.com/allenbear23/taiwan-freeway-congestion" target="_blank" rel="noreferrer">GitHub Repository</a>｜模型更新：{meta.updated_at}
        </div>
      </footer>
    </div>
  );
}
