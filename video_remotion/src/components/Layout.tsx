import React from "react";
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";

export const FONT_FAMILY =
  "'PingFang TC', 'Heiti TC', 'Noto Sans TC', 'Microsoft JhengHei', -apple-system, sans-serif";

export interface SubtitleCue {
  readonly start: number;
  readonly end: number;
  readonly text: string;
}

export const SceneShell: React.FC<{
  badge: string;
  title: string;
  subtitle: string;
  cues: readonly SubtitleCue[];
  sceneIndex: number;
  totalScenes: number;
  children: React.ReactNode;
}> = ({ badge, title, cues, sceneIndex, totalScenes, children }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const headerSpring = spring({ frame, fps, config: { damping: 18, stiffness: 130 } });
  const titleY = interpolate(headerSpring, [0, 1], [18, 0]);
  const titleOp = interpolate(headerSpring, [0, 1], [0, 1]);
  const gridShift = (frame * 0.35) % 60;

  const activeCue = cues.find((c) => frame >= c.start && frame < c.end);
  const cueLocal = activeCue ? frame - activeCue.start : 0;
  const cueSpring = spring({ frame: cueLocal, fps, config: { damping: 20, stiffness: 190 } });
  const cueY = interpolate(cueSpring, [0, 1], [12, 0]);
  const cueOp = activeCue ? interpolate(cueSpring, [0, 1], [0, 1]) : 0;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: "#070D1A",
        fontFamily: FONT_FAMILY,
        color: "#F8FAFC",
        overflow: "hidden",
      }}
    >
      {/* Subtle drifting dot grid */}
      <div
        style={{
          position: "absolute",
          inset: -60,
          backgroundImage: "radial-gradient(rgba(148, 163, 184, 0.13) 1.5px, transparent 1.5px)",
          backgroundSize: "60px 60px",
          transform: `translate(${gridShift}px, ${gridShift * 0.4}px)`,
        }}
      />
      {/* Soft ambient glows */}
      <div
        style={{
          position: "absolute",
          top: -220,
          right: -180,
          width: 780,
          height: 780,
          borderRadius: "50%",
          background: "radial-gradient(circle, rgba(59,130,246,0.14) 0%, transparent 68%)",
        }}
      />
      <div
        style={{
          position: "absolute",
          bottom: -240,
          left: -160,
          width: 720,
          height: 720,
          borderRadius: "50%",
          background: "radial-gradient(circle, rgba(16,185,129,0.10) 0%, transparent 68%)",
        }}
      />

      {/* Top progress bar */}
      <div style={{ position: "absolute", top: 0, left: 0, right: 0, height: 6, background: "#1E293B" }}>
        <div
          style={{
            height: "100%",
            width: `${((sceneIndex + 1) / totalScenes) * 100}%`,
            background: "linear-gradient(90deg, #3B82F6, #10B981)",
          }}
        />
      </div>

      {/* Compact single-line header */}
      <div
        style={{
          position: "absolute",
          top: 34,
          left: 72,
          right: 72,
          display: "flex",
          alignItems: "center",
          gap: 22,
          opacity: titleOp,
          transform: `translateY(${titleY}px)`,
        }}
      >
        <div
          style={{
            padding: "8px 20px",
            borderRadius: 999,
            background: "rgba(37, 99, 235, 0.24)",
            border: "1px solid rgba(96, 165, 250, 0.5)",
            color: "#93C5FD",
            fontSize: 22,
            fontWeight: 800,
            whiteSpace: "nowrap",
          }}
        >
          {badge}
        </div>
        <div style={{ fontSize: 44, fontWeight: 900, color: "#F8FAFC", letterSpacing: 0.5 }}>
          {title}
        </div>
      </div>

      {/* Large Visual Stage (76% of screen height!) */}
      <div
        style={{
          position: "absolute",
          top: 120,
          left: 64,
          right: 64,
          bottom: 124,
          display: "flex",
          flexDirection: "column",
        }}
      >
        {children}
      </div>

      {/* Clean Live Subtitles */}
      <div
        style={{
          position: "absolute",
          bottom: 24,
          left: 80,
          right: 80,
          display: "flex",
          justifyContent: "center",
          pointerEvents: "none",
        }}
      >
        {activeCue && (
          <div
            style={{
              opacity: cueOp,
              transform: `translateY(${cueY}px)`,
              background: "rgba(15, 23, 42, 0.92)",
              border: "1px solid rgba(96, 165, 250, 0.42)",
              boxShadow: "0 10px 30px rgba(0, 0, 0, 0.5)",
              borderRadius: 16,
              padding: "14px 36px",
              fontSize: 31,
              fontWeight: 700,
              color: "#F8FAFC",
              textAlign: "center",
              maxWidth: 1680,
            }}
          >
            {activeCue.text}
          </div>
        )}
      </div>
    </AbsoluteFill>
  );
};
