"use client";

export default function ConfidenceGauge({ value, size = 160 }: { value: number; size?: number }) {
  const pct = Math.max(0, Math.min(100, value * 100));
  const r = size * 0.38;
  const cx = size / 2;
  const cy = size / 2;
  const circ = 2 * Math.PI * r;
  const dashOffset = circ * (1 - pct / 100);
  const fillColor = pct >= 70 ? "#A3E635" : pct >= 45 ? "#FFE600" : "#FF5C5C";

  return (
    <div style={{ position: "relative", width: size, height: size, display: "flex", alignItems: "center", justifyContent: "center" }}>
      <svg width={size} height={size} style={{ transform: "rotate(-90deg)" }}>
        <circle
          cx={cx}
          cy={cy}
          r={r}
          fill="var(--nb-paper)"
          stroke="var(--nb-border-color)"
          strokeWidth={14}
        />
        <circle
          cx={cx}
          cy={cy}
          r={r}
          fill="none"
          stroke={fillColor}
          strokeWidth={10}
          strokeDasharray={circ}
          strokeDashoffset={dashOffset}
          strokeLinecap="butt"
          style={{ transition: "stroke-dashoffset 0.3s ease" }}
        />
      </svg>
      <div
        style={{
          position: "absolute",
          textAlign: "center",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
        }}
      >
        <span className="mono" style={{ fontSize: size * 0.2, fontWeight: 900, lineHeight: 1, color: "var(--nb-ink)" }}>
          {pct.toFixed(1)}%
        </span>
        <span className="mono" style={{ fontSize: "0.62rem", fontWeight: 800, color: "var(--nb-muted)", marginTop: 4 }}>
          CONFIDENCE
        </span>
      </div>
    </div>
  );
}
