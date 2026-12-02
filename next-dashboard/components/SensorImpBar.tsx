"use client";
import { SENSOR_LABELS } from "@/lib/types";

const BAR_COLORS = [
  "#60A5FA",
  "#60A5FA",
  "#60A5FA",
  "#A3E635",
  "#FB923C",
  "#FB923C",
  "#FB923C",
  "#22D3EE",
];

export default function SensorImpBar({
  values,
  title = "8-Axis Sensor Attribution",
}: {
  values: number[];
  title?: string;
}) {
  const safeVals = values?.length === 8 ? values : new Array(8).fill(0.125);
  const maxVal = Math.max(...safeVals, 0.01);

  return (
    <div>
      <div className="card-title">{title}</div>
      <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
        {SENSOR_LABELS.map((label, idx) => {
          const v = safeVals[idx] ?? 0;
          const pct = (v * 100).toFixed(1);
          const w = Math.max(4, (v / maxVal) * 100);
          return (
            <div key={label} style={{ display: "grid", gridTemplateColumns: "82px 1fr 56px", alignItems: "center", gap: "0.6rem" }}>
              <span className="mono" style={{ fontSize: "0.75rem", fontWeight: 800 }}>
                {label}
              </span>
              <div style={{ height: 18, background: "var(--nb-surface-muted)", border: "2px solid var(--nb-border-color)", position: "relative" }}>
                <div
                  style={{
                    width: `${w}%`,
                    height: "100%",
                    background: BAR_COLORS[idx],
                    borderRight: "2px solid var(--nb-border-color)",
                    transition: "width 0.3s ease",
                  }}
                />
              </div>
              <span className="mono" style={{ fontSize: "0.75rem", fontWeight: 800, textAlign: "right" }}>
                {pct}%
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
