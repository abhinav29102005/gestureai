"use client";

export default function AttentionHeatmap({
  attention,
  title = "Kinetic Energy Envelope (20 Bins)",
}: {
  attention: number[];
  title?: string;
}) {
  const bins = attention?.length ? attention.slice(0, 20) : new Array(20).fill(0);
  const maxVal = Math.max(...bins, 0.0001);

  return (
    <div>
      <div className="card-title" style={{ marginBottom: "0.75rem" }}>
        <span>{title}</span>
        <span className="mono" style={{ fontSize: "0.7rem" }}>200 SAMPLES</span>
      </div>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: `repeat(${bins.length}, minmax(0, 1fr))`,
          gap: "4px",
          padding: "0.6rem",
          background: "#09090B",
          border: "2.5px solid #09090B",
        }}
      >
        {bins.map((v, i) => {
          const norm = v / maxVal;
          const bg =
            norm > 0.75
              ? "#FF5C5C"
              : norm > 0.5
              ? "#FFE600"
              : norm > 0.25
              ? "#A3E635"
              : "#22D3EE";
          return (
            <div
              key={i}
              title={`Bin ${i + 1}: ${(v * 100).toFixed(2)}%`}
              style={{
                height: 36,
                background: bg,
                opacity: Math.max(0.25, norm),
                border: "1px solid #09090B",
              }}
            />
          );
        })}
      </div>
      <div
        className="mono"
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: "0.68rem",
          fontWeight: 700,
          marginTop: "0.4rem",
          color: "var(--nb-muted)",
        }}
      >
        <span>t = 0ms</span>
        <span>PEAK KINETIC ACTIVITY</span>
        <span>t = 2000ms</span>
      </div>
    </div>
  );
}
