"use client";

interface StatCardProps {
  label: string;
  value: string;
  sub?: string;
  accent?: "yellow" | "lime" | "cyan" | "coral" | "violet";
  tag?: string;
}

const ACCENTS = {
  yellow: "#FFE600",
  lime: "#A3E635",
  cyan: "#22D3EE",
  coral: "#FF5C5C",
  violet: "#C084FC",
};

export default function StatCard({
  label,
  value,
  sub,
  accent = "yellow",
  tag = "KPI",
}: StatCardProps) {
  const bg = ACCENTS[accent];

  return (
    <div className="stat-card" style={{ borderTop: `8px solid ${bg}` }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <span
          className="mono"
          style={{
            fontSize: "0.68rem",
            fontWeight: 800,
            padding: "0.15rem 0.45rem",
            background: bg,
            color: accent === "coral" ? "#FFFFFF" : "#09090B",
            border: "2px solid #09090B",
          }}
        >
          {tag}
        </span>
        <span
          style={{
            width: 10,
            height: 10,
            background: bg,
            border: "2px solid #09090B",
            display: "inline-block",
          }}
        />
      </div>
      <div className="stat-label" style={{ marginTop: "0.35rem" }}>
        {label}
      </div>
      <div className="stat-value">{value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}
