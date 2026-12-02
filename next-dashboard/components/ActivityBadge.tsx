"use client";
import { getActivityColor } from "@/lib/types";

interface ActivityBadgeProps {
  activity: string;
  confidence?: number;
  size?: "sm" | "md" | "lg";
}

export default function ActivityBadge({ activity, confidence, size = "md" }: ActivityBadgeProps) {
  const color = getActivityColor(activity);
  const pad = size === "lg" ? "0.45rem 0.9rem" : size === "sm" ? "0.2rem 0.5rem" : "0.3rem 0.65rem";
  const fontSize = size === "lg" ? "0.9rem" : size === "sm" ? "0.68rem" : "0.75rem";

  return (
    <span
      className="badge"
      style={{
        padding: pad,
        fontSize,
        background: "var(--nb-card)",
        color: "var(--nb-ink)",
        borderLeft: `8px solid ${color}`,
      }}
    >
      <span className="badge-dot" style={{ background: color }} />
      <span>{activity}</span>
      {confidence !== undefined && (
        <span className="mono" style={{ marginLeft: 4, fontWeight: 800, color: "var(--nb-ink)" }}>
          {(confidence * 100).toFixed(1)}%
        </span>
      )}
    </span>
  );
}
