"use client";
import { useEffect, useState } from "react";
import { SubjectData, getActivityColor, SENSOR_LABELS } from "@/lib/types";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  LineChart,
  Line,
  Legend,
} from "recharts";
import { Play, Pause, SkipBack, SkipForward } from "lucide-react";
import ActivityBadge from "./ActivityBadge";
import ConfidenceGauge from "./ConfidenceGauge";
import AttentionHeatmap from "./AttentionHeatmap";
import SensorImpBar from "./SensorImpBar";

const WAVE_COLORS = ["#2563EB", "#16A34A", "#DC2626", "#09090B", "#EA580C", "#9333EA", "#0891B2", "#DB2777"];

export default function SubjectView({ data }: { data: SubjectData }) {
  const sorted = [...data.activityStats].sort((a, b) => b.count - a.count);
  const top = sorted[0];
  const avgConf =
    data.totalFrames > 0
      ? data.activityStats.reduce((s, a) => s + a.avgConf * a.count, 0) / data.totalFrames
      : 0;
  const lastFrame = data.timeline[data.timeline.length - 1];

  const liveSamples = data.liveSamples ?? [];
  const [sampleIdx, setSampleIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    setSampleIdx(0);
    setPlaying(false);
  }, [data.subjectId]);

  useEffect(() => {
    if (!playing || liveSamples.length === 0) return;
    const timer = setInterval(() => {
      setSampleIdx((prev) => (prev + 1) % liveSamples.length);
    }, 900);
    return () => clearInterval(timer);
  }, [playing, liveSamples.length]);

  const currentSample = liveSamples[sampleIdx];
  const waveData =
    currentSample?.raw_window?.map((pt, idx) => ({
      t: idx * 5,
      AccX: pt[0],
      AccY: pt[1],
      AccZ: pt[2],
      AccRes: pt[3],
      GyroX: pt[4],
      GyroY: pt[5],
      GyroZ: pt[6],
      GyroRes: pt[7],
    })) ?? [];

  const confLine = data.timeline.map((t) => ({
    i: t.index,
    v: parseFloat((t.confidence * 100).toFixed(1)),
  }));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      {/* Row 1 — 4 KPI mini */}
      <div className="grid-4">
        {[
          { label: "Total Windows", value: data.totalFrames.toLocaleString(), bg: "#FFE600" },
          { label: "Avg ML Confidence", value: `${(avgConf * 100).toFixed(1)}%`, bg: "#A3E635" },
          { label: "Dominant Activity", value: top?.name ?? "—", bg: "#22D3EE" },
          { label: "Classes Detected", value: String(data.activityStats.length), bg: "#C084FC" },
        ].map((s) => (
          <div key={s.label} className="stat-card" style={{ borderTop: `8px solid ${s.bg}` }}>
            <div className="stat-label">{s.label}</div>
            <div className="stat-value" style={{ fontSize: "1.65rem" }}>{s.value}</div>
          </div>
        ))}
      </div>

      {/* Row 2 — Live Client-Side Sensor Stream Simulator (Backend-Free!) */}
      {liveSamples.length > 0 && currentSample && (
        <div className="card">
          <div className="card-title" style={{ flexWrap: "wrap" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
              <span>LIVE 8-AXIS SENSOR STREAM SIMULATOR</span>
              <span className="badge badge-accent" style={{ background: "#A3E635" }}>
                CLIENT-SIDE JSON PLAYBACK
              </span>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <button
                className="nb-btn nb-btn-white"
                style={{ padding: "0.35rem 0.6rem" }}
                onClick={() => setSampleIdx((prev) => (prev - 1 + liveSamples.length) % liveSamples.length)}
                title="Previous Window"
              >
                <SkipBack size={15} />
              </button>
              <button
                className={`nb-btn ${playing ? "nb-btn-coral" : "nb-btn-lime"}`}
                style={{ padding: "0.35rem 0.85rem" }}
                onClick={() => setPlaying((p) => !p)}
              >
                {playing ? <Pause size={15} /> : <Play size={15} />}
                <span>{playing ? "Pause" : "Play Stream"}</span>
              </button>
              <button
                className="nb-btn nb-btn-white"
                style={{ padding: "0.35rem 0.6rem" }}
                onClick={() => setSampleIdx((prev) => (prev + 1) % liveSamples.length)}
                title="Next Window"
              >
                <SkipForward size={15} />
              </button>
              <span className="mono" style={{ fontSize: "0.75rem", fontWeight: 800, marginLeft: 4 }}>
                FRAME {sampleIdx + 1}/{liveSamples.length} (IDX #{currentSample.index})
              </span>
            </div>
          </div>

          <div className="grid-3-1">
            <div>
              <ResponsiveContainer width="100%" height={260}>
                <LineChart data={waveData} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--nb-grid)" />
                  <XAxis dataKey="t" tick={{ fill: "var(--nb-ink)", fontSize: 10, fontWeight: 700 }} />
                  <YAxis tick={{ fill: "var(--nb-ink)", fontSize: 10, fontWeight: 700 }} />
                  <Tooltip
                    contentStyle={{
                      background: "#FFE600",
                      color: "#09090B",
                      border: "2.5px solid #09090B",
                      fontSize: 11,
                      fontWeight: 700,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11, fontWeight: 700 }} />
                  <Line type="monotone" dataKey="AccRes" stroke="var(--nb-ink)" strokeWidth={2.8} dot={false} />
                  <Line type="monotone" dataKey="GyroRes" stroke={WAVE_COLORS[7]} strokeWidth={2.5} dot={false} />
                  <Line type="monotone" dataKey="AccX" stroke={WAVE_COLORS[0]} strokeWidth={1.5} dot={false} />
                  <Line type="monotone" dataKey="AccY" stroke={WAVE_COLORS[1]} strokeWidth={1.5} dot={false} />
                  <Line type="monotone" dataKey="AccZ" stroke={WAVE_COLORS[2]} strokeWidth={1.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div
              style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: "0.85rem",
                background: "var(--nb-paper)",
                border: "2.5px solid var(--nb-border-color)",
                padding: "1rem",
              }}
            >
              <ConfidenceGauge value={currentSample.confidence} size={136} />
              <ActivityBadge activity={currentSample.activity} confidence={currentSample.confidence} size="lg" />
              <div className="mono" style={{ fontSize: "0.7rem", fontWeight: 700, color: "var(--nb-muted)", textAlign: "center" }}>
                TOP SENSOR:{" "}
                <strong style={{ color: "var(--nb-ink)" }}>
                  {SENSOR_LABELS[
                    currentSample.local_imp.indexOf(Math.max(...currentSample.local_imp))
                  ] ?? "Acc Res"}
                </strong>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Row 3 — Confidence timeline + Last Window */}
      <div className="grid-3-1">
        <div className="card">
          <div className="card-title">
            <span>Session Confidence Timeline</span>
            <span className="badge badge-accent" style={{ background: "#22D3EE" }}>200-SAMPLE TIMELINE</span>
          </div>
          <ResponsiveContainer width="100%" height={260}>
            <AreaChart data={confLine} margin={{ top: 8, right: 16, bottom: 20, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--nb-grid)" />
              <XAxis
                dataKey="i"
                tick={{ fill: "var(--nb-ink)", fontSize: 11, fontWeight: 700 }}
                label={{ value: "Window Index", position: "insideBottom", offset: -10, fill: "var(--nb-ink)", fontSize: 11, fontWeight: 700 }}
              />
              <YAxis tick={{ fill: "var(--nb-ink)", fontSize: 11, fontWeight: 700 }} domain={[0, 100]} unit="%" />
              <Tooltip
                contentStyle={{
                  background: "#FFE600",
                  color: "#09090B",
                  border: "2.5px solid #09090B",
                  boxShadow: "3px 3px 0px #09090B",
                  fontSize: 12,
                  fontWeight: 700,
                }}
                formatter={(v) => [`${v}%`, "Confidence"]}
              />
              <Area
                type="monotone"
                dataKey="v"
                stroke="var(--nb-ink)"
                strokeWidth={2.5}
                fill="#22D3EE"
                fillOpacity={0.45}
                dot={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div
          className="card"
          style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "1rem" }}
        >
          <div className="card-title" style={{ width: "100%" }}>
            <span>Latest Window</span>
            <span className="badge badge-accent" style={{ background: "#FFE600" }}>WATCH</span>
          </div>
          {lastFrame && (
            <>
              <ConfidenceGauge value={lastFrame.confidence} size={155} />
              <ActivityBadge activity={lastFrame.activity} confidence={lastFrame.confidence} size="lg" />
            </>
          )}
        </div>
      </div>

      {/* Row 4 — Activity bars + Sensor imp */}
      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Activity Breakdown</span>
            <span className="mono" style={{ fontSize: "0.72rem" }}>{sorted.length} ACTIVITIES</span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem", maxHeight: "19rem", overflowY: "auto", paddingRight: 6 }}>
            {sorted.map((act) => {
              const color = getActivityColor(act.name);
              const pct = data.totalFrames > 0 ? (act.count / data.totalFrames) * 100 : 0;
              return (
                <div key={act.name}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                    <ActivityBadge activity={act.name} size="sm" />
                    <span className="mono" style={{ fontSize: "0.75rem", fontWeight: 800 }}>
                      {act.count} wins ({pct.toFixed(1)}%) · {(act.avgConf * 100).toFixed(1)}% conf
                    </span>
                  </div>
                  <div style={{ height: 12, background: "var(--nb-surface-muted)", border: "2px solid var(--nb-border-color)" }}>
                    <div
                      style={{
                        width: `${Math.max(2, pct)}%`,
                        height: "100%",
                        background: color,
                        borderRight: "2px solid var(--nb-border-color)",
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
          <SensorImpBar
            values={lastFrame?.local_imp ?? new Array(8).fill(0.125)}
            title="Subject Sensor Attribution (Latest Frame)"
          />
          {lastFrame && <AttentionHeatmap attention={lastFrame.attention} />}
        </div>
      </div>
    </div>
  );
}
