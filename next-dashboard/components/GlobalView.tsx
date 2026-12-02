"use client";
import { GlobalStats, getActivityColor, formatNumber } from "@/lib/types";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  Radar,
  PieChart,
  Pie,
  Legend,
  CartesianGrid,
} from "recharts";
import SensorImpBar from "./SensorImpBar";
import ActivityBadge from "./ActivityBadge";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const ChartTip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div
      style={{
        background: "#FFE600",
        border: "2.5px solid #09090B",
        boxShadow: "3px 3px 0px #09090B",
        padding: "0.55rem 0.8rem",
      }}
    >
      <div style={{ fontWeight: 800, fontSize: 12, color: "#09090B" }}>{label}</div>
      <div className="mono" style={{ fontWeight: 800, fontSize: 12, color: "#09090B" }}>
        {payload[0].value.toLocaleString()} windows
      </div>
    </div>
  );
};

export default function GlobalView({
  stats,
  searchQuery,
  onSelectSubject,
}: {
  stats: GlobalStats;
  searchQuery: string;
  onSelectSubject: (id: string) => void;
}) {
  const top10 = [...stats.activityBreakdown].sort((a, b) => b.count - a.count).slice(0, 10);
  const radarData = stats.activityBreakdown.map((a) => ({
    subject: a.name.length > 11 ? a.name.slice(0, 10) + "…" : a.name,
    confidence: parseFloat((a.avgConf * 100).toFixed(1)),
  }));
  const pieData = stats.activityBreakdown.map((a) => ({ name: a.name, value: a.count }));
  const avgConf =
    stats.activityBreakdown.length > 0
      ? stats.activityBreakdown.reduce((s, a) => s + a.avgConf, 0) / stats.activityBreakdown.length
      : 0;

  const q = searchQuery.trim().toLowerCase();
  const filteredSubjects = (stats.subjectSummaries ?? []).filter(
    (s) =>
      !q ||
      s.id.toLowerCase().includes(q) ||
      s.topActivity.toLowerCase().includes(q)
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      {/* Row 1 */}
      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Activity Window Count — Top 10</span>
            <span className="badge badge-accent" style={{ background: "#FFE600" }}>PREDICTED</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={top10} margin={{ top: 8, right: 16, bottom: 56, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--nb-grid)" />
              <XAxis
                dataKey="name"
                tick={{ fill: "var(--nb-ink)", fontSize: 11, fontWeight: 700 }}
                angle={-35}
                textAnchor="end"
                interval={0}
              />
              <YAxis tick={{ fill: "var(--nb-ink)", fontSize: 11, fontWeight: 700 }} />
              <Tooltip content={<ChartTip />} />
              <Bar dataKey="count" maxBarSize={48} stroke="var(--nb-border-color)" strokeWidth={2}>
                {top10.map((a) => (
                  <Cell key={a.name} fill={getActivityColor(a.name)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Mean ML Confidence per Activity</span>
            <span className="badge badge-accent" style={{ background: "#22D3EE" }}>RADAR</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <RadarChart data={radarData} outerRadius="70%">
              <PolarGrid stroke="var(--nb-ink)" strokeOpacity={0.25} />
              <PolarAngleAxis dataKey="subject" tick={{ fill: "var(--nb-ink)", fontSize: 10, fontWeight: 700 }} />
              <Radar
                dataKey="confidence"
                stroke="var(--nb-ink)"
                fill="#A3E635"
                fillOpacity={0.55}
                strokeWidth={2.5}
                dot={{ fill: "var(--nb-ink)", r: 3.5 }}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Row 2 */}
      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Global Activity Distribution</span>
            <span className="badge badge-accent" style={{ background: "#C084FC" }}>18 CLASSES</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <PieChart>
              <Pie
                data={pieData}
                cx="50%"
                cy="48%"
                innerRadius={62}
                outerRadius={104}
                paddingAngle={2}
                dataKey="value"
                stroke="var(--nb-border-color)"
                strokeWidth={2}
              >
                {pieData.map((a) => (
                  <Cell key={a.name} fill={getActivityColor(a.name)} />
                ))}
              </Pie>
              <Legend
                iconType="square"
                iconSize={10}
                formatter={(v) => <span style={{ color: "var(--nb-ink)", fontSize: 11, fontWeight: 700 }}>{v}</span>}
              />
              <Tooltip
                formatter={(v) => [`${v} windows`, "Count"]}
                contentStyle={{
                  background: "#FFE600",
                  color: "#09090B",
                  border: "2.5px solid #09090B",
                  boxShadow: "3px 3px 0px #09090B",
                  fontSize: 12,
                  fontWeight: 700,
                }}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1.1rem" }}>
          <SensorImpBar values={stats.avgSensorImp} title="Global Sensor Importance (Gini MDI)" />
          <div className="insight">
            <strong>PHYSICS &amp; XAI INSIGHT: </strong>
            Accelerometer Resultant (Acc Res) contributes{" "}
            <strong className="mono">{((stats.avgSensorImp[3] ?? 0) * 100).toFixed(1)}%</strong> of total
            ensemble split importance, confirming rotation-invariant intensity is the primary driver in HAR.
          </div>
          <div className="grid-3">
            {[
              { label: "Subjects", v: stats.totalSubjects, bg: "#FFE600" },
              { label: "Windows", v: formatNumber(stats.totalFrames), bg: "#A3E635" },
              { label: "Mean Conf", v: `${(avgConf * 100).toFixed(1)}%`, bg: "#22D3EE" },
            ].map((s) => (
              <div
                key={s.label}
                style={{
                  textAlign: "center",
                  padding: "0.75rem",
                  background: s.bg,
                  color: "#09090B",
                  border: "2.5px solid var(--nb-border-color)",
                  boxShadow: "3px 3px 0px var(--nb-shadow-color)",
                }}
              >
                <div className="mono" style={{ fontSize: "1.45rem", fontWeight: 900 }}>
                  {s.v}
                </div>
                <div style={{ fontSize: "0.68rem", fontWeight: 800, textTransform: "uppercase", marginTop: 2 }}>
                  {s.label}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Row 3: Subject Leaderboard */}
      <div className="card">
        <div className="card-title">
          <span>Subject Telemetry Directory ({filteredSubjects.length} / {stats.subjectSummaries?.length ?? 0})</span>
          <span className="mono" style={{ fontSize: "0.72rem" }}>CLICK ANY ROW TO INSPECT</span>
        </div>
        <div className="nb-table-wrap" style={{ maxHeight: 360 }}>
          <table className="nb-table">
            <thead>
              <tr>
                <th>Subject ID</th>
                <th>Inference Windows</th>
                <th>Dominant Activity</th>
                <th>Mean ML Confidence</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filteredSubjects.map((s) => (
                <tr key={s.id} style={{ cursor: "pointer" }} onClick={() => onSelectSubject(s.id)}>
                  <td className="mono" style={{ fontWeight: 800 }}>SUB_{s.id}</td>
                  <td className="mono">{s.totalFrames.toLocaleString()}</td>
                  <td>
                    <ActivityBadge activity={s.topActivity} size="sm" />
                  </td>
                  <td className="mono" style={{ fontWeight: 800 }}>
                    {(s.avgConf * 100).toFixed(1)}%
                  </td>
                  <td>
                    <button
                      className="nb-btn nb-btn-cyan"
                      style={{ padding: "0.28rem 0.6rem", fontSize: "0.7rem" }}
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectSubject(s.id);
                      }}
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
