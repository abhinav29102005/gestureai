"use client";
import { useEffect, useState, useCallback } from "react";
import Sidebar, { NavTab } from "@/components/Sidebar";
import TopBar from "@/components/TopBar";
import StatCard from "@/components/StatCard";
import GlobalView from "@/components/GlobalView";
import SubjectView from "@/components/SubjectView";
import BenchmarksView from "@/components/BenchmarksView";
import ImprovementsView from "@/components/ImprovementsView";
import { GlobalStats, SubjectData, formatNumber, getActivityColor } from "@/lib/types";

export default function Home() {
  const [subjects, setSubjects] = useState<string[]>([]);
  const [selSub, setSelSub] = useState("");
  const [globalStats, setGlobalStats] = useState<GlobalStats | null>(null);
  const [subjectData, setSubjectData] = useState<SubjectData | null>(null);
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
  const [searchQuery, setSearchQuery] = useState("");
  const [loading, setLoading] = useState(true);
  const [subLoading, setSubLoading] = useState(false);
  const [gLoading, setGLoading] = useState(true);
  const [typed, setTyped] = useState("");

  const TITLE = "GesturAI // ML Analytics Suite";

  useEffect(() => {
    let i = 0;
    const t = setInterval(() => {
      setTyped(TITLE.slice(0, ++i));
      if (i >= TITLE.length) clearInterval(t);
    }, 45);
    return () => clearInterval(t);
  }, []);

  /* Load static manifest.json (no backend) */
  useEffect(() => {
    fetch("/data/results/manifest.json")
      .then((r) => r.json())
      .then((d) => {
        const list: string[] = d.subjects ?? [];
        setSubjects(list);
        if (list.length) setSelSub(list[0]);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  /* Load static global_stats.json (no backend) */
  useEffect(() => {
    fetch("/data/results/global_stats.json")
      .then((r) => r.json())
      .then((d) => {
        setGlobalStats(d);
        setGLoading(false);
      })
      .catch(() => setGLoading(false));
  }, []);

  /* Load static per-subject JSON (no backend) */
  const loadSub = useCallback((id: string) => {
    if (!id) return;
    setSubLoading(true);
    setSubjectData(null);
    fetch(`/data/results/sub_${id}.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((d) => {
        setSubjectData(d);
        setSubLoading(false);
      })
      .catch(() => setSubLoading(false));
  }, []);

  useEffect(() => {
    if (selSub) loadSub(selSub);
  }, [selSub, loadSub]);

  const handleExportCSV = useCallback(() => {
    if (!globalStats) return;
    const rows = [
      ["Activity", "Window_Count", "Avg_Confidence"],
      ...globalStats.activityBreakdown.map((a) => [a.name, String(a.count), a.avgConf.toFixed(4)]),
    ];
    const csv = rows.map((r) => r.join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "gesturai_ml_activity_summary.csv";
    a.click();
    URL.revokeObjectURL(url);
  }, [globalStats]);

  const handleSelectSubject = (id: string) => {
    setSelSub(id);
    setActiveTab("subject");
  };

  return (
    <div className="app-container">
      <Sidebar activeTab={activeTab} onTabChange={setActiveTab} />

      <main className="app-main">
        <TopBar
          typedTitle={typed}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          onExportCSV={handleExportCSV}
        />

        {/* Neo-Brutalist Status Ticker */}
        <div className="nb-ticker">
          <span>● PIPELINE: CLASSICAL ML + STATISTICAL PATTERN RECOGNITION</span>
          <span>● MODEL: RF + HISTGRADIENTBOOSTING ENSEMBLE</span>
          <span>● UNSEEN TEST ACC: 73.01%</span>
          <span>● MACRO SPECIFICITY: 98.41%</span>
          <span>● MODE: STATIC JSON (ZERO BACKEND)</span>
        </div>

        <div className="wrapper">
          {/* Header / Subject Picker Row */}
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "1rem",
            }}
          >
            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.6rem" }}>
              {[
                { label: "ENSEMBLE ACC", value: "73.0%", bg: "#A3E635" },
                { label: "SPECIFICITY", value: "98.4%", bg: "#22D3EE" },
                { label: "DATASET", value: "3.44M+", bg: "#FFE600" },
                { label: "CLASSES", value: "18", bg: "#C084FC" },
              ].map((p) => (
                <div
                  key={p.label}
                  className="badge badge-accent"
                  style={{ background: p.bg, padding: "0.45rem 0.8rem", fontSize: "0.75rem" }}
                >
                  <span>{p.label}:</span>
                  <span className="mono" style={{ fontWeight: 900 }}>{p.value}</span>
                </div>
              ))}
            </div>

            <div className="subject-picker">
              <label htmlFor="sub-select">Subject Context</label>
              <select
                id="sub-select"
                value={selSub}
                disabled={loading}
                onChange={(e) => {
                  setSelSub(e.target.value);
                  setActiveTab("subject");
                }}
              >
                {subjects.map((s) => (
                  <option key={s} value={s}>
                    Subject {s}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* KPI CARDS */}
          {gLoading ? (
            <div className="grid-4">
              {[...Array(4)].map((_, i) => (
                <div key={i} className="shimmer" style={{ height: 125 }} />
              ))}
            </div>
          ) : globalStats ? (
            <div className="grid-4">
              <StatCard
                label="Subjects Analyzed"
                value={String(globalStats.totalSubjects ?? 0)}
                sub="WISDM v2.0 watch dataset"
                accent="yellow"
                tag="SBJ"
              />
              <StatCard
                label="Inference Windows"
                value={formatNumber(globalStats.totalFrames)}
                sub="200-sample sliding windows"
                accent="cyan"
                tag="WIN"
              />
              <StatCard
                label="Ensemble Accuracy"
                value="73.0%"
                sub="Unseen test subjects (18 classes)"
                accent="lime"
                tag="ACC"
              />
              <StatCard
                label="Macro Specificity"
                value="98.4%"
                sub="Sub-1.5ms CPU · Static JSON"
                accent="violet"
                tag="SPC"
              />
            </div>
          ) : null}

          {/* ACTIVITY LEGEND */}
          {globalStats && !gLoading && (
            <div className="legend-strip">
              {(globalStats.activityBreakdown ?? []).map((a) => (
                <span key={a.name} className="badge" style={{ borderLeft: `8px solid ${getActivityColor(a.name)}` }}>
                  <span className="badge-dot" style={{ background: getActivityColor(a.name) }} />
                  {a.name}
                </span>
              ))}
            </div>
          )}

          {/* TAB CONTENT */}
          {activeTab === "overview" && (
            gLoading ? (
              <div className="grid-2">
                {[...Array(4)].map((_, i) => (
                  <div key={i} className="shimmer" style={{ height: 300 }} />
                ))}
              </div>
            ) : globalStats ? (
              <GlobalView
                stats={globalStats}
                searchQuery={searchQuery}
                onSelectSubject={handleSelectSubject}
              />
            ) : null
          )}

          {activeTab === "subject" && (
            subLoading ? (
              <div className="grid-2">
                {[...Array(4)].map((_, i) => (
                  <div key={i} className="shimmer" style={{ height: 220 }} />
                ))}
              </div>
            ) : subjectData ? (
              <SubjectView data={subjectData} />
            ) : (
              <div className="card">
                <div className="card-title">No Subject Data Loaded</div>
                <p style={{ margin: 0, fontWeight: 600 }}>
                  Select a subject from the Subject Context dropdown above.
                </p>
              </div>
            )
          )}

          {activeTab === "benchmarks" && <BenchmarksView />}

          {activeTab === "architecture" && <ImprovementsView />}
        </div>
      </main>
    </div>
  );
}
