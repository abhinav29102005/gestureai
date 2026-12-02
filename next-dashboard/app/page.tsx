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
import { ChevronLeft, ChevronRight } from "lucide-react";

const PAGE_META: Record<NavTab, { tag: string; title: string; subtitle: string; bg: string }> = {
  overview: {
    tag: "PAGE 01",
    title: "Global Overview",
    subtitle: "Population-wide activity distribution, confidence radar, and 51-subject telemetry directory.",
    bg: "#FFE600",
  },
  subject: {
    tag: "PAGE 02",
    title: "Subject & Live Stream",
    subtitle: "Per-subject 8-axis sensor waveform playback, confidence timeline, and kinetic energy envelope.",
    bg: "#22D3EE",
  },
  benchmarks: {
    tag: "PAGE 03",
    title: "ML Benchmarks & Rules",
    subtitle: "9-classifier evaluation, polynomial regression (L1/L2), clustering (Ward + DBSCAN), and Apriori rules.",
    bg: "#A3E635",
  },
  architecture: {
    tag: "PAGE 04",
    title: "Pipeline & Theory",
    subtitle: "End-to-end Classical ML & Statistical Pattern Recognition methodology and syllabus alignment.",
    bg: "#C084FC",
  },
};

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

  const stepSubject = (delta: number) => {
    if (!subjects.length) return;
    const idx = subjects.indexOf(selSub);
    const nextIdx = (idx + delta + subjects.length) % subjects.length;
    setSelSub(subjects[nextIdx]);
  };

  const meta = PAGE_META[activeTab];

  return (
    <div className="app-container">
      <Sidebar activeTab={activeTab} onTabChange={setActiveTab} />

      <main className="app-main">
        <TopBar
          pageTag={meta.tag}
          pageTitle={meta.title}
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
          {/* Page-Specific Hero Banner */}
          <div
            className="card"
            style={{
              background: meta.bg,
              color: "#09090B",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "1rem",
              padding: "1.1rem 1.35rem",
            }}
          >
            <div>
              <div className="mono" style={{ fontSize: "0.72rem", fontWeight: 800 }}>
                {meta.tag} // GESTURAI ML SUITE
              </div>
              <div style={{ fontSize: "1.55rem", fontWeight: 900, lineHeight: 1.15, marginTop: 2 }}>
                {meta.title}
              </div>
              <div style={{ fontSize: "0.85rem", fontWeight: 600, marginTop: 4 }}>
                {meta.subtitle}
              </div>
            </div>

            {activeTab === "subject" && (
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <button
                  className="nb-btn nb-btn-white"
                  style={{ padding: "0.45rem 0.65rem" }}
                  onClick={() => stepSubject(-1)}
                  title="Previous Subject"
                >
                  <ChevronLeft size={16} />
                </button>
                <div className="subject-picker" style={{ background: "#FFFFFF" }}>
                  <label htmlFor="sub-select">Subject</label>
                  <select
                    id="sub-select"
                    value={selSub}
                    disabled={loading}
                    onChange={(e) => setSelSub(e.target.value)}
                  >
                    {subjects.map((s) => (
                      <option key={s} value={s}>
                        SUB_{s}
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  className="nb-btn nb-btn-white"
                  style={{ padding: "0.45rem 0.65rem" }}
                  onClick={() => stepSubject(1)}
                  title="Next Subject"
                >
                  <ChevronRight size={16} />
                </button>
              </div>
            )}

            {activeTab === "overview" && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
                <span className="badge badge-accent" style={{ background: "#FFFFFF" }}>3.44M+ RECORDS</span>
                <span className="badge badge-accent" style={{ background: "#A3E635" }}>18 CLASSES</span>
                <span className="badge badge-accent" style={{ background: "#22D3EE" }}>51 SUBJECTS</span>
              </div>
            )}
          </div>

          {/* PAGE 01: OVERVIEW */}
          {activeTab === "overview" && (
            <>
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

              {globalStats && !gLoading && (
                <div className="legend-strip">
                  {(globalStats.activityBreakdown ?? []).map((a) => (
                    <span
                      key={a.name}
                      className="badge"
                      style={{ borderLeft: `8px solid ${getActivityColor(a.name)}` }}
                    >
                      <span className="badge-dot" style={{ background: getActivityColor(a.name) }} />
                      {a.name}
                    </span>
                  ))}
                </div>
              )}

              {gLoading ? (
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
              ) : null}
            </>
          )}

          {/* PAGE 02: SUBJECT & LIVE STREAM */}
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
                  Select a subject from the Subject selector above.
                </p>
              </div>
            )
          )}

          {/* PAGE 03: ML BENCHMARKS & RULES */}
          {activeTab === "benchmarks" && <BenchmarksView />}

          {/* PAGE 04: PIPELINE & THEORY */}
          {activeTab === "architecture" && <ImprovementsView />}
        </div>
      </main>
    </div>
  );
}
