"use client";
import {
  Activity,
  BarChart3,
  Cpu,
  LayoutDashboard,
  Layers,
  Users,
} from "lucide-react";

export type NavTab = "overview" | "subject" | "benchmarks" | "architecture";

const NAV_ITEMS: { id: NavTab; label: string; icon: React.ComponentType<{ size?: number; strokeWidth?: number }>; tag: string }[] = [
  { id: "overview", label: "Global Overview", icon: LayoutDashboard, tag: "01" },
  { id: "subject", label: "Subject & Live", icon: Users, tag: "02" },
  { id: "benchmarks", label: "ML Benchmarks", icon: BarChart3, tag: "03" },
  { id: "architecture", label: "Pipeline & Theory", icon: Layers, tag: "04" },
];

export default function Sidebar({
  activeTab,
  onTabChange,
}: {
  activeTab: NavTab;
  onTabChange: (id: NavTab) => void;
}) {
  return (
    <aside className="app-sidebar">
      <div className="sidebar-header">
        <div style={{ display: "flex", alignItems: "center", gap: "0.7rem" }}>
          <div
            style={{
              width: 38,
              height: 38,
              background: "#09090B",
              color: "#FFE600",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              border: "2.5px solid #09090B",
              boxShadow: "2px 2px 0px #FFFFFF",
            }}
          >
            <Activity size={22} strokeWidth={3} />
          </div>
          <div>
            <div style={{ fontSize: "1.25rem", fontWeight: 900, letterSpacing: "-0.02em", lineHeight: 1 }}>
              GESTURAI
            </div>
            <div className="mono" style={{ fontSize: "0.65rem", fontWeight: 700, marginTop: 2 }}>
              ML &amp; PATTERN SUITE
            </div>
          </div>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem", marginTop: "0.85rem" }}>
          <span className="badge badge-accent" style={{ background: "#A3E635", fontSize: "0.62rem" }}>
            73.0% ENSEMBLE
          </span>
          <span className="badge badge-accent" style={{ background: "#22D3EE", fontSize: "0.62rem" }}>
            STATIC JSON
          </span>
        </div>
      </div>

      <nav className="sidebar-nav">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              className={`nav-item ${isActive ? "active" : ""}`}
              onClick={() => onTabChange(item.id)}
            >
              <span
                className="mono"
                style={{
                  fontSize: "0.7rem",
                  fontWeight: 800,
                  padding: "0.15rem 0.35rem",
                  background: isActive ? "#09090B" : "#FFE600",
                  color: isActive ? "#FFE600" : "#09090B",
                  border: "2px solid #09090B",
                }}
              >
                {item.tag}
              </span>
              <Icon size={17} strokeWidth={2.6} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div
          style={{
            background: "var(--nb-card)",
            border: "2.5px solid var(--nb-border-color)",
            boxShadow: "3px 3px 0px var(--nb-shadow-color)",
            padding: "0.75rem",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.35rem" }}>
            <Cpu size={15} strokeWidth={2.5} />
            <span className="mono" style={{ fontSize: "0.7rem", fontWeight: 800 }}>
              BACKEND-FREE MODE
            </span>
          </div>
          <div style={{ fontSize: "0.72rem", fontWeight: 600, color: "var(--nb-muted)", lineHeight: 1.35 }}>
            100% static JSON telemetry. Runs directly on Cloudflare Pages edge CDN.
          </div>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "0.4rem 0.25rem",
            fontSize: "0.72rem",
            fontWeight: 700,
          }}
        >
          <span className="mono">WISDM v2.0</span>
          <span className="badge badge-accent" style={{ background: "#FFE600", fontSize: "0.62rem" }}>
            51 SUBJ
          </span>
        </div>
      </div>
    </aside>
  );
}
