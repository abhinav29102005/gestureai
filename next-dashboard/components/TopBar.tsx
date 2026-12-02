"use client";
import { Search, Download, WifiOff } from "lucide-react";
import ThemeToggle from "./ThemeToggle";

interface TopBarProps {
  typedTitle: string;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onExportCSV: () => void;
}

export default function TopBar({
  typedTitle,
  searchQuery,
  onSearchChange,
  onExportCSV,
}: TopBarProps) {
  return (
    <header className="app-topbar">
      <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
        <h1 className="page-title">
          {typedTitle}
          <span className="cursor" />
        </h1>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
        <div className="search-box">
          <Search size={16} strokeWidth={2.5} />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Filter subject ID (e.g. 1600) or activity..."
          />
          <kbd className="search-kbd">/</kbd>
        </div>

        <ThemeToggle />

        <span
          className="badge badge-accent"
          style={{ background: "#A3E635", padding: "0.42rem 0.75rem", fontSize: "0.72rem" }}
          title="All data served statically from JSON — no backend server required"
        >
          <WifiOff size={14} strokeWidth={2.5} />
          ZERO-BACKEND
        </span>

        <button className="nb-btn" onClick={onExportCSV}>
          <Download size={15} strokeWidth={2.8} />
          <span>Export CSV</span>
        </button>
      </div>
    </header>
  );
}
