"use client";
import { useEffect, useState } from "react";
import { Monitor, Moon, Sun } from "lucide-react";

export type ThemePref = "system" | "light" | "dark";

function applyTheme(pref: ThemePref) {
  const isDark =
    pref === "dark" ||
    (pref === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
  document.documentElement.setAttribute("data-theme-pref", pref);
}

export default function ThemeToggle() {
  const [pref, setPref] = useState<ThemePref>("system");

  useEffect(() => {
    const saved = (localStorage.getItem("gesturai-theme") as ThemePref | null) || "system";
    setPref(saved);
    applyTheme(saved);

    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onSystemChange = () => {
      const current = (localStorage.getItem("gesturai-theme") as ThemePref | null) || "system";
      if (current === "system") applyTheme("system");
    };
    mq.addEventListener("change", onSystemChange);
    return () => mq.removeEventListener("change", onSystemChange);
  }, []);

  const handleSelect = (next: ThemePref) => {
    setPref(next);
    localStorage.setItem("gesturai-theme", next);
    applyTheme(next);
  };

  return (
    <div className="theme-switch" role="group" aria-label="Color theme selector">
      <button
        type="button"
        className={`theme-switch-btn ${pref === "system" ? "active" : ""}`}
        onClick={() => handleSelect("system")}
        title="System Default Theme"
      >
        <Monitor size={13} strokeWidth={2.6} />
        <span>SYS</span>
      </button>
      <button
        type="button"
        className={`theme-switch-btn ${pref === "light" ? "active" : ""}`}
        onClick={() => handleSelect("light")}
        title="Light Mode"
      >
        <Sun size={13} strokeWidth={2.6} />
        <span>LIGHT</span>
      </button>
      <button
        type="button"
        className={`theme-switch-btn ${pref === "dark" ? "active" : ""}`}
        onClick={() => handleSelect("dark")}
        title="Dark Mode"
      >
        <Moon size={13} strokeWidth={2.6} />
        <span>DARK</span>
      </button>
    </div>
  );
}
