import React, { createContext, useContext, useEffect, useState } from "react";

export type ThemeMode = "dark" | "slate" | "light";
export type AccentKey = "ocean" | "emerald" | "violet" | "amber" | "rose";

export const ACCENTS: { key: AccentKey; label: string; hex: string }[] = [
  { key: "ocean", label: "Ocean", hex: "#2584ff" },
  { key: "emerald", label: "Emerald", hex: "#10b981" },
  { key: "violet", label: "Violet", hex: "#8b5cf6" },
  { key: "amber", label: "Amber", hex: "#f59e0b" },
  { key: "rose", label: "Rose", hex: "#f43f5e" },
];

interface ThemeCtx {
  mode: ThemeMode;
  accent: AccentKey;
  setMode: (m: ThemeMode) => void;
  setAccent: (a: AccentKey) => void;
}

const ThemeContext = createContext<ThemeCtx>({
  mode: "dark",
  accent: "ocean",
  setMode: () => {},
  setAccent: () => {},
});

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [mode, setMode] = useState<ThemeMode>(() => {
    const s = localStorage.getItem("curator.theme_mode");
    return s === "light" || s === "slate" ? s : "dark";
  });
  const [accent, setAccent] = useState<AccentKey>(() => {
    const s = localStorage.getItem("curator.theme_accent") as AccentKey;
    return ACCENTS.some((a) => a.key === s) ? s : "ocean";
  });

  useEffect(() => {
    document.documentElement.dataset.mode = mode;
    document.documentElement.style.colorScheme = mode === "light" ? "light" : "dark";
    localStorage.setItem("curator.theme_mode", mode);
  }, [mode]);

  useEffect(() => {
    document.documentElement.dataset.accent = accent;
    localStorage.setItem("curator.theme_accent", accent);
  }, [accent]);

  return (
    <ThemeContext.Provider value={{ mode, accent, setMode, setAccent }}>
      {children}
    </ThemeContext.Provider>
  );
};

export const useTheme = () => useContext(ThemeContext);
