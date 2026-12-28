import React, { useEffect, useState } from "react";
import { api, subscribeEvents } from "./api";
import { CollectView } from "./components/CollectView";
import { CredentialsView } from "./components/CredentialsView";
import { DashboardView } from "./components/DashboardView";
import { DisclaimerModal } from "./components/DisclaimerModal";
import { JobsView } from "./components/JobsView";
import { LibraryView } from "./components/LibraryView";
import { ModelsEnvView } from "./components/ModelsEnvView";
import { PipelineView } from "./components/PipelineView";
import { ProvidersView } from "./components/ProvidersView";
import { SandboxView } from "./components/SandboxView";
import { SettingsView } from "./components/SettingsView";
import { WatermarkView } from "./components/WatermarkView";
import { Lang, useI18n } from "./i18n";
import { ACCENTS, ThemeMode, useTheme } from "./theme";

type Tab = "dashboard" | "collect" | "jobs" | "library" | "watermark" | "pipeline" | "sandbox" | "credentials" | "settings" | "models" | "providers";
const DISC_STORAGE_KEY = "curator.disclaimer_accepted_v1";

export const App: React.FC = () => {
  const { t, lang, setLang } = useI18n();
  const { mode, accent, setMode, setAccent } = useTheme();

  const [tab, setTab] = useState<Tab>("dashboard");
  const [collectMode, setCollectMode] = useState<"social" | "booru">("social");
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [health, setHealth] = useState<any | null>(null);
  const [alerts, setAlerts] = useState<any[]>([]);
  const [refreshTick, setRefreshTick] = useState(0);
  const [showThemeMenu, setShowThemeMenu] = useState(false);
  const [showDisclaimer, setShowDisclaimer] = useState<boolean>(() => {
    return localStorage.getItem(DISC_STORAGE_KEY) !== "1";
  });

  const loadTop = async () => {
    const [h, a, s] = await Promise.all([
      api("/api/health"),
      api("/api/alerts"),
      api("/api/settings"),
    ]);
    setHealth(h);
    setAlerts(a.alerts || []);
    if (s?.disclaimer?.accepted && localStorage.getItem(DISC_STORAGE_KEY) === "1") {
      setShowDisclaimer(false);
    } else if (!s?.disclaimer?.accepted && localStorage.getItem(DISC_STORAGE_KEY) !== "1") {
      setShowDisclaimer(true);
    }
  };

  useEffect(() => {
    loadTop().catch(() => {});
    const unsub = subscribeEvents((ev) => {
      if (["job", "job_log", "alert", "alert_resolved", "platforms", "assets_ingested", "tools", "prefly"].includes(ev)) {
        setRefreshTick((n) => n + 1);
        loadTop().catch(() => {});
      }
    });
    return unsub;
  }, []);

  const acceptDisclaimer = async () => {
    localStorage.setItem(DISC_STORAGE_KEY, "1");
    setShowDisclaimer(false);
    try {
      await api("/api/settings", {
        method: "PATCH",
        body: JSON.stringify({
          disclaimer: { accepted: true, accepted_at: new Date().toISOString() },
        }),
      });
    } catch {
      // persisted in localStorage
    }
  };

  const resolveAlert = async (id: number) => {
    await api(`/api/alerts/${id}/resolve`, { method: "POST" });
    loadTop();
  };

  return (
    <div className="app-shell" onClick={() => showThemeMenu && setShowThemeMenu(false)}>
      <DisclaimerModal open={showDisclaimer} onAccept={acceptDisclaimer} />

      {/* Top Header */}
      <header className="topbar">
        <div className="brand" style={{ cursor: "pointer" }} onClick={() => setTab("dashboard")}>
          <div className="brand-logo">C</div>
          <div>
            <div className="brand-title">
              curator <span className="muted" style={{ fontWeight: 400 }}>v{health?.version || "1.0.0"}</span>
            </div>
            <div className="brand-sub">{t("brand_sub")}</div>
          </div>
        </div>

        <div className="top-actions" onClick={(e) => e.stopPropagation()}>
          <select
            className="icon-btn"
            style={{ width: "auto" }}
            value={lang}
            onChange={(e) => setLang(e.target.value as Lang)}
            aria-label="Language"
          >
            <option value="en">EN</option>
            <option value="pt-BR">PT-BR</option>
          </select>

          <button
            className={`icon-btn ${showThemeMenu ? "active" : ""}`}
            onClick={() => setShowThemeMenu((v) => !v)}
            title={t("theme_title")}
          >
            {mode === "light" ? "☀️" : "🎨"}
          </button>

          {showThemeMenu && (
            <div className="theme-popover">
              <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 8 }}>{t("theme_title")}</div>
              <div className="muted" style={{ marginBottom: 4 }}>{t("theme_mode")}</div>
              <div className="seg-pills" style={{ width: "100%", marginBottom: 10 }}>
                {(["dark", "slate", "light"] as ThemeMode[]).map((m) => (
                  <button
                    key={m}
                    className={`seg-pill ${mode === m ? "active" : ""}`}
                    style={{ flex: 1 }}
                    onClick={() => setMode(m)}
                  >
                    {t(`theme_${m}` as any)}
                  </button>
                ))}
              </div>
              <div className="muted">{t("theme_palette")}</div>
              <div className="swatch-row">
                {ACCENTS.map((ac) => (
                  <button
                    key={ac.key}
                    className={`swatch ${accent === ac.key ? "active" : ""}`}
                    style={{ background: ac.hex }}
                    title={ac.label}
                    onClick={() => setAccent(ac.key)}
                  />
                ))}
              </div>
            </div>
          )}

          <button
            className="icon-btn"
            onClick={() => setShowDisclaimer(true)}
            title={t("disc_title")}
          >
            ?
          </button>

          <button
            className={`icon-btn ${tab === "settings" ? "active" : ""}`}
            onClick={() => setTab("settings")}
            title={t("nav_settings")}
          >
            ⚙
          </button>
        </div>
      </header>

      <div className="body-wrap">
        {/* Left Sidebar */}
        <aside className="sidebar">
          <nav className="side-nav">
            <button
              className={`side-item ${tab === "dashboard" ? "active" : ""}`}
              onClick={() => setTab("dashboard")}
            >
              <span className="side-item-left"><span>⊞</span> {t("nav_dashboard")}</span>
            </button>

            <button
              className={`side-item ${tab === "collect" ? "active" : ""}`}
              onClick={() => setTab("collect")}
            >
              <span className="side-item-left"><span>⬇</span> {t("nav_collect")}</span>
            </button>

            <button
              className={`side-item ${tab === "jobs" ? "active" : ""}`}
              onClick={() => setTab("jobs")}
            >
              <span className="side-item-left"><span>☰</span> {t("nav_jobs")}</span>
              {health?.active_jobs > 0 && <span className="side-count">{health.active_jobs}</span>}
            </button>

            <button
              className={`side-item ${tab === "library" ? "active" : ""}`}
              onClick={() => setTab("library")}
            >
              <span className="side-item-left"><span>▦</span> {t("nav_library")}</span>
              {health?.assets > 0 && <span className="side-count">{health.assets}</span>}
            </button>

            <button
              className={`side-item ${tab === "watermark" ? "active" : ""}`}
              onClick={() => setTab("watermark")}
            >
              <span className="side-item-left"><span>🩹</span> {t("nav_watermark")}</span>
            </button>

            <button
              className={`side-item ${tab === "pipeline" ? "active" : ""}`}
              onClick={() => setTab("pipeline")}
            >
              <span className="side-item-left"><span>🔀</span> {t("nav_pipeline")}</span>
            </button>

            <button
              className={`side-item ${tab === "sandbox" ? "active" : ""}`}
              onClick={() => setTab("sandbox")}
            >
              <span className="side-item-left"><span>🧪</span> {t("nav_sandbox")}</span>
            </button>

            <button
              className={`side-item ${tab === "credentials" ? "active" : ""}`}
              onClick={() => setTab("credentials")}
            >
              <span className="side-item-left"><span>🔑</span> {t("nav_credentials")}</span>
            </button>

            <button
              className={`side-item ${tab === "settings" ? "active" : ""}`}
              onClick={() => setTab("settings")}
            >
              <span className="side-item-left"><span>⚙</span> {t("nav_settings")}</span>
            </button>

            <button
              className={`side-item ${tab === "models" ? "active" : ""}`}
              onClick={() => setTab("models")}
            >
              <span className="side-item-left"><span>🧠</span> {t("nav_models_env")}</span>
            </button>

            <button
              className={`side-item ${tab === "providers" ? "active" : ""}`}
              onClick={() => setTab("providers")}
            >
              <span className="side-item-left"><span>☁</span> {t("nav_providers")}</span>
            </button>
          </nav>

          <div className="side-status-box">
            <div style={{ fontWeight: 700, marginBottom: 4 }}>{t("side_sys_status")}</div>
            <div className="muted" style={{ color: "var(--ok)", marginBottom: 8 }}>
              <span className="dot-online" />
              {t("side_operational")}
            </div>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">{t("side_active_tasks")}</span>
              <strong>{health?.active_jobs ?? 0}</strong>
            </div>
          </div>
        </aside>

        {/* Main Content + Bottom Status Bar */}
        <div className="content-column">
          {alerts.length > 0 && (
            <div className="alert-stack">
              {alerts.slice(0, 3).map((al) => (
                <div key={al.id} className={`alert-bar ${al.level}`}>
                  <div>
                    <strong>[{al.platform || al.kind}]</strong> {al.message}
                  </div>
                  <div className="row">
                    {al.platform && (
                      <button onClick={() => setTab("credentials")}>{t("btn_open_cookies")}</button>
                    )}
                    <button onClick={() => resolveAlert(al.id)}>{t("btn_dismiss")}</button>
                  </div>
                </div>
              ))}
            </div>
          )}

          <main className="main-content">
            {tab === "dashboard" && (
              <DashboardView
                refreshTick={refreshTick}
                onNavigate={(nextTab, subMode) => {
                  if (subMode) setCollectMode(subMode);
                  setTab(nextTab);
                }}
                onSelectJob={setSelectedJobId}
                onOpenSettings={() => setTab("settings")}
              />
            )}
            {tab === "collect" && (
              <CollectView
                initialMode={collectMode}
                onJobCreated={(jid) => {
                  setSelectedJobId(jid);
                  setTab("jobs");
                  setRefreshTick((n) => n + 1);
                }}
              />
            )}
            {tab === "jobs" && (
              <JobsView
                selectedJobId={selectedJobId}
                onSelectJob={setSelectedJobId}
                refreshTick={refreshTick}
              />
            )}
            {tab === "library" && <LibraryView refreshTick={refreshTick} />}
            {tab === "watermark" && <WatermarkView />}
            {tab === "pipeline" && <PipelineView />}
            {tab === "sandbox" && <SandboxView />}
            {tab === "credentials" && <CredentialsView />}
            {tab === "settings" && <SettingsView />}
            {tab === "models" && <ModelsEnvView />}
            {tab === "providers" && <ProvidersView />}
          </main>

          <footer className="statusbar">
            <div>Workspace: <code>{health?.library || "./workspace/library"}</code></div>
            <div style={{ color: "var(--ok)" }}>{t("footer_api_ok")} ●</div>
          </footer>
        </div>
      </div>
    </div>
  );
};
