import React, { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

function fmtBytes(bytes: number): string {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = bytes;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

export const ModelsEnvView: React.FC = () => {
  const { t } = useI18n();
  const [catalog, setCatalog] = useState<any | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [wfdPath, setWfdPath] = useState<string>("");
  const [savingWfd, setSavingWfd] = useState(false);
  const [installingFsr, setInstallingFsr] = useState(false);
  const [msg, setMsg] = useState<string>("");

  // Add custom model form
  const [showAdd, setShowAdd] = useState(false);
  const [newName, setNewName] = useState("");
  const [newCategory, setNewCategory] = useState("classification");
  const [newRuntime, setNewRuntime] = useState("pytorch");
  const [newSource, setNewSource] = useState("");
  const [newPath, setNewPath] = useState("");
  const [newVram, setNewVram] = useState(2.0);
  const [newDesc, setNewDesc] = useState("");

  const load = async () => {
    const data = await api("/api/models/catalog");
    setCatalog(data);
    setWfdPath(data?.optional_tools?.wfd_path || "");
  };

  useEffect(() => {
    load().catch(() => {});
  }, []);

  const toggleModel = async (m: any) => {
    await api(`/api/models/catalog/${encodeURIComponent(m.id)}`, {
      method: "PATCH",
      body: JSON.stringify({ enabled: !m.enabled }),
    });
    await load();
  };

  const updateModelPath = async (m: any, nextPath: string) => {
    await api(`/api/models/catalog/${encodeURIComponent(m.id)}`, {
      method: "PATCH",
      body: JSON.stringify({ local_path: nextPath }),
    });
    setMsg(`Updated path for ${m.name}`);
    setTimeout(() => setMsg(""), 2500);
    await load();
  };

  const deleteModel = async (m: any) => {
    await api(`/api/models/catalog/${encodeURIComponent(m.id)}`, { method: "DELETE" });
    await load();
  };

  const addCustomModel = async () => {
    if (!newName.trim()) return;
    await api("/api/models/catalog", {
      method: "POST",
      body: JSON.stringify({
        name: newName.trim(),
        category: newCategory,
        runtime: newRuntime.trim() || "pytorch",
        source: newSource.trim() || "local",
        local_path: newPath.trim(),
        vram_gb: Number(newVram) || 0,
        description: newDesc.trim(),
        enabled: true,
      }),
    });
    setNewName("");
    setNewSource("");
    setNewPath("");
    setNewDesc("");
    setShowAdd(false);
    setMsg("Custom model registered.");
    setTimeout(() => setMsg(""), 2500);
    await load();
  };

  const saveWfdPath = async () => {
    setSavingWfd(true);
    try {
      const updated = await api("/api/models/optional-tools", {
        method: "PATCH",
        body: JSON.stringify({ wfd_path: wfdPath }),
      });
      setCatalog(updated);
      setMsg("WFDownloader path saved.");
      setTimeout(() => setMsg(""), 2500);
    } finally {
      setSavingWfd(false);
    }
  };

  const installFsrCli = async () => {
    setInstallingFsr(true);
    setMsg("");
    try {
      const updated = await api("/api/models/fsr/install", { method: "POST" });
      setCatalog(updated);
      setMsg("FidelityFX_CLI.exe downloaded & extracted successfully.");
      setTimeout(() => setMsg(""), 3500);
    } catch (e: any) {
      setMsg(`FSR install error: ${String(e?.message || e)}`);
    } finally {
      setInstallingFsr(false);
    }
  };

  const filteredModels = useMemo(() => {
    const list: any[] = catalog?.models || [];
    if (categoryFilter === "all") return list;
    return list.filter((m) => m.category === categoryFilter);
  }, [catalog, categoryFilter]);

  if (!catalog) {
    return <div className="muted" style={{ padding: 20 }}>Loading models &amp; environments...</div>;
  }

  const mlEnvs = (catalog.environments || []).filter((e: any) => e.group === "ml_runtime");
  const toolEnvs = (catalog.environments || []).filter((e: any) => e.group !== "ml_runtime");
  const wfdEnv = (catalog.environments || []).find((e: any) => e.id === "wfd_optional");

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Header Banner */}
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <div>
            <h2 style={{ margin: 0, fontSize: 18 }}>{t("nav_models_env")}</h2>
            <div className="muted" style={{ marginTop: 4 }}>
              Standalone configuration &amp; inspection registry for local AI models (Classification, Tagging,
              Bounding Box, Segmentation, Embeddings/OCR) and runtimes. Not wired into active pipelines yet.
            </div>
          </div>
          <div className="row" style={{ gap: 8 }}>
            <button onClick={() => load()}>Refresh</button>
            <button className="primary" onClick={() => setShowAdd((v) => !v)}>
              {showAdd ? "Close Form" : "+ Register Model"}
            </button>
          </div>
        </div>
        <div className="muted" style={{ marginTop: 8, fontSize: 12 }}>
          Models directory: <code>{catalog.models_root}</code>
          {msg && <span style={{ marginLeft: 12, color: "var(--ok)", fontWeight: 600 }}>{msg}</span>}
        </div>
      </div>

      {/* Add Custom / Future Model Form */}
      {showAdd && (
        <div className="card">
          <h3>Register Local / Future Model</h3>
          <div className="grid-2" style={{ gap: 10 }}>
            <div>
              <label className="muted">Model Name</label>
              <input
                placeholder="e.g. Custom YOLO Face Detector v2"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
              />
            </div>
            <div>
              <label className="muted">Category</label>
              <select value={newCategory} onChange={(e) => setNewCategory(e.target.value)}>
                {(catalog.categories || []).map((c: any) => (
                  <option key={c.id} value={c.id}>{c.label}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="muted">Runtime / Format</label>
              <input
                placeholder="pytorch / onnxruntime-gpu / ultralytics"
                value={newRuntime}
                onChange={(e) => setNewRuntime(e.target.value)}
              />
            </div>
            <div>
              <label className="muted">Estimated VRAM (GB)</label>
              <input
                type="number"
                step="0.5"
                min="0"
                value={newVram}
                onChange={(e) => setNewVram(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="muted">Source / Hugging Face Repo ID</label>
              <input
                placeholder="e.g. SmilingWolf/wd-swinv2-tagger-v3"
                value={newSource}
                onChange={(e) => setNewSource(e.target.value)}
              />
            </div>
            <div>
              <label className="muted">Local Path (relative to workspace or absolute)</label>
              <input
                placeholder="models/detection/my_model.pt"
                value={newPath}
                onChange={(e) => setNewPath(e.target.value)}
              />
            </div>
          </div>
          <div style={{ marginTop: 10 }}>
            <label className="muted">Description / Notes</label>
            <input
              placeholder="What this model classifies, tags, or detects..."
              value={newDesc}
              onChange={(e) => setNewDesc(e.target.value)}
            />
          </div>
          <div className="row" style={{ marginTop: 12, gap: 8 }}>
            <button className="primary" onClick={addCustomModel} disabled={!newName.trim()}>
              Save Model Entry
            </button>
            <button onClick={() => setShowAdd(false)}>Cancel</button>
          </div>
        </div>
      )}

      {/* Local ML Environments */}
      <div className="card">
        <h3>ML Runtimes &amp; Environments</h3>
        <div className="grid-2" style={{ gap: 10 }}>
          {mlEnvs.map((env: any) => (
            <div
              key={env.id}
              style={{
                border: "1px solid var(--border)",
                borderRadius: 10,
                padding: 12,
                background: "var(--bg-soft)",
              }}
            >
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
                <strong>{env.name}</strong>
                <span className={`pill ${env.installed ? "ok" : "warn"}`}>
                  {env.installed ? (env.version || "ready") : "missing"}
                </span>
              </div>
              <div className="muted" style={{ fontSize: 12 }}>{env.details}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Scrapers & Optional Tools (incl. WFDownloader) */}
      <div className="card">
        <h3>Scraper Runtimes &amp; Optional External Tools</h3>
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {toolEnvs.map((env: any) => (
            <div
              key={env.id}
              style={{
                border: "1px solid var(--border)",
                borderRadius: 10,
                padding: 12,
                background: "var(--bg-soft)",
              }}
            >
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
                <div className="row" style={{ gap: 8 }}>
                  <strong>{env.name}</strong>
                  {env.optional && <span className="pill">optional</span>}
                </div>
                <span className={`pill ${env.installed ? "ok" : ""}`}>
                  {env.installed ? (env.version || "installed") : "not installed"}
                </span>
              </div>
              <div className="muted" style={{ fontSize: 12 }}>{env.details}</div>
              {env.id === "wfd_optional" && (
                <div className="row" style={{ marginTop: 10, gap: 8, flexWrap: "wrap" }}>
                  <input
                    style={{ flex: 1, minWidth: 260 }}
                    placeholder={`Optional path to wfdownloader binary or WFD.jar (default dir: ${wfdEnv?.default_dir})`}
                    value={wfdPath}
                    onChange={(e) => setWfdPath(e.target.value)}
                  />
                  <button onClick={saveWfdPath} disabled={savingWfd}>
                    {savingWfd ? "Saving..." : "Save Path"}
                  </button>
                  <a
                    href={env.download_url}
                    target="_blank"
                    rel="noreferrer"
                    style={{ fontSize: 12, padding: "6px 10px", border: "1px solid var(--border)", borderRadius: 8 }}
                  >
                    Download WFD ↗
                  </a>
                </div>
              )}
              {env.id === "fsr_upscaler" && (
                <div className="row" style={{ marginTop: 10, gap: 8, flexWrap: "wrap" }}>
                  <button className="primary" onClick={installFsrCli} disabled={installingFsr}>
                    {installingFsr
                      ? "Downloading FidelityFX_CLI.exe..."
                      : env.exe_exists
                      ? "↻ Re-download FidelityFX_CLI.exe (v1.0.3)"
                      : "⬇ Download & Install FidelityFX_CLI.exe (v1.0.3)"}
                  </button>
                  {env.download_url && (
                    <a
                      href={env.download_url}
                      target="_blank"
                      rel="noreferrer"
                      style={{ fontSize: 12, padding: "6px 10px", border: "1px solid var(--border)", borderRadius: 8 }}
                    >
                      GitHub Release ↗
                    </a>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Model Catalog */}
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10, marginBottom: 12 }}>
          <h3 style={{ margin: 0 }}>Local Model Catalog ({filteredModels.length})</h3>
          <div className="seg-pills" style={{ flexWrap: "wrap" }}>
            <button
              className={`seg-pill ${categoryFilter === "all" ? "active" : ""}`}
              onClick={() => setCategoryFilter("all")}
            >
              All
            </button>
            {(catalog.categories || []).map((c: any) => (
              <button
                key={c.id}
                className={`seg-pill ${categoryFilter === c.id ? "active" : ""}`}
                onClick={() => setCategoryFilter(c.id)}
              >
                {c.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid-2" style={{ gap: 12 }}>
          {filteredModels.map((m: any) => (
            <div
              key={m.id}
              style={{
                border: "1px solid var(--border)",
                borderRadius: 10,
                padding: 12,
                background: "var(--bg-soft)",
                opacity: m.enabled ? 1 : 0.72,
              }}
            >
              <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                <div>
                  <div style={{ fontWeight: 700 }}>{m.name}</div>
                  <div className="row" style={{ gap: 6, marginTop: 4, flexWrap: "wrap" }}>
                    <span className="pill">{m.category}</span>
                    <span className="pill">{m.runtime}</span>
                    {m.vram_gb > 0 && <span className="pill">~{m.vram_gb} GB VRAM</span>}
                    {m.optional && <span className="pill">optional</span>}
                  </div>
                </div>
                <span className={`pill ${m.exists_on_disk ? "ok" : "warn"}`}>
                  {m.exists_on_disk ? `on disk (${fmtBytes(m.size_bytes)})` : "not downloaded"}
                </span>
              </div>

              {m.description && (
                <div className="muted" style={{ fontSize: 12, marginTop: 8 }}>{m.description}</div>
              )}

              <div className="muted" style={{ fontSize: 11, marginTop: 8 }}>
                Source: <code>{m.source}</code>
              </div>

              <div className="row" style={{ marginTop: 8, gap: 6 }}>
                <input
                  style={{ flex: 1, fontSize: 12 }}
                  defaultValue={m.local_path}
                  onBlur={(e) => {
                    if (e.target.value !== m.local_path) {
                      updateModelPath(m, e.target.value);
                    }
                  }}
                  title="Local path relative to workspace or absolute path"
                />
                <button onClick={() => toggleModel(m)}>
                  {m.enabled ? "Disable" : "Enable"}
                </button>
                {!m.builtin && (
                  <button className="danger" onClick={() => deleteModel(m)}>
                    Delete
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
