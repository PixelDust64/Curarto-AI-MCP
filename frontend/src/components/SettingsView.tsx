import React, { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

export const SettingsView: React.FC = () => {
  const { t } = useI18n();
  const [section, setSection] = useState<"hw" | "scrapers" | "folders">("hw");
  const [hw, setHw] = useState<any | null>(null);
  const [tools, setTools] = useState<any | null>(null);
  const [ws, setWs] = useState<any | null>(null);
  const [settings, setSettings] = useState<any | null>(null);
  const [benchDevice, setBenchDevice] = useState<string | null>(null);
  const [updateBusy, setUpdateBusy] = useState(false);
  const [updatingPkg, setUpdatingPkg] = useState<string | null>(null);
  const [libPath, setLibPath] = useState("");
  const [concCfg, setConcCfg] = useState<any | null>(null);
  const [cpuWorkers, setCpuWorkers] = useState<number>(4);
  const [savedFlag, setSavedFlag] = useState(false);

  const loadAll = async () => {
    const [h, tl, w, s, cc] = await Promise.all([
      api("/api/hardware"),
      api("/api/tools"),
      api("/api/workspace"),
      api("/api/settings"),
      api("/api/concurrency/config").catch(() => null),
    ]);
    setHw(h);
    setTools(tl);
    setWs(w);
    setSettings(s);
    setLibPath(s?.paths?.library || w?.library || "");
    if (cc) {
      setConcCfg(cc);
      setCpuWorkers(Number(cc.cpu_workers || 4));
    }
  };

  useEffect(() => {
    loadAll().catch(() => {});
  }, []);

  const runBench = async (device: string) => {
    setBenchDevice(device);
    try {
      const h = await api(`/api/hardware/benchmark?device=${encodeURIComponent(device)}`, { method: "POST" });
      setHw(h);
    } finally {
      setBenchDevice(null);
    }
  };

  const toggleGpu = async (gpuId: string, currentlyEnabled: boolean) => {
    const curDisabled: string[] = settings?.hardware?.disabled_gpus || [];
    const next = currentlyEnabled
      ? Array.from(new Set([...curDisabled, gpuId]))
      : curDisabled.filter((id) => id !== gpuId);
    await saveSettings({ hardware: { disabled_gpus: next } });
  };

  const toggleCpu = async (allow: boolean) => {
    await saveSettings({ hardware: { allow_cpu_inference: allow } });
  };

  const updateScrapers = async (channel: string, pkg?: string) => {
    setUpdateBusy(true);
    setUpdatingPkg(pkg || "__all__");
    try {
      const qs = new URLSearchParams({ channel });
      if (pkg) qs.set("package", pkg);
      const tl = await api(`/api/tools/update?${qs.toString()}`, { method: "POST" });
      setTools(tl);
    } finally {
      setUpdateBusy(false);
      setUpdatingPkg(null);
    }
  };

  const saveSettings = async (patch: any) => {
    const s = await api("/api/settings", { method: "PATCH", body: JSON.stringify(patch) });
    setSettings(s);
    setSavedFlag(true);
    setTimeout(() => setSavedFlag(false), 1800);
    loadAll();
  };

  const benchmarks: Record<string, any> = hw?.benchmarks || {};
  const allowCpu = Boolean(settings?.hardware?.allow_cpu_inference);

  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 16 }}>
        <h2 style={{ margin: 0 }}>⚙ {t("nav_settings")}</h2>
        <div className="seg-pills" style={{ marginBottom: 0 }}>
          <button className={`seg-pill ${section === "hw" ? "active" : ""}`} onClick={() => setSection("hw")}>
            {t("sys_hw_title")}
          </button>
          <button className={`seg-pill ${section === "scrapers" ? "active" : ""}`} onClick={() => setSection("scrapers")}>
            {t("sys_scrapers_title")}
          </button>
          <button className={`seg-pill ${section === "folders" ? "active" : ""}`} onClick={() => setSection("folders")}>
            {t("sys_ws_folders")}
          </button>
        </div>
      </div>

      {section === "hw" && hw && (
        <div className="card">
          <div className="muted" style={{ marginBottom: 14 }}>
            {hw.system?.os} · {hw.system?.cpu} ({hw.system?.cpu_threads} threads) · RAM {hw.system?.ram_available_gb}/{hw.system?.ram_total_gb} GB {t("sys_free")}
          </div>

          {/* GPUs list with per-GPU visibility toggle & benchmark */}
          {(hw.gpus || []).map((g: any) => {
            const gBench = benchmarks[g.id];
            const isEnabled = g.enabled !== false;
            return (
              <div
                key={g.id}
                className="status-row"
                style={{ marginBottom: 10, opacity: isEnabled ? 1 : 0.6 }}
              >
                <div>
                  <strong>{g.id} — {g.name}</strong>
                  <div className="muted">
                    Driver {g.driver} · {Math.round((g.memory_free_mb || 0) / 1024)} / {Math.round((g.memory_total_mb || 0) / 1024)} GB VRAM
                    · {g.temperature_c}°C · {g.power_w}/{g.power_limit_w} W
                  </div>
                  {gBench && !gBench.error && (
                    <div className="muted" style={{ color: "var(--ok)", marginTop: 3 }}>
                      Benchmark: FP32={gBench.fp32 ?? "n/a"} · FP16={gBench.fp16 ?? "n/a"} · BF16={gBench.bf16 ?? "n/a"} TFLOPS
                      {gBench.best_precision ? ` (${gBench.best_precision})` : ""}
                    </div>
                  )}
                </div>
                <div className="row">
                  <button
                    onClick={() => runBench(g.id)}
                    disabled={benchDevice !== null || !isEnabled}
                  >
                    {benchDevice === g.id ? t("sys_bench_running") : t("sys_bench_btn")}
                  </button>
                  <button
                    className={isEnabled ? "primary" : ""}
                    onClick={() => toggleGpu(g.id, isEnabled)}
                  >
                    {isEnabled ? t("sys_gpu_enabled") : t("sys_gpu_disabled")}
                  </button>
                </div>
              </div>
            );
          })}

          {/* CPU compute row (off by default, benchmarkable) */}
          <div className="status-row" style={{ marginBottom: 14 }}>
            <div>
              <strong>CPU — {hw.system?.cpu}</strong>
              <div className="muted">
                {hw.system?.cpu_threads} threads · RAM {hw.system?.ram_available_gb}/{hw.system?.ram_total_gb} GB {t("sys_free")}
              </div>
              {benchmarks.cpu && !benchmarks.cpu.error && (
                <div className="muted" style={{ color: "var(--ok)", marginTop: 3 }}>
                  Benchmark (CPU): FP32={benchmarks.cpu.fp32 ?? "n/a"} · FP16={benchmarks.cpu.fp16 ?? "n/a"} · BF16={benchmarks.cpu.bf16 ?? "n/a"} TFLOPS
                  {benchmarks.cpu.best_precision ? ` (${benchmarks.cpu.best_precision})` : ""}
                </div>
              )}
            </div>
            <div className="row">
              <button onClick={() => runBench("cpu")} disabled={benchDevice !== null}>
                {benchDevice === "cpu" ? t("sys_bench_running") : t("sys_bench_cpu_btn")}
              </button>
              <label className="row" style={{ cursor: "pointer", fontSize: 12.5 }}>
                <input
                  type="checkbox"
                  style={{ width: "auto" }}
                  checked={allowCpu}
                  onChange={(e) => toggleCpu(e.target.checked)}
                />
                {t("sys_cpu_toggle")}
              </label>
            </div>
          </div>

          <div className="row" style={{ margin: "12px 0" }}>
            <span className={`badge ${hw.torch?.cuda_available ? "ok" : hw.torch?.available ? "warn" : "err"}`}>
              PyTorch: {hw.torch?.available ? `${hw.torch.version} (${hw.torch.cuda_available ? "CUDA" : "CPU"})` : "not installed"}
            </span>
            <span className={`badge ${hw.onnxruntime?.providers?.includes("CUDAExecutionProvider") ? "ok" : hw.onnxruntime?.available ? "warn" : "err"}`}>
              ONNX: {hw.onnxruntime?.available ? `${hw.onnxruntime.version} (${hw.onnxruntime.providers.join(", ")})` : "not installed"}
            </span>
            <span className="badge running">{t("sys_target_precision")}: {hw.plan?.precision}</span>
          </div>

          <div className="muted" style={{ marginBottom: 8 }}>
            <strong>{t("sys_fallback_order")}:</strong> {(hw.plan?.backend_order || []).join(" → ") || t("sys_only_collect")}
          </div>

          {concCfg && (
            <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
              <div style={{ fontWeight: 600, marginBottom: 8 }}>Control Plane &amp; Concurrency</div>
              <div className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
                <div className="field" style={{ width: 150, marginBottom: 0 }}>
                  <label>CPU Workers (min 1)</label>
                  <input
                    type="number"
                    min={1}
                    max={64}
                    value={cpuWorkers}
                    onChange={(e) => setCpuWorkers(Math.max(1, Number(e.target.value) || 1))}
                  />
                </div>
                <button
                  className="primary"
                  onClick={async () => {
                    const updated = await api("/api/concurrency/config", {
                      method: "PATCH",
                      body: JSON.stringify({ cpu_workers: Math.max(1, cpuWorkers) }),
                    });
                    setConcCfg(updated);
                    setSavedFlag(true);
                    setTimeout(() => setSavedFlag(false), 1800);
                  }}
                >
                  Save CPU Workers
                </button>
                <label className="row" style={{ cursor: "pointer", fontSize: 12.5, marginBottom: 6 }}>
                  <input
                    type="checkbox"
                    style={{ width: "auto" }}
                    checked={Boolean(concCfg.gpu_preferred)}
                    onChange={async (e) => {
                      const updated = await api("/api/concurrency/config", {
                        method: "PATCH",
                        body: JSON.stringify({ gpu_preferred: e.target.checked }),
                      });
                      setConcCfg(updated);
                    }}
                  />
                  Prefer GPU when compatible &amp; available
                </label>
                <span className="muted" style={{ fontSize: 12, marginBottom: 6 }}>
                  Internal threads/worker: <strong>{concCfg.effective_internal_threads}</strong> · RAM reserve: <strong>{concCfg.ram_reserve_mb} MB</strong>
                </span>
              </div>
            </div>
          )}

          {(hw.plan?.warnings || []).map((w: string, i: number) => (
            <div key={i} className="alert-bar warning" style={{ marginTop: 8, fontSize: 12.5 }}>{w}</div>
          ))}
        </div>
      )}

      {section === "scrapers" && (
        <div className="card">
          <div className="row" style={{ marginBottom: 14 }}>
            <div className="field">
              <label>{t("sys_policy_label")}</label>
              <select
                value={settings?.tools?.update_policy || "always"}
                onChange={(e) => saveSettings({ tools: { update_policy: e.target.value } })}
              >
                <option value="always">{t("sys_policy_always")}</option>
                <option value="daily">{t("sys_policy_daily")}</option>
                <option value="weekly">{t("sys_policy_weekly")}</option>
                <option value="never">{t("sys_policy_never")}</option>
              </select>
            </div>
            <div className="field">
              <label>{t("sys_channel_label")}</label>
              <select
                value={settings?.tools?.channel || "stable"}
                onChange={(e) => saveSettings({ tools: { channel: e.target.value } })}
              >
                <option value="stable">Stable (PyPI)</option>
                <option value="nightly">Nightly (Codeberg git)</option>
              </select>
            </div>
            <div className="row" style={{ alignSelf: "flex-end", marginBottom: 10 }}>
              <button onClick={() => updateScrapers("stable")} disabled={updateBusy}>{t("sys_upd_stable")}</button>
              <button onClick={() => updateScrapers("nightly")} disabled={updateBusy}>{t("sys_upd_nightly")}</button>
            </div>
          </div>

          <div className="status-list">
            {(tools?.tools || []).map((tl: any) => (
              <div key={tl.name} className="status-row">
                <div>
                  <strong>{tl.name}</strong> ({tl.installed_version || "missing"})
                  <div className="muted">{tl.upstream} · {tl.message || tl.status}</div>
                </div>
                <div className="row" style={{ gap: 8 }}>
                  <span className={`badge ${tl.installed_version ? "ok" : "err"}`}>
                    {tl.checked_at ? tl.checked_at.slice(0, 19) : tl.status}
                  </span>
                  <button
                    style={{ padding: "4px 9px", fontSize: 12 }}
                    disabled={updateBusy}
                    onClick={() => updateScrapers(settings?.tools?.channel || "stable", tl.name)}
                  >
                    {updatingPkg === tl.name ? t("dash_updating") : t("sys_upd_one")}
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {section === "folders" && ws && (
        <div className="card">
          <div className="field" style={{ marginBottom: 16 }}>
            <label>{t("dash_lib_label")}</label>
            <div className="row">
              <input value={libPath} onChange={(e) => setLibPath(e.target.value)} style={{ flex: 1 }} />
              <button className="primary" onClick={() => saveSettings({ paths: { library: libPath } })}>
                {savedFlag ? t("dash_saved_ok") : t("dash_save_btn")}
              </button>
            </div>
          </div>
          <div className="table-wrap" style={{ maxHeight: 460 }}>
            <table>
              <thead>
                <tr><th>Folder</th><th>Purpose</th><th>Path</th></tr>
              </thead>
              <tbody>
                {(ws.folders || []).map((f: any) => (
                  <tr key={f.rel}>
                    <td><code>{f.rel}</code></td>
                    <td>{f.description}</td>
                    <td className="muted">{f.path}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
