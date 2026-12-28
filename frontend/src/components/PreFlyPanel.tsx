import React, { useEffect, useMemo, useState } from "react";
import { api } from "../api";

const BASE_CATEGORIES = [
  "memes_comics_shitpost",
  "photos_people_irl",
  "photos_animals",
  "charts_infographics_text",
  "screenshots_ui",
  "products_books_packaging",
  "randomobjects",
  "stylized_ai_or_misc_art",
];

interface Props {
  refreshTick: number;
  onQuarantined: () => void;
}

export const PreFlyPanel: React.FC<Props> = ({ refreshTick, onQuarantined }) => {
  const [status, setStatus] = useState<any | null>(null);
  const [selectedModels, setSelectedModels] = useState<string[]>(["siglip384", "dinov2_large"]);
  const [items, setItems] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [filterMode, setFilterMode] = useState<"slop" | "consensus_slop" | "disagree" | "all">("slop");
  const [checkedIds, setCheckedIds] = useState<Set<number>>(new Set());
  const [undoStack, setUndoStack] = useState<Array<{ kind: "selection"; prev: number[] } | { kind: "backend"; label: string }>>([]);
  const [categoryOverrides, setCategoryOverrides] = useState<Record<string, string>>({});
  const [bulkCategory, setBulkCategory] = useState<string>("");
  const [customCategories, setCustomCategories] = useState<string[]>([]);
  const [newCatName, setNewCatName] = useState<string>("");
  const [busyQuarantine, setBusyQuarantine] = useState(false);
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  // Local VLM Dataset Analysis & Train/Tune Lab
  const [showLab, setShowLab] = useState(false);
  const [labStatus, setLabStatus] = useState<any | null>(null);
  const [providers, setProviders] = useState<any[]>([]);
  const [providerId, setProviderId] = useState("");
  const [vlmOverwrite, setVlmOverwrite] = useState(false);
  const [vlmMaxImages, setVlmMaxImages] = useState<number>(0);
  const [vlmSecThreshold, setVlmSecThreshold] = useState<number>(0.55);
  const [trainMode, setTrainMode] = useState<"multiclass" | "multilabel">("multilabel");
  const [trainEpochs, setTrainEpochs] = useState<number>(200);
  const [trainDropout, setTrainDropout] = useState<number>(0.35);
  const [useVlmManifest, setUseVlmManifest] = useState(true);
  const [batchSize, setBatchSize] = useState<number>(64);
  const [batchInitialized, setBatchInitialized] = useState(false);

  const loadStatusAndResults = async () => {
    const [st, res, lab, prov] = await Promise.all([
      api("/api/prefly/status"),
      api(`/api/prefly/results?filter_mode=${encodeURIComponent(filterMode)}&category=${encodeURIComponent(categoryFilter)}&limit=300`),
      api("/api/prefly/lab/status").catch(() => null),
      api("/api/providers").catch(() => ({ providers: [] })),
    ]);
    setStatus(st);
    if (!batchInitialized && st?.default_batch_size) {
      setBatchSize(Number(st.default_batch_size));
      setBatchInitialized(true);
    }
    setItems(res.items || []);
    setTotal(res.total || 0);
    if (lab) setLabStatus(lab);
    const plist: any[] = prov?.providers || [];
    setProviders(plist);
    if (!providerId && plist.length > 0) {
      const pref = plist.find((p) => String(p.model_id || "").includes("inkling")) || plist[0];
      setProviderId(pref.id);
    }
  };

  useEffect(() => {
    loadStatusAndResults().catch(() => {});
  }, [refreshTick, filterMode, categoryFilter]);

  // Poll lightly while running scan, VLM analysis, or training
  const labBusy = labStatus?.vlm?.status === "running" || labStatus?.train?.status === "running";
  useEffect(() => {
    if (status?.status !== "running" && !labBusy) return;
    const id = setInterval(() => {
      loadStatusAndResults().catch(() => {});
    }, 1000);
    return () => clearInterval(id);
  }, [status?.status, labBusy, filterMode, categoryFilter]);

  const startVlmAnalysis = async () => {
    if (!providerId) return;
    setErr("");
    setMsg("");
    try {
      const st = await api("/api/prefly/lab/analyze", {
        method: "POST",
        body: JSON.stringify({
          provider_id: providerId,
          overwrite: vlmOverwrite,
          max_images: Math.max(0, Number(vlmMaxImages) || 0),
          secondary_threshold: Math.max(0.2, Math.min(0.95, Number(vlmSecThreshold) || 0.55)),
          concurrency: 2,
        }),
      });
      setLabStatus(st);
    } catch (e: any) {
      setErr(String(e?.message || e));
    }
  };

  const startTraining = async () => {
    setErr("");
    setMsg("");
    try {
      const st = await api("/api/prefly/lab/train", {
        method: "POST",
        body: JSON.stringify({
          models: selectedModels,
          mode: trainMode,
          epochs: Math.max(40, Math.min(600, Number(trainEpochs) || 200)),
          dropout: Math.max(0, Math.min(0.7, Number(trainDropout) || 0.35)),
          use_vlm_multilabel: useVlmManifest,
          batch_size: Math.max(8, Math.min(512, Number(batchSize) || 64)),
        }),
      });
      setLabStatus(st);
    } catch (e: any) {
      setErr(String(e?.message || e));
    }
  };

  const stopVlmAnalysis = async () => {
    try {
      const st = await api("/api/prefly/lab/analyze/stop", { method: "POST" });
      setLabStatus(st);
    } catch (e: any) {
      setErr(String(e?.message || e));
    }
  };

  const stopTraining = async () => {
    try {
      const st = await api("/api/prefly/lab/train/stop", { method: "POST" });
      setLabStatus(st);
    } catch (e: any) {
      setErr(String(e?.message || e));
    }
  };

  const toggleModel = (id: string) => {
    setSelectedModels((prev) =>
      prev.includes(id) ? prev.filter((m) => m !== id) : [...prev, id]
    );
  };

  const runScan = async () => {
    if (selectedModels.length === 0) {
      setErr("Select at least 1 detection model.");
      return;
    }
    setErr("");
    setMsg("");
    try {
      const st = await api("/api/prefly/run", {
        method: "POST",
        body: JSON.stringify({
          models: selectedModels,
          batch_size: Math.max(8, Math.min(512, Number(batchSize) || 64)),
        }),
      });
      setStatus(st);
    } catch (e: any) {
      setErr(String(e?.message || e));
    }
  };

  const stopScan = async () => {
    try {
      const st = await api("/api/prefly/stop", { method: "POST" });
      setStatus(st);
      setMsg("Pre-Fly scan stopped.");
    } catch (e: any) {
      setErr(String(e?.message || e));
    }
  };

  const pushSelectionUndo = (prev: Set<number>) => {
    setUndoStack((st) => [...st.slice(-29), { kind: "selection", prev: Array.from(prev) }]);
  };

  const toggleItem = (assetId: number) => {
    setCheckedIds((prev) => {
      pushSelectionUndo(prev);
      const next = new Set(prev);
      if (next.has(assetId)) next.delete(assetId);
      else next.add(assetId);
      return next;
    });
  };

  const selectAllVisible = () => {
    pushSelectionUndo(checkedIds);
    setCheckedIds(new Set(items.map((it) => it.asset_id)));
  };

  const clearSelection = () => {
    if (checkedIds.size === 0) return;
    pushSelectionUndo(checkedIds);
    setCheckedIds(new Set());
  };

  const handleUndo = async () => {
    if (undoStack.length === 0) return;
    const top = undoStack[undoStack.length - 1];
    setUndoStack((st) => st.slice(0, -1));
    if (top.kind === "selection") {
      setCheckedIds(new Set(top.prev));
      setMsg(`Selection reverted (${top.prev.length} selected).`);
      return;
    }
    setBusyQuarantine(true);
    setErr("");
    try {
      const res = await api("/api/prefly/undo", { method: "POST" });
      setMsg(res.message || "Last action reverted.");
      await loadStatusAndResults();
      onQuarantined();
    } catch (e: any) {
      setErr(String(e?.message || e));
    } finally {
      setBusyQuarantine(false);
    }
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z" || e.shiftKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if (undoStack.length > 0) {
        e.preventDefault();
        handleUndo().catch(() => {});
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [undoStack, busyQuarantine]);

  const moveSelectedToSandbox = async () => {
    const ids = Array.from(checkedIds);
    if (ids.length === 0) return;
    setBusyQuarantine(true);
    setErr("");
    setMsg("");
    try {
      const overrides: Record<string, string> = {};
      for (const id of ids) {
        const key = String(id);
        if (bulkCategory) {
          overrides[key] = bulkCategory;
        } else if (categoryOverrides[key]) {
          overrides[key] = categoryOverrides[key];
        }
      }
      const res = await api("/api/prefly/quarantine", {
        method: "POST",
        body: JSON.stringify({ asset_ids: ids, category_overrides: overrides }),
      });
      setCheckedIds(new Set());
      setBulkCategory("");
      setUndoStack((st) => [...st.slice(-29), { kind: "backend", label: `Move ${res.moved_count} to Sandbox` }]);
      setMsg(`Moved ${res.moved_count} image(s) out of Library into sandbox/prefly_by_category/<category>/`);
      await loadStatusAndResults();
      onQuarantined();
    } catch (e: any) {
      setErr(String(e?.message || e));
    } finally {
      setBusyQuarantine(false);
    }
  };

  const markAsRealArt = async (idsToRescue: number[]) => {
    if (idsToRescue.length === 0) return;
    setBusyQuarantine(true);
    setErr("");
    setMsg("");
    try {
      const res = await api("/api/prefly/mark-art", {
        method: "POST",
        body: JSON.stringify({ asset_ids: idsToRescue }),
      });
      setCheckedIds((prev) => {
        const next = new Set(prev);
        for (const id of idsToRescue) next.delete(id);
        return next;
      });
      setUndoStack((st) => [...st.slice(-29), { kind: "backend", label: `Not Slop (${res.copied_count})` }]);
      setMsg(
        `Kept ${res.copied_count} image(s) in Library as Real Art and copied hard-case sample(s) to sandbox/prefly_by_category/Realartworks/.`
      );
      await loadStatusAndResults();
    } catch (e: any) {
      setErr(String(e?.message || e));
    } finally {
      setBusyQuarantine(false);
    }
  };

  const addCustomCategory = () => {
    const clean = newCatName.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
    if (!clean) return;
    if (!allCategoryOptions.includes(clean)) {
      setCustomCategories((prev) => [...prev, clean]);
    }
    setBulkCategory(clean);
    setNewCatName("");
  };

  const availModels: any[] = status?.available_models || [];
  const summary = status?.summary || {};
  const byCategoryEntries = useMemo(
    () => Object.entries(summary.by_category || {}) as [string, number][],
    [summary.by_category]
  );
  const allCategoryOptions = useMemo(() => {
    const set = new Set<string>([...BASE_CATEGORIES, ...customCategories]);
    for (const [c] of byCategoryEntries) set.add(c);
    return Array.from(set);
  }, [byCategoryEntries, customCategories]);
  const isRunning = status?.status === "running";
  const pct = status?.total > 0 ? Math.min(100, Math.round((status.processed / status.total) * 100)) : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Pre-Fly Control Card */}
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <div>
            <h3 style={{ margin: 0 }}>Pre-Fly — Automated Slop Triage</h3>
            <div className="muted" style={{ marginTop: 4, fontSize: 12 }}>
              Scan all active images in your Library with 1 or 2 detection models (default: 2 models for ensemble consensus).
              Flagged slop can be removed from the dataset and organized by category inside{" "}
              <code>sandbox/prefly_by_category/</code>.
            </div>
          </div>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <div className="row" style={{ gap: 5 }} title="GPU/CPU batch size for Pre-Fly inference and embedding extraction (8–512)">
              <span className="muted" style={{ fontSize: 12, fontWeight: 600 }}>Batch:</span>
              <input
                type="number"
                min={8}
                max={512}
                step={16}
                value={batchSize}
                disabled={isRunning}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                style={{ width: 68, padding: "4px 7px" }}
              />
              <button
                type="button"
                style={{ padding: "4px 8px", fontSize: 11.5 }}
                disabled={isRunning}
                onClick={async () => {
                  const val = Math.max(8, Math.min(512, Number(batchSize) || 64));
                  setBatchSize(val);
                  await api("/api/settings", {
                    method: "PATCH",
                    body: JSON.stringify({ prefly: { batch_size: val } }),
                  });
                  setMsg(`Saved default Pre-Fly batch size: ${val}`);
                }}
                title="Save as default Batch Size in settings.yaml"
              >
                Save Default
              </button>
            </div>
            <button
              type="button"
              className={showLab ? "primary" : ""}
              onClick={() => setShowLab((v) => !v)}
              title="Automate Local VLM dataset analysis (ranked JSON + .txt) and Train/Tune Multi-Class or Multi-Label models"
            >
              🧪 VLM Dataset Lab & Train/Tune
            </button>
            <button
              className="primary"
              onClick={runScan}
              disabled={isRunning || selectedModels.length === 0}
            >
              {isRunning ? `Scanning... ${pct}%` : `Run Pre-Fly (${selectedModels.length} model${selectedModels.length === 1 ? "" : "s"})`}
            </button>
            {isRunning && (
              <button
                type="button"
                className="danger"
                onClick={stopScan}
                title="Stop running Pre-Fly inference"
              >
                ⏹ Stop
              </button>
            )}
          </div>
        </div>

        {/* Model Selection Checkboxes */}
        <div className="grid-2" style={{ marginTop: 12, gap: 10 }}>
          {availModels.map((m) => {
            const checked = selectedModels.includes(m.id);
            return (
              <label
                key={m.id}
                style={{
                  display: "flex",
                  alignItems: "flex-start",
                  gap: 10,
                  padding: 10,
                  borderRadius: 10,
                  border: `1px solid ${checked ? "var(--accent)" : "var(--border)"}`,
                  background: "var(--bg-soft)",
                  cursor: m.available ? "pointer" : "not-allowed",
                  opacity: m.available ? 1 : 0.55,
                }}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  disabled={!m.available || isRunning}
                  onChange={() => toggleModel(m.id)}
                  style={{ width: "auto", marginTop: 3 }}
                />
                <div style={{ flex: 1 }}>
                  <div className="row" style={{ justifyContent: "space-between", gap: 6 }}>
                    <strong style={{ fontSize: 13 }}>{m.name}</strong>
                    <span className={`pill ${m.available ? "ok" : "err"}`}>
                      {m.available ? `${m.size_mb} MB` : "missing"}
                    </span>
                  </div>
                  <div className="muted" style={{ fontSize: 11, marginTop: 3 }}>{m.description}</div>
                </div>
              </label>
            );
          })}
        </div>

        {/* Live Progress Bar */}
        {isRunning && (
          <div style={{ marginTop: 12 }}>
            <div className="row" style={{ justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
              <span>{status.stage || "Running..."}</span>
              <span>{status.processed} / {status.total} ({pct}%)</span>
            </div>
            <div style={{ height: 8, borderRadius: 99, background: "var(--bg-soft)", overflow: "hidden", border: "1px solid var(--border)" }}>
              <div style={{ width: `${pct}%`, height: "100%", background: "var(--accent)", transition: "width 0.25s ease" }} />
            </div>
          </div>
        )}

        {err && <div style={{ marginTop: 10, color: "var(--err)", fontSize: 12 }}>{err}</div>}
        {msg && <div style={{ marginTop: 10, color: "var(--ok)", fontSize: 12, fontWeight: 600 }}>{msg}</div>}
      </div>

      {/* Collapsible Local VLM Dataset Lab & Train/Tune Panel */}
      {showLab && (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
            <div>
              <h3 style={{ margin: 0 }}>🧪 Local VLM Dataset Analysis & Pre-Fly Train/Tune</h3>
              <div className="muted" style={{ fontSize: 12 }}>
                Dataset: <code>{labStatus?.dataset_root || "sandbox/prefly_by_category"}</code> ({labStatus?.total_images ?? 0} images)
              </div>
            </div>
          </div>

          <div className="grid-2" style={{ gap: 14 }}>
            {/* Left: Automated Local VLM Analysis */}
            <div style={{ background: "var(--bg-soft)", border: "1px solid var(--border)", borderRadius: 10, padding: 12 }}>
              <h4 style={{ margin: "0 0 6px 0" }}>1. Local VLM Ranked Preference Analysis</h4>
              <div className="muted" style={{ fontSize: 11.5, marginBottom: 10 }}>
                Generates a natural-language <code>.txt</code> description (for human review only — not used in scoring) and a ranked preference <code>.json</code> ordering classes from most to least fitting.
              </div>

              <div className="field">
                <label>Configured Provider</label>
                <select value={providerId} onChange={(e) => setProviderId(e.target.value)}>
                  {providers.length === 0 && <option value="">No configured providers found</option>}
                  {providers.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name} ({p.model_id || p.base_url})
                    </option>
                  ))}
                </select>
              </div>

              <div className="row" style={{ gap: 8, marginBottom: 8 }}>
                <div className="field" style={{ flex: 1, marginBottom: 0 }}>
                  <label>Multi-label threshold</label>
                  <input
                    type="number"
                    min={0.2}
                    max={0.95}
                    step={0.05}
                    value={vlmSecThreshold}
                    onChange={(e) => setVlmSecThreshold(Number(e.target.value))}
                  />
                </div>
                <div className="field" style={{ flex: 1, marginBottom: 0 }}>
                  <label>Max images (0 = all)</label>
                  <input
                    type="number"
                    min={0}
                    step={10}
                    value={vlmMaxImages}
                    onChange={(e) => setVlmMaxImages(Number(e.target.value))}
                  />
                </div>
              </div>

              <label className="row" style={{ fontSize: 12, marginBottom: 10, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  style={{ width: "auto" }}
                  checked={vlmOverwrite}
                  onChange={(e) => setVlmOverwrite(e.target.checked)}
                />
                Overwrite existing .txt &amp; ranked .json sidecars
              </label>

              <div className="row" style={{ gap: 8 }}>
                <button
                  className="primary"
                  style={{ flex: 1 }}
                  disabled={!providerId || labStatus?.vlm?.status === "running"}
                  onClick={startVlmAnalysis}
                >
                  {labStatus?.vlm?.status === "running"
                    ? `Analyzing ${labStatus.vlm.processed}/${labStatus.vlm.total}...`
                    : "Run Local VLM Analysis"}
                </button>
                {labStatus?.vlm?.status === "running" && (
                  <button className="danger" onClick={stopVlmAnalysis} title="Stop VLM analysis">
                    ⏹ Stop
                  </button>
                )}
              </div>

              {labStatus?.vlm?.status === "cancelled" && (
                <div className="muted" style={{ fontSize: 11.5, marginTop: 6 }}>{labStatus.vlm.stage}</div>
              )}

              {labStatus?.vlm?.status === "error" && (
                <div style={{ color: "var(--err)", fontSize: 11.5, marginTop: 6 }}>{labStatus.vlm.error}</div>
              )}
              {labStatus?.vlm_report && (
                <div className="muted" style={{ fontSize: 11.5, marginTop: 8 }}>
                  <strong>Last VLM Run ({labStatus.vlm_report.model_id}):</strong>{" "}
                  {labStatus.vlm_report.succeeded}/{labStatus.vlm_report.total} ok ·{" "}
                  Top-1 match: <strong>{labStatus.vlm_report.top1_folder_match_pct}%</strong> ·{" "}
                  Multi-label items: <strong>{labStatus.vlm_report.multi_label_candidates}</strong>
                </div>
              )}
            </div>

            {/* Right: Train & Tune Noise Separation Model */}
            <div style={{ background: "var(--bg-soft)", border: "1px solid var(--border)", borderRadius: 10, padding: 12 }}>
              <h4 style={{ margin: "0 0 6px 0" }}>2. Train &amp; Tune Noise Separation Model</h4>
              <div className="muted" style={{ fontSize: 11.5, marginBottom: 10 }}>
                Runs stratified 50/50 out-of-sample tuning and updates live <code>SigLIP-384</code> / <code>DINOv2-Large</code> checkpoints on 100% of your curated folders.
              </div>

              <div className="field">
                <label>Training Objective</label>
                <select value={trainMode} onChange={(e) => setTrainMode(e.target.value as any)}>
                  <option value="multiclass">Multi-Class (Softmax — 1 winner per image)</option>
                  <option value="multilabel">Multi-Label (Sigmoid — Ranked Preferences &amp; Hybrids)</option>
                </select>
              </div>

              <div className="row" style={{ gap: 8, marginBottom: 8 }}>
                <div className="field" style={{ flex: 1, marginBottom: 0 }}>
                  <label>Epochs</label>
                  <input
                    type="number"
                    min={40}
                    max={600}
                    step={20}
                    value={trainEpochs}
                    onChange={(e) => setTrainEpochs(Number(e.target.value))}
                  />
                </div>
                <div className="field" style={{ flex: 1, marginBottom: 0 }}>
                  <label>MLP Dropout</label>
                  <input
                    type="number"
                    min={0}
                    max={0.7}
                    step={0.05}
                    value={trainDropout}
                    onChange={(e) => setTrainDropout(Number(e.target.value))}
                  />
                </div>
              </div>

              {trainMode === "multilabel" && (
                <label className="row" style={{ fontSize: 12, marginBottom: 10, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    style={{ width: "auto" }}
                    checked={useVlmManifest}
                    onChange={(e) => setUseVlmManifest(e.target.checked)}
                  />
                  Include secondary VLM tags from multilabel_manifest.json
                </label>
              )}

              <div className="row" style={{ gap: 8 }}>
                <button
                  className="primary"
                  style={{ flex: 1 }}
                  disabled={selectedModels.length === 0 || labStatus?.train?.status === "running"}
                  onClick={startTraining}
                >
                  {labStatus?.train?.status === "running"
                    ? labStatus.train.stage || "Training..."
                    : `Train & Tune (${trainMode})`}
                </button>
                {labStatus?.train?.status === "running" && (
                  <button className="danger" onClick={stopTraining} title="Stop training without overwriting live checkpoints">
                    ⏹ Stop
                  </button>
                )}
              </div>

              {labStatus?.train?.status === "cancelled" && (
                <div className="muted" style={{ fontSize: 11.5, marginTop: 6 }}>{labStatus.train.stage}</div>
              )}

              {labStatus?.train?.status === "error" && (
                <div style={{ color: "var(--err)", fontSize: 11.5, marginTop: 6 }}>{labStatus.train.error}</div>
              )}
              {labStatus?.training_report && (
                <div className="muted" style={{ fontSize: 11.5, marginTop: 8 }}>
                  <strong>Last Train ({labStatus.training_report.mode}):</strong>{" "}
                  Top-1 Acc <strong>{labStatus.training_report.top1_accuracy_pct}%</strong> ·{" "}
                  Macro-F1 <strong>{labStatus.training_report.macro_f1_pct}%</strong> ·{" "}
                  Slop Caught <strong>{labStatus.training_report.slop_caught_pct}%</strong> ·{" "}
                  Art Kept <strong>{labStatus.training_report.art_kept_pct}%</strong>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Results & Quarantine Triage */}
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10, marginBottom: 10 }}>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <h3 style={{ margin: 0 }}>Flagged Slop Review ({total})</h3>
            {summary.total_scanned > 0 && (
              <span className="muted" style={{ fontSize: 12 }}>
                Scanned: {summary.total_scanned} · Clean Art: {summary.clean_art} · Flagged Slop: {summary.slop_flagged}
                {summary.disagree > 0 ? ` · Disagreements: ${summary.disagree}` : ""}
              </span>
            )}
          </div>

          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <button onClick={selectAllVisible} disabled={items.length === 0}>
              Select All ({items.length})
            </button>
            <button onClick={clearSelection} disabled={checkedIds.size === 0}>
              Deselect All ({checkedIds.size})
            </button>
            <button
              type="button"
              onClick={() => handleUndo()}
              disabled={undoStack.length === 0 || busyQuarantine}
              title="Revert last selection change or last Move/Not-Slop action (Ctrl+Z)"
            >
              ↶ Undo (Ctrl+Z)
            </button>
            <select
              value={bulkCategory}
              onChange={(e) => setBulkCategory(e.target.value)}
              title="Target folder for all selected images (leave default to use each card's category)"
              style={{ width: "auto", minWidth: 190 }}
            >
              <option value="">Target: Card Category (default)</option>
              {allCategoryOptions.map((c) => (
                <option key={c} value={c}>Override all → {c}</option>
              ))}
            </select>
            <input
              placeholder="+ new category..."
              value={newCatName}
              onChange={(e) => setNewCatName(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && addCustomCategory()}
              style={{ width: 135 }}
            />
            <button type="button" onClick={addCustomCategory} disabled={!newCatName.trim()}>
              + Add
            </button>
            <button
              className="primary"
              onClick={() => markAsRealArt(Array.from(checkedIds))}
              disabled={checkedIds.size === 0 || busyQuarantine}
              title="Keep original in Library and copy to sandbox/prefly_by_category/Realartworks/"
            >
              ✓ Not Slop — Copy to Realartworks ({checkedIds.size})
            </button>
            <button
              className="danger"
              onClick={moveSelectedToSandbox}
              disabled={checkedIds.size === 0 || busyQuarantine}
            >
              {busyQuarantine
                ? "Moving..."
                : `Move ${checkedIds.size} Selected to Sandbox`}
            </button>
          </div>
        </div>

        {/* Mode & Category Filters */}
        <div className="row" style={{ gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
          <div className="seg-pills">
            <button className={`seg-pill ${filterMode === "slop" ? "active" : ""}`} onClick={() => setFilterMode("slop")}>
              All Flagged Slop
            </button>
            <button className={`seg-pill ${filterMode === "consensus_slop" ? "active" : ""}`} onClick={() => setFilterMode("consensus_slop")}>
              Consensus Slop
            </button>
            <button className={`seg-pill ${filterMode === "disagree" ? "active" : ""}`} onClick={() => setFilterMode("disagree")}>
              Disagreements ({summary.disagree || 0})
            </button>
          </div>

          <div className="seg-pills" style={{ flexWrap: "wrap" }}>
            <button
              className={`seg-pill ${categoryFilter === "all" ? "active" : ""}`}
              onClick={() => setCategoryFilter("all")}
            >
              All Categories
            </button>
            {byCategoryEntries.map(([cat, cnt]) => (
              <button
                key={cat}
                className={`seg-pill ${categoryFilter === cat ? "active" : ""}`}
                onClick={() => setCategoryFilter(cat)}
              >
                {cat} ({cnt})
              </button>
            ))}
          </div>
        </div>

        {items.length === 0 ? (
          <div className="muted" style={{ padding: "18px 0" }}>
            {summary.total_scanned > 0
              ? "No images match the current filter."
              : "Click Run Pre-Fly above to scan all downloaded images in your Library."}
          </div>
        ) : (
          <div className="media-grid">
            {items.map((it) => {
              const isChecked = checkedIds.has(it.asset_id);
              return (
                <div
                  key={it.asset_id}
                  className={`media-card ${isChecked ? "selected" : ""}`}
                  onClick={() => toggleItem(it.asset_id)}
                  style={{ cursor: "pointer" }}
                >
                  <div style={{ position: "relative" }}>
                    <img
                      src={`/api/assets/${it.asset_id}/thumb`}
                      alt={it.filename}
                      loading="lazy"
                      style={{ width: "100%", height: 150, objectFit: "cover", display: "block" }}
                    />
                    <input
                      type="checkbox"
                      checked={isChecked}
                      onChange={() => {}}
                      style={{
                        position: "absolute",
                        top: 8,
                        left: 8,
                        width: 18,
                        height: 18,
                        cursor: "pointer",
                      }}
                    />
                    <span
                      className={`pill ${it.agreement === "disagree" ? "warn" : "err"}`}
                      style={{ position: "absolute", top: 8, right: 8, fontSize: 10 }}
                    >
                      {it.agreement === "disagree" ? "disagree" : "slop"}
                    </span>
                  </div>
                  <div style={{ padding: 8, fontSize: 11 }}>
                    <select
                      value={categoryOverrides[String(it.asset_id)] || it.predicted_category}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) => {
                        e.stopPropagation();
                        const val = e.target.value;
                        setCategoryOverrides((prev) => ({ ...prev, [String(it.asset_id)]: val }));
                      }}
                      style={{
                        width: "100%",
                        fontSize: 11,
                        fontWeight: 700,
                        padding: "3px 6px",
                        borderColor: categoryOverrides[String(it.asset_id)] ? "var(--accent)" : undefined,
                      }}
                      title="Change destination category for this image"
                    >
                      {allCategoryOptions.map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>
                    <div className="muted" style={{ marginTop: 4 }}>
                      {it.platform}{it.author ? ` · ${it.author}` : ""}
                    </div>
                    <div className="muted" style={{ marginTop: 2 }}>
                      conf {(it.confidence * 100).toFixed(0)}% · P(art) {(it.p_art * 100).toFixed(0)}%
                    </div>
                    {Array.isArray(it.ranked_categories) && it.ranked_categories.length > 1 && (
                      <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                        {it.is_hybrid && <span className="pill warn" style={{ fontSize: 9.5 }}>hybrid</span>}
                        {it.ranked_categories.slice(0, 3).map((rc: any) => (
                          <span key={rc.category} className="badge" style={{ fontSize: 9.5, padding: "1px 5px" }}>
                            {rc.category.split("_")[0]} {(rc.score * 100).toFixed(0)}%
                          </span>
                        ))}
                      </div>
                    )}
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        markAsRealArt([it.asset_id]);
                      }}
                      disabled={busyQuarantine}
                      style={{ width: "100%", marginTop: 6, fontSize: 11, padding: "4px 6px" }}
                      title="Remove from Slop list, keep in Library, and copy to Realartworks"
                    >
                      ✓ Not Slop (Copy to Realartworks)
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
