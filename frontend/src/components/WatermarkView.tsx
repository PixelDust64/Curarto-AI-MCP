import React, { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

interface DirEntry {
  rel_path: string;
  abs_path: string;
  image_count: number;
}

export const WatermarkView: React.FC = () => {
  const { t, lang } = useI18n();
  const isPt = lang === "pt-BR";
  const [dirs, setDirs] = useState<DirEntry[]>([]);
  const [dirFilter, setDirFilter] = useState("");
  const [selectedDirs, setSelectedDirs] = useState<string[]>([]);
  const [author, setAuthor] = useState("");
  const [customPaths, setCustomPaths] = useState("");

  const [sampleCount, setSampleCount] = useState(6);
  const [conf, setConf] = useState(0.15);
  const [pad, setPad] = useState(22);
  const [outputMode, setOutputMode] = useState<"derived_folder" | "in_place_with_backup">("derived_folder");

  const [viewMode, setViewMode] = useState<"side" | "slider">("side");
  const [showBoxes, setShowBoxes] = useState(true);
  const [sliderPos, setSliderPos] = useState(50);

  const [items, setItems] = useState<any[]>([]);
  const [applyStatus, setApplyStatus] = useState<any | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");
  const [bust, setBust] = useState(Date.now());

  const loadInitial = async () => {
    const [dRes, lRes, aRes] = await Promise.all([
      api("/api/watermark/directories").catch(() => ({ directories: [] })),
      api("/api/watermark/list").catch(() => ({ items: [] })),
      api("/api/watermark/apply/status").catch(() => null),
    ]);
    setDirs(dRes.directories || []);
    setItems(lRes.items || []);
    if (aRes) setApplyStatus(aRes);
  };

  useEffect(() => {
    loadInitial();
  }, []);

  useEffect(() => {
    if (applyStatus?.status !== "running") return;
    const id = setInterval(async () => {
      try {
        const st = await api("/api/watermark/apply/status");
        setApplyStatus(st);
        if (st.status !== "running") {
          const lRes = await api("/api/watermark/list");
          setItems(lRes.items || []);
          setBust(Date.now());
          if (st.status === "completed") {
            setMsg(
              `Batch finished: ${st.cleaned_count} cleaned, ${st.skipped_no_wm} without watermark, ${st.errors} error(s). Showing ${
                (lRes.items || []).length
              } QA sample(s) below.`
            );
          } else if (st.status === "error") {
            setErr(st.error || "Batch watermark removal failed.");
          }
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1000);
    return () => clearInterval(id);
  }, [applyStatus?.status]);

  const toggleDir = (absPath: string) => {
    setSelectedDirs((prev) =>
      prev.includes(absPath) ? prev.filter((x) => x !== absPath) : [...prev, absPath]
    );
  };

  const filteredDirs = dirs.filter((d) =>
    !dirFilter.trim() || d.rel_path.toLowerCase().includes(dirFilter.trim().toLowerCase())
  );

  const runPreviewSamples = async () => {
    setBusy(true);
    setErr("");
    setMsg("");
    try {
      const parsedPaths = customPaths
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean);

      const res = await api("/api/watermark/preview", {
        method: "POST",
        body: JSON.stringify({
          directories: selectedDirs.length > 0 ? selectedDirs : null,
          paths: parsedPaths.length > 0 ? parsedPaths : null,
          author: selectedDirs.length === 0 && parsedPaths.length === 0 ? author.trim() || null : null,
          limit: sampleCount,
          conf,
          pad,
        }),
      });
      setItems(res.items || []);
      setBust(Date.now());
      setMsg(`Previewed ${(res.items || []).length} sample(s) (conf=${conf}, pad=${pad}px). No dataset files modified.`);
    } catch (e: any) {
      setErr(String(e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  const applyToDirectories = async () => {
    const manualDirs = customPaths
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    const targets = selectedDirs.length > 0 ? selectedDirs : manualDirs;
    if (targets.length === 0) {
      setErr("Select at least one directory from the list (or enter folder path(s) below).");
      return;
    }
    setBusy(true);
    setErr("");
    setMsg("");
    try {
      const st = await api("/api/watermark/apply", {
        method: "POST",
        body: JSON.stringify({
          directories: targets,
          conf,
          pad,
          output_mode: outputMode,
          sample_count: sampleCount,
          recursive: true,
        }),
      });
      setApplyStatus(st);
      setMsg(`Started watermark removal on ${st.total} image(s) (${outputMode}). QA samples will appear automatically when done.`);
    } catch (e: any) {
      setErr(String(e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  const runningBatch = applyStatus?.status === "running";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <div>
            <h3 style={{ margin: 0 }}>{t("wm_title")}</h3>
            <p className="muted" style={{ margin: "4px 0 0 0", fontSize: 12.5 }}>
              {t("wm_desc")}
            </p>
          </div>
          <div className="seg-pills">
            <button
              className={`seg-pill ${viewMode === "side" ? "active" : ""}`}
              onClick={() => setViewMode("side")}
            >
              {t("wm_side_by_side")}
            </button>
            <button
              className={`seg-pill ${viewMode === "slider" ? "active" : ""}`}
              onClick={() => setViewMode("slider")}
            >
              {t("wm_split_slider")}
            </button>
          </div>
        </div>

        {/* Directory Picker */}
        <div style={{ marginTop: 12 }}>
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 6, gap: 8, flexWrap: "wrap" }}>
            <label style={{ fontWeight: 600, fontSize: 13 }}>
              {t("wm_target_dirs")} ({selectedDirs.length} / {dirs.length})
            </label>
            <div className="row" style={{ gap: 6 }}>
              <input
                value={dirFilter}
                onChange={(e) => setDirFilter(e.target.value)}
                placeholder={isPt ? "Filtrar pastas (ex: Luckyonn, subset_01)..." : "Filter folders (e.g. Luckyonn, subset_01)..."}
                style={{ width: 230, padding: "4px 8px", fontSize: 12.5 }}
              />
              <button
                type="button"
                onClick={() => setSelectedDirs(filteredDirs.map((d) => d.abs_path))}
                disabled={filteredDirs.length === 0}
              >
                {t("wm_select_filtered")}
              </button>
              <button type="button" onClick={() => setSelectedDirs([])} disabled={selectedDirs.length === 0}>
                {t("wm_clear")}
              </button>
            </div>
          </div>
          <div
            style={{
              maxHeight: 190,
              overflowY: "auto",
              border: "1px solid var(--border)",
              borderRadius: 8,
              padding: 8,
              background: "var(--input-bg)",
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))",
              gap: 6,
            }}
          >
            {filteredDirs.length === 0 ? (
              <span className="muted" style={{ fontSize: 12.5 }}>No directories match filter.</span>
            ) : (
              filteredDirs.map((d) => {
                const checked = selectedDirs.includes(d.abs_path);
                return (
                  <label
                    key={d.abs_path}
                    className="row"
                    style={{
                      gap: 8,
                      padding: "4px 8px",
                      borderRadius: 6,
                      cursor: "pointer",
                      background: checked ? "rgba(59,130,246,0.14)" : "transparent",
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleDir(d.abs_path)}
                      style={{ width: "auto" }}
                    />
                    <span style={{ fontSize: 12.5, flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {d.rel_path}
                    </span>
                    <span className="badge">{d.image_count}</span>
                  </label>
                );
              })
            )}
          </div>
        </div>

        {/* Parameters & Output Mode */}
        <div className="row" style={{ gap: 10, marginTop: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
          <div className="field" style={{ minWidth: 230, flex: 1 }}>
            <label>{t("wm_output_mode")}</label>
            <select value={outputMode} onChange={(e) => setOutputMode(e.target.value as any)}>
              <option value="derived_folder">{t("wm_mode_derived")}</option>
              <option value="in_place_with_backup">{t("wm_mode_inplace")}</option>
            </select>
          </div>
          <div className="field" style={{ width: 110 }}>
            <label>{t("wm_qa_samples")}</label>
            <input type="number" min={1} max={30} value={sampleCount} onChange={(e) => setSampleCount(Number(e.target.value))} />
          </div>
          <div className="field" style={{ width: 95 }}>
            <label>Conf</label>
            <input type="number" min={0.05} max={0.95} step={0.05} value={conf} onChange={(e) => setConf(Number(e.target.value))} />
          </div>
          <div className="field" style={{ width: 95 }}>
            <label>Pad (px)</label>
            <input type="number" min={0} max={64} step={2} value={pad} onChange={(e) => setPad(Number(e.target.value))} />
          </div>
          <div className="field" style={{ minWidth: 140 }}>
            <label>{isPt ? "Autor (Fallback)" : "Fallback Author"}</label>
            <input value={author} onChange={(e) => setAuthor(e.target.value)} placeholder={isPt ? "Opcional..." : "Optional..."} />
          </div>
          <label className="row" style={{ gap: 6, marginBottom: 8, cursor: "pointer" }}>
            <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} style={{ width: "auto" }} />
            <span style={{ fontSize: 12.5 }}>{t("wm_show_boxes")}</span>
          </label>
        </div>

        <div className="field" style={{ marginTop: 4 }}>
          <label>{t("wm_custom_paths")}</label>
          <textarea
            rows={2}
            placeholder="/path/to/folder"
            value={customPaths}
            onChange={(e) => setCustomPaths(e.target.value)}
          />
        </div>

        <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 6 }}>
          <button onClick={runPreviewSamples} disabled={busy || runningBatch}>
            {busy ? (isPt ? "Processando..." : "Working...") : t("wm_btn_preview")}
          </button>
          <button className="primary" onClick={applyToDirectories} disabled={busy || runningBatch}>
            {runningBatch
              ? `${isPt ? "Aplicando" : "Applying"} (${applyStatus.processed}/${applyStatus.total})...`
              : t("wm_btn_apply")}
          </button>
          {viewMode === "slider" && (
            <div className="row" style={{ gap: 6, marginLeft: "auto" }}>
              <span className="muted" style={{ fontSize: 12 }}>Split: {sliderPos}%</span>
              <input
                type="range"
                min={0}
                max={100}
                value={sliderPos}
                onChange={(e) => setSliderPos(Number(e.target.value))}
                style={{ width: 160 }}
              />
            </div>
          )}
        </div>

        {applyStatus && applyStatus.status !== "idle" && (
          <div className="row" style={{ gap: 8, marginTop: 10, flexWrap: "wrap" }}>
            <span className={`badge ${applyStatus.status === "completed" ? "ok" : applyStatus.status === "error" ? "err" : ""}`}>
              {applyStatus.status}
            </span>
            <span className="muted" style={{ fontSize: 12.5 }}>
              Processed {applyStatus.processed}/{applyStatus.total} · Detected: {applyStatus.detected_count} · Cleaned:{" "}
              {applyStatus.cleaned_count} · Clean/No-WM: {applyStatus.skipped_no_wm} · Output: <code>{applyStatus.output_root}</code>
            </span>
          </div>
        )}
        {msg && <p className="muted" style={{ marginTop: 8 }}>{msg}</p>}
        {err && <p style={{ color: "var(--danger)", marginTop: 8 }}>{err}</p>}
      </div>

      {items.length === 0 ? (
        <div className="card">
          <p className="muted" style={{ margin: 0 }}>
            {t("wm_empty")}
          </p>
        </div>
      ) : (
        items.map((it) => {
          const beforeUrl = `${showBoxes ? it.boxes_url : it.orig_url}?t=${bust}`;
          const afterUrl = `${it.cleaned_url}?t=${bust}`;
          return (
            <div key={it.key} className="card">
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 10, flexWrap: "wrap", gap: 6 }}>
                <div>
                  <strong>{it.name}</strong>{" "}
                  <span className="muted" style={{ fontSize: 12 }}>
                    ({it.width}×{it.height})
                  </span>
                  {it.cleaned_path && (
                    <div className="muted" style={{ fontSize: 11.5 }}>
                      Saved: <code>{it.cleaned_path}</code>
                    </div>
                  )}
                </div>
                <div className="row" style={{ gap: 6 }}>
                  <span className={`badge ${(it.boxes || []).length > 0 ? "ok" : "warn"}`}>
                    {(it.boxes || []).length} watermark(s) detected
                  </span>
                  {(it.boxes || []).map((b: any, i: number) => (
                    <span key={i} className="badge">
                      {b.conf}
                    </span>
                  ))}
                </div>
              </div>

              {viewMode === "side" ? (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
                  <div>
                    <div className="muted" style={{ fontSize: 12, marginBottom: 4 }}>
                      Before {showBoxes ? "(with detected boxes)" : "(original)"}
                    </div>
                    <img
                      src={beforeUrl}
                      alt="before"
                      style={{ width: "100%", maxHeight: 620, objectFit: "contain", background: "var(--input-bg)", borderRadius: 8 }}
                    />
                  </div>
                  <div>
                    <div className="muted" style={{ fontSize: 12, marginBottom: 4 }}>
                      After (LaMa patch inpaint)
                    </div>
                    <img
                      src={afterUrl}
                      alt="after"
                      style={{ width: "100%", maxHeight: 620, objectFit: "contain", background: "var(--input-bg)", borderRadius: 8 }}
                    />
                  </div>
                </div>
              ) : (
                <div
                  style={{
                    position: "relative",
                    width: "100%",
                    maxHeight: 680,
                    overflow: "hidden",
                    background: "var(--input-bg)",
                    borderRadius: 8,
                    display: "flex",
                    justifyContent: "center",
                  }}
                >
                  <img src={afterUrl} alt="after" style={{ maxWidth: "100%", maxHeight: 680, display: "block" }} />
                  <img
                    src={beforeUrl}
                    alt="before"
                    style={{
                      position: "absolute",
                      top: 0,
                      left: "50%",
                      transform: "translateX(-50%)",
                      maxWidth: "100%",
                      maxHeight: 680,
                      clipPath: `inset(0 ${100 - sliderPos}% 0 0)`,
                      pointerEvents: "none",
                    }}
                  />
                </div>
              )}
            </div>
          );
        })
      )}
    </div>
  );
};
