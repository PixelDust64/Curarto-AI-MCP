import React, { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

interface CandidateItem {
  id: number;
  name: string;
  platform: string;
  author: string;
  width: number;
  height: number;
  min_side: number;
  pct_below_target: number;
  target_width: number;
  target_height: number;
  scale_factor: number;
  orig_url: string;
  thumb_url: string;
}

export const SandboxView: React.FC = () => {
  const { lang } = useI18n();
  const isPt = lang === "pt-BR";

  const [target, setTarget] = useState(768);
  const [tolerancePct, setTolerancePct] = useState(10);
  const [limit, setLimit] = useState(24);
  const [engine, setEngine] = useState("fsr-cas-cpu");
  const [sharpness, setSharpness] = useState(0.85);
  const [colorBoost, setColorBoost] = useState(false);

  const [data, setData] = useState<{ target: number; total: number; min_px: number; items: CandidateItem[]; engines: any[] } | null>(null);
  const [previews, setPreviews] = useState<Record<number, any>>({});
  const [busyId, setBusyId] = useState<number | null>(null);
  const [busyBatch, setBusyBatch] = useState(false);
  const [activeCompare, setActiveCompare] = useState<number | null>(null);
  const [viewMode, setViewMode] = useState<"side" | "slider">("side");
  const [sliderPos, setSliderPos] = useState(50);
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  const loadCandidates = async () => {
    setErr("");
    try {
      const res = await api(
        `/api/sandbox/near-target-upscale?target=${target}&tolerance_pct=${tolerancePct}&limit=${limit}`
      );
      setData(res);
    } catch (e: any) {
      setErr(String(e?.message || e));
    }
  };

  useEffect(() => {
    loadCandidates();
  }, [target, tolerancePct, limit]);

  const runPreview = async (item: CandidateItem) => {
    setBusyId(item.id);
    setErr("");
    setMsg("");
    try {
      const res = await api("/api/sandbox/near-target-upscale/preview", {
        method: "POST",
        body: JSON.stringify({
          asset_id: item.id,
          target,
          engine,
          sharpness,
          color_boost: colorBoost,
        }),
      });
      setPreviews((prev) => ({ ...prev, [item.id]: { ...res, _ts: Date.now() } }));
      setActiveCompare(item.id);
      setMsg(
        isPt
          ? `Upscale concluído em ${res.latency_ms} ms (${res.orig_size.join("×")} → ${res.new_size.join("×")} via ${res.engine}).`
          : `Upscale completed in ${res.latency_ms} ms (${res.orig_size.join("×")} → ${res.new_size.join("×")} via ${res.engine}).`
      );
    } catch (e: any) {
      setErr(String(e?.message || e));
    } finally {
      setBusyId(null);
    }
  };

  const runBatchPreview = async () => {
    const sample = (data?.items || []).slice(0, 6);
    if (sample.length === 0) return;
    setBusyBatch(true);
    setErr("");
    setMsg("");
    let okCount = 0;
    try {
      for (const it of sample) {
        try {
          const res = await api("/api/sandbox/near-target-upscale/preview", {
            method: "POST",
            body: JSON.stringify({
              asset_id: it.id,
              target,
              engine,
              sharpness,
              color_boost: colorBoost,
            }),
          });
          setPreviews((prev) => ({ ...prev, [it.id]: { ...res, _ts: Date.now() } }));
          okCount += 1;
          if (!activeCompare) setActiveCompare(it.id);
        } catch (inner: any) {
          setErr(String(inner?.message || inner));
          break;
        }
      }
      if (okCount > 0) {
        setMsg(
          isPt
            ? `Gerados ${okCount} preview(s) antes/depois via ${engine}. Nenhum original foi alterado.`
            : `Generated ${okCount} before/after preview(s) via ${engine}. No original files modified.`
        );
      }
    } finally {
      setBusyBatch(false);
    }
  };

  const activeItem = (data?.items || []).find((it) => it.id === activeCompare) || null;
  const activePrev = activeCompare ? previews[activeCompare] : null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <div>
            <h3 style={{ margin: 0 }}>
              🧪 {isPt ? "Sandbox — Experimentos Visuais Sob Demanda" : "Sandbox — On-Demand Visual Experiments"}
            </h3>
            <p className="muted" style={{ margin: "4px 0 0 0", fontSize: 12.5 }}>
              {isPt
                ? "Experimento atual: imagens ativas até 10% abaixo de 768×768 (lado mínimo entre 691px e 767px) para comparar antes e depois do upscale (alvo ≥ 768px no menor lado)."
                : "Current experiment: active images up to 10% below 768×768 (min side between 691px and 767px) to compare before/after upscaling to at least 768px on the shortest edge."}
            </p>
          </div>
          <div className="seg-pills">
            <button className={`seg-pill ${viewMode === "side" ? "active" : ""}`} onClick={() => setViewMode("side")}>
              {isPt ? "Lado a Lado" : "Side-by-Side"}
            </button>
            <button className={`seg-pill ${viewMode === "slider" ? "active" : ""}`} onClick={() => setViewMode("slider")}>
              {isPt ? "Divisor" : "Split Slider"}
            </button>
          </div>
        </div>

        <div className="row" style={{ gap: 10, marginTop: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
          <div className="field" style={{ width: 110 }}>
            <label>{isPt ? "Alvo (px)" : "Target (px)"}</label>
            <input type="number" min={128} max={4096} value={target} onChange={(e) => setTarget(Number(e.target.value) || 768)} />
          </div>
          <div className="field" style={{ width: 110 }}>
            <label>{isPt ? "Tolerância (%)" : "Tolerance (%)"}</label>
            <input
              type="number"
              min={1}
              max={50}
              value={tolerancePct}
              onChange={(e) => setTolerancePct(Number(e.target.value) || 10)}
            />
          </div>
          <div className="field" style={{ width: 95 }}>
            <label>{isPt ? "Exibir" : "Show"}</label>
            <input type="number" min={6} max={120} value={limit} onChange={(e) => setLimit(Number(e.target.value) || 24)} />
          </div>
          <div className="field" style={{ minWidth: 260, flex: 1 }}>
            <label>{isPt ? "Engine de Upscale" : "Upscale Engine"}</label>
            <select value={engine} onChange={(e) => setEngine(e.target.value)}>
              {(data?.engines || []).map((eng: any) => (
                <option key={eng.id} value={eng.id}>
                  {eng.name}{" "}
                  {eng.ready
                    ? ""
                    : eng.id === "fsr-vulkan-placebo"
                    ? "(auto-fallback: fsr-cas-cpu)"
                    : "(needs Wine/D3D11)"}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ width: 105 }}>
            <label>{isPt ? "Nitidez" : "Sharpness"}</label>
            <input
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={sharpness}
              onChange={(e) => setSharpness(Number(e.target.value))}
            />
          </div>
          <label className="row" style={{ gap: 6, marginBottom: 8, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={colorBoost}
              onChange={(e) => setColorBoost(e.target.checked)}
              style={{ width: "auto" }}
            />
            <span style={{ fontSize: 12.5 }}>{isPt ? "Realce de cor" : "Color boost"}</span>
          </label>
        </div>

        <div className="row" style={{ gap: 8, marginTop: 6, flexWrap: "wrap", alignItems: "center" }}>
          <button className="primary" onClick={runBatchPreview} disabled={busyBatch || !data?.items?.length}>
            {busyBatch
              ? isPt
                ? "Gerando previews..."
                : "Generating previews..."
              : isPt
              ? "▶ Testar Upscale nas 6 Primeiras"
              : "▶ Test Upscale on First 6"}
          </button>
          <button onClick={loadCandidates}>{isPt ? "Recarregar" : "Refresh"}</button>
          {data && (
            <span className="muted" style={{ fontSize: 12.5, marginLeft: "auto" }}>
              {isPt ? "Encontradas:" : "Matched:"} <strong>{data.total}</strong>{" "}
              ({isPt ? "lado mín." : "min side"} {data.min_px}–{data.target - 1}px → {data.target}px+)
            </span>
          )}
        </div>

        {engine === "fsr-1.0" && (
          <div className="muted" style={{ marginTop: 8, fontSize: 12 }}>
            ⚠️{" "}
            {isPt
              ? "No Linux com Wine compilado sem X11/OpenGL (--without-x), o FidelityFX_CLI.exe pode falhar em D3D11CreateDevice. Use 'fsr-cas-cpu' para testar imediatamente o algoritmo AMD CAS + Lanczos4 nativo."
              : "On headless Linux Wine built without X11/OpenGL (--without-x), FidelityFX_CLI.exe may fail on D3D11CreateDevice. Use 'fsr-cas-cpu' for immediate native AMD CAS + Lanczos4 comparison."}
          </div>
        )}
        {msg && <p style={{ color: "var(--ok)", marginTop: 8, marginBottom: 0, fontSize: 12.5 }}>{msg}</p>}
        {err && <p style={{ color: "var(--danger)", marginTop: 8, marginBottom: 0, fontSize: 12.5 }}>{err}</p>}
      </div>

      {/* Active Before / After Comparison Viewer */}
      {activeItem && activePrev && (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
            <div>
              <strong>{activeItem.name}</strong>{" "}
              <span className="muted" style={{ fontSize: 12 }}>
                {activePrev.orig_size.join("×")} → <strong>{activePrev.new_size.join("×")}</strong> ({activePrev.engine} ·{" "}
                {activePrev.latency_ms} ms)
              </span>
            </div>
            {viewMode === "slider" && (
              <div className="row" style={{ gap: 6 }}>
                <span className="muted" style={{ fontSize: 12 }}>{sliderPos}%</span>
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

          {viewMode === "side" ? (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <div>
                <div className="muted" style={{ fontSize: 12, marginBottom: 4 }}>
                  {isPt ? "Antes (Original)" : "Before (Original)"} — {activeItem.width}×{activeItem.height}
                </div>
                <img
                  src={activeItem.orig_url}
                  alt="before"
                  style={{ width: "100%", maxHeight: 580, objectFit: "contain", background: "var(--input-bg)", borderRadius: 8 }}
                />
              </div>
              <div>
                <div className="muted" style={{ fontSize: 12, marginBottom: 4 }}>
                  {isPt ? "Depois (Upscaled)" : "After (Upscaled)"} — {activePrev.new_size.join("×")}
                </div>
                <img
                  src={`${activePrev.upscaled_url}?t=${activePrev._ts}`}
                  alt="after"
                  style={{ width: "100%", maxHeight: 580, objectFit: "contain", background: "var(--input-bg)", borderRadius: 8 }}
                />
              </div>
            </div>
          ) : (
            <div
              style={{
                position: "relative",
                width: "100%",
                maxHeight: 640,
                overflow: "hidden",
                background: "var(--input-bg)",
                borderRadius: 8,
                display: "flex",
                justifyContent: "center",
              }}
            >
              <img
                src={`${activePrev.upscaled_url}?t=${activePrev._ts}`}
                alt="after"
                style={{ maxWidth: "100%", maxHeight: 640, display: "block" }}
              />
              <img
                src={activeItem.orig_url}
                alt="before"
                style={{
                  position: "absolute",
                  top: 0,
                  left: "50%",
                  transform: "translateX(-50%)",
                  maxWidth: "100%",
                  maxHeight: 640,
                  clipPath: `inset(0 ${100 - sliderPos}% 0 0)`,
                  pointerEvents: "none",
                }}
              />
            </div>
          )}
        </div>
      )}

      {/* Candidate Grid */}
      <div className="card">
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(190px, 1fr))", gap: 10 }}>
          {(data?.items || []).map((it) => {
            const hasPrev = Boolean(previews[it.id]);
            const isActive = activeCompare === it.id;
            return (
              <div
                key={it.id}
                style={{
                  border: `1px solid ${isActive ? "var(--accent)" : "var(--border)"}`,
                  borderRadius: 8,
                  padding: 8,
                  background: "var(--input-bg)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <img
                  src={it.thumb_url}
                  alt={it.name}
                  style={{ width: "100%", height: 150, objectFit: "cover", borderRadius: 6, cursor: "pointer" }}
                  onClick={() => (hasPrev ? setActiveCompare(it.id) : runPreview(it))}
                />
                <div style={{ fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  <strong>{it.width}×{it.height}</strong> → {it.target_width}×{it.target_height}
                </div>
                <div className="row" style={{ justifyContent: "space-between", fontSize: 11 }}>
                  <span className="muted">-{it.pct_below_target}%</span>
                  <span className="muted">{it.author || it.platform}</span>
                </div>
                <div className="row" style={{ gap: 4 }}>
                  <button
                    style={{ flex: 1, fontSize: 11.5, padding: "4px 6px" }}
                    disabled={busyId === it.id}
                    onClick={() => runPreview(it)}
                  >
                    {busyId === it.id ? "..." : hasPrev ? (isPt ? "Refazer" : "Re-run") : isPt ? "Testar" : "Upscale"}
                  </button>
                  {hasPrev && (
                    <button
                      className={isActive ? "primary" : ""}
                      style={{ fontSize: 11.5, padding: "4px 8px" }}
                      onClick={() => setActiveCompare(it.id)}
                    >
                      {isPt ? "Ver" : "View"}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
