import React, { useEffect, useState } from "react";
import { api, ClassifiedItem, ClassifyResult } from "../api";
import { useI18n } from "../i18n";

type DelayPresetKey = "site_default" | "0" | "0.5-1.5" | "0.5-2.0" | "1.0-2.0" | "2.0-5.0" | "custom";

const DELAY_PRESETS: { key: DelayPresetKey; range: [number, number] | null; label?: string }[] = [
  { key: "site_default", range: null },
  { key: "0", range: [0, 0] },
  { key: "0.5-1.5", range: [0.5, 1.5], label: "0.5s – 1.5s" },
  { key: "0.5-2.0", range: [0.5, 2.0], label: "0.5s – 2.0s" },
  { key: "1.0-2.0", range: [1.0, 2.0], label: "1.0s – 2.0s" },
  { key: "2.0-5.0", range: [2.0, 5.0], label: "2.0s – 5.0s" },
  { key: "custom", range: null },
];

function matchDelayPreset(range?: number[]): DelayPresetKey {
  if (!range || range.length !== 2) return "site_default";
  const [a, b] = range;
  if (a === 0 && b === 0) return "0";
  if (a === 0.5 && b === 1.5) return "0.5-1.5";
  if (a === 0.5 && b === 2.0) return "0.5-2.0";
  if (a === 1.0 && b === 2.0) return "1.0-2.0";
  if (a === 2.0 && b === 5.0) return "2.0-5.0";
  return "custom";
}

interface Props {
  initialMode?: "social" | "booru";
  onJobCreated: (jobId: string) => void;
}

export const CollectView: React.FC<Props> = ({ initialMode = "social", onJobCreated }) => {
  const { t } = useI18n();
  const [subTab, setSubTab] = useState<"social" | "booru" | "sites" | "presets">(initialMode);
  const [rawText, setRawText] = useState("");
  const [preview, setPreview] = useState<ClassifyResult | null>(null);
  const [jobName, setJobName] = useState("");
  const [forceEngine, setForceEngine] = useState<string>("");
  const [maxItems, setMaxItems] = useState<number>(100);
  const [useArchive, setUseArchive] = useState(true);
  const [xMediaOnly, setXMediaOnly] = useState(true);

  // Optional download-time image optimization / flatten / conditional downscaling
  const [optEnabled, setOptEnabled] = useState(false);
  const [onlyAbovePx, setOnlyAbovePx] = useState<number>(0);
  const [onlyAboveMb, setOnlyAboveMb] = useState<number>(0);
  const [maxDimensionPx, setMaxDimensionPx] = useState<number>(0);
  const [optFormat, setOptFormat] = useState<"keep" | "auto" | "webp" | "jpg" | "png">("keep");
  const [optQuality, setOptQuality] = useState<number>(88);
  const [alphaMode, setAlphaMode] = useState<"preserve" | "flatten_white" | "flatten_black">("preserve");
  const [flattenLayers, setFlattenLayers] = useState(true);

  // Request delay / jitter controls + per-site preset saving
  const [delayKey, setDelayKey] = useState<DelayPresetKey>("site_default");
  const [customMin, setCustomMin] = useState<number>(0.5);
  const [customMax, setCustomMax] = useState<number>(1.5);
  const [platforms, setPlatforms] = useState<any[]>([]);
  const [targetSite, setTargetSite] = useState<string>("x");
  const [siteSavedMsg, setSiteSavedMsg] = useState("");

  // Live gallery-dl extractor explorer
  const [extractors, setExtractors] = useState<any[]>([]);
  const [totalExtractors, setTotalExtractors] = useState<number>(0);
  const [siteQuery, setSiteQuery] = useState("");

  const [booruSources, setBooruSources] = useState<Record<string, any>>({});
  const [booruSource, setBooruSource] = useState("e621");
  const [booruTags, setBooruTags] = useState("");
  const [genericApiUrl, setGenericApiUrl] = useState("");

  const [presets, setPresets] = useState<any[]>([]);
  const [presetName, setPresetName] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");

  useEffect(() => {
    setSubTab(initialMode);
  }, [initialMode]);

  const loadMeta = async () => {
    const [b, p, pl, ex] = await Promise.all([
      api("/api/booru/sources"),
      api("/api/presets"),
      api("/api/platforms"),
      api("/api/extractors"),
    ]);
    setBooruSources(b.sources || {});
    setPresets(p.presets || []);
    setPlatforms(pl.platforms || []);
    setExtractors(ex.items || []);
    setTotalExtractors(ex.total_categories || 0);
  };

  useEffect(() => {
    loadMeta().catch(() => {});
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => {
      if (!rawText.trim()) {
        setPreview(null);
        return;
      }
      api<ClassifyResult>("/api/classify", {
        method: "POST",
        body: JSON.stringify({ text: rawText }),
      })
        .then((res) => {
          setPreview(res);
          const detectedPlats = Object.keys(res.by_platform || {});
          if (detectedPlats.length === 1) {
            setTargetSite(detectedPlats[0]);
          }
        })
        .catch(() => {});
    }, 260);
    return () => clearTimeout(timer);
  }, [rawText]);

  const resolveSleepRange = (): [number, number] | null => {
    if (delayKey === "site_default") return null;
    if (delayKey === "custom") {
      const lo = Math.max(0, Number(customMin) || 0);
      const hi = Math.max(lo, Number(customMax) || lo);
      return [lo, hi];
    }
    const found = DELAY_PRESETS.find((d) => d.key === delayKey);
    return found?.range ? [found.range[0], found.range[1]] : null;
  };

  const loadSiteValuesIntoForm = (platKey: string) => {
    const p = platforms.find((x) => x.platform === platKey);
    if (!p) return;
    if (Array.isArray(p.sleep_request) && p.sleep_request.length === 2) {
      const matched = matchDelayPreset(p.sleep_request);
      setDelayKey(matched);
      setCustomMin(p.sleep_request[0]);
      setCustomMax(p.sleep_request[1]);
    }
    if (p.default_max_items !== undefined && p.default_max_items !== null) {
      setMaxItems(Number(p.default_max_items));
    }
  };

  const saveSiteDefault = async () => {
    const curPlat = platforms.find((x) => x.platform === targetSite);
    const range: [number, number] = resolveSleepRange() || curPlat?.sleep_request || [1.0, 2.0];
    const dlRange = range[0] === 0 && range[1] === 0
      ? [0, 0]
      : [Number((range[0] * 0.5).toFixed(2)), Number((range[1] * 0.6).toFixed(2))];

    const res = await api(`/api/platforms/${targetSite}`, {
      method: "PATCH",
      body: JSON.stringify({
        sleep_request: range,
        sleep_download: dlRange,
        sleep_item: range,
        default_max_items: maxItems,
      }),
    });
    setPlatforms(res.platforms || []);
    const delayStr = range[0] === 0 && range[1] === 0 ? "0s" : `${range[0]}–${range[1]}s`;
    setSiteSavedMsg(
      t("col_site_saved_msg").replace("{delay}", delayStr).replace("{site}", targetSite)
    );
    setTimeout(() => setSiteSavedMsg(""), 3000);
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await api<ClassifyResult>("/api/classify/upload", { method: "POST", body: fd });
    const urls = res.items.map((it) => it.raw).join("\n");
    setRawText((prev) => (prev ? prev + "\n" + urls : urls));
    setMsg(t("col_imported_msg").replace("{n}", String(res.total)).replace("{file}", file.name));
    e.target.value = "";
  };

  const addBooruLine = () => {
    const line = `booru://${booruSource}/${booruTags.trim().replace(/\s+/g, "+")}`;
    setRawText((prev) => (prev.trim() ? `${prev.trim()}\n${line}` : line));
    setTargetSite(booruSource);
    setSubTab("social");
  };

  const startJob = async () => {
    setBusy(true);
    setMsg("");
    try {
      const urls = (preview?.items || []).map((i: ClassifiedItem) => i.raw);
      const sleepRange = resolveSleepRange();
      const res = await api("/api/jobs/collect", {
        method: "POST",
        body: JSON.stringify({
          name: jobName || `Collect (${urls.length || 1})`,
          urls,
          raw_text: urls.length ? "" : rawText,
          options: {
            max_items: maxItems,
            use_archive: useArchive,
            x_media_only: xMediaOnly,
            force_engine: forceEngine || undefined,
            sleep_request: sleepRange || undefined,
            api_url: genericApiUrl || undefined,
            image_optimization: optEnabled
              ? {
                  enabled: true,
                  only_above_px: Math.max(0, Number(onlyAbovePx) || 0),
                  only_above_mb: Math.max(0, Number(onlyAboveMb) || 0),
                  max_dimension_px: Math.max(0, Number(maxDimensionPx) || 0),
                  format: optFormat,
                  quality: Math.max(40, Math.min(100, Number(optQuality) || 88)),
                  alpha_mode: alphaMode,
                  flatten_layers: flattenLayers,
                }
              : undefined,
          },
        }),
      });
      onJobCreated(res.job.id);
    } catch (err: any) {
      setMsg(`Error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  };

  const savePreset = async () => {
    if (!presetName.trim() || !rawText.trim()) return;
    await api("/api/presets", {
      method: "POST",
      body: JSON.stringify({
        name: presetName,
        kind: "link_list",
        payload: {
          rawText,
          maxItems,
          useArchive,
          xMediaOnly,
          delayKey,
          customMin,
          customMax,
          imageOpt: {
            optEnabled,
            onlyAbovePx,
            onlyAboveMb,
            maxDimensionPx,
            optFormat,
            optQuality,
            alphaMode,
            flattenLayers,
          },
        },
      }),
    });
    setPresetName("");
    loadMeta();
  };

  const activeSiteObj = platforms.find((p) => p.platform === targetSite);
  const activeSiteSavedRange = activeSiteObj?.sleep_request
    ? `${activeSiteObj.sleep_request[0]}–${activeSiteObj.sleep_request[1]}s`
    : "";

  return (
    <div className="grid-2">
      <div>
        <div className="card">
          <div className="seg-pills">
            <button
              className={`seg-pill ${subTab === "social" ? "active" : ""}`}
              onClick={() => setSubTab("social")}
            >
              {t("col_tab_social")}
            </button>
            <button
              className={`seg-pill ${subTab === "booru" ? "active" : ""}`}
              onClick={() => setSubTab("booru")}
            >
              {t("col_tab_booru")}
            </button>
            <button
              className={`seg-pill ${subTab === "presets" ? "active" : ""}`}
              onClick={() => setSubTab("presets")}
            >
              {t("col_tab_presets")} ({presets.length})
            </button>
          </div>

          {subTab === "social" && (
            <>
              <textarea
                rows={8}
                placeholder={t("col_placeholder")}
                value={rawText}
                onChange={(e) => setRawText(e.target.value)}
              />
              <div className="row" style={{ marginTop: 10, justifyContent: "space-between" }}>
                <label style={{ cursor: "pointer" }}>
                  <span className="badge">{t("col_import_file")}</span>
                  <input
                    type="file"
                    accept=".txt,.csv,.json,.html,.md"
                    style={{ display: "none" }}
                    onChange={handleFileUpload}
                  />
                </label>
                <button onClick={() => setRawText("")} disabled={!rawText}>
                  {t("col_clear")}
                </button>
              </div>
            </>
          )}

          {subTab === "booru" && (
            <div>
              <div className="row">
                <div className="field">
                  <label>{t("col_booru_source")}</label>
                  <select value={booruSource} onChange={(e) => setBooruSource(e.target.value)}>
                    {Object.entries(booruSources).map(([k, v]: [string, any]) => (
                      <option key={k} value={k}>{v.label}</option>
                    ))}
                  </select>
                </div>
                <div className="field" style={{ flex: 2 }}>
                  <label>{t("col_booru_tags")}</label>
                  <input
                    placeholder={t("col_booru_tags_ph")}
                    value={booruTags}
                    onChange={(e) => setBooruTags(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && addBooruLine()}
                  />
                </div>
                <button
                  className="primary"
                  onClick={addBooruLine}
                  style={{ alignSelf: "flex-end", marginBottom: 10 }}
                >
                  {t("col_booru_add")}
                </button>
              </div>
              {booruSource === "generic-json" && (
                <div className="field">
                  <label>{t("col_booru_custom_url")}</label>
                  <input
                    placeholder="https://example.org/api/posts.json"
                    value={genericApiUrl}
                    onChange={(e) => setGenericApiUrl(e.target.value)}
                  />
                </div>
              )}
              {booruSources[booruSource]?.notes && (
                <div className="muted">{booruSources[booruSource].notes}</div>
              )}
            </div>
          )}

          {subTab === "sites" && (
            <div>
              <input
                placeholder={t("col_sites_search_ph")}
                value={siteQuery}
                onChange={(e) => setSiteQuery(e.target.value)}
                style={{ marginBottom: 12 }}
              />
              <div className="status-list" style={{ maxHeight: 280, overflowY: "auto" }}>
                {extractors
                  .filter((ex) => {
                    const q = siteQuery.trim().toLowerCase();
                    if (!q) return true;
                    return (
                      ex.category.toLowerCase().includes(q) ||
                      ex.subcategories.some((s: string) => s.toLowerCase().includes(q))
                    );
                  })
                  .slice(0, 80)
                  .map((ex) => (
                    <div key={ex.category} className="status-row">
                      <div>
                        <strong>{ex.category}</strong>{" "}
                        <span className="muted">({ex.subcategories.join(", ")})</span>
                        {ex.examples?.[0] && (
                          <div className="muted" style={{ fontSize: 11.5 }}>{ex.examples[0]}</div>
                        )}
                      </div>
                      <div className="row">
                        <button
                          onClick={() => setTargetSite(ex.category === "twitter" ? "x" : ex.category)}
                          style={{ padding: "4px 9px", fontSize: 12 }}
                        >
                          Preset
                        </button>
                        {ex.examples?.[0] && (
                          <button
                            className="primary"
                            style={{ padding: "4px 9px", fontSize: 12 }}
                            onClick={() => {
                              setRawText((prev) => (prev.trim() ? `${prev.trim()}\n${ex.examples[0]}` : ex.examples[0]));
                              setTargetSite(ex.category === "twitter" ? "x" : ex.category);
                              setSubTab("social");
                            }}
                          >
                            {t("col_sites_use_ex")}
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          )}

          {subTab === "presets" && (
            <div>
              <div className="row" style={{ marginBottom: 12 }}>
                <input
                  placeholder={t("col_preset_ph")}
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  style={{ flex: 1 }}
                />
                <button onClick={savePreset} disabled={!presetName.trim() || !rawText.trim()}>
                  {t("col_preset_save")}
                </button>
              </div>
              {presets.length === 0 ? (
                <p className="muted">{t("col_preset_empty")}</p>
              ) : (
                <div className="status-list">
                  {presets.map((p) => (
                    <div key={p.id} className="status-row">
                      <strong>{p.name}</strong>
                      <div className="row">
                        <button onClick={() => {
                          setRawText(p.payload?.rawText || "");
                          if (p.payload?.maxItems !== undefined) setMaxItems(p.payload.maxItems);
                          if (p.payload?.delayKey) setDelayKey(p.payload.delayKey);
                          if (p.payload?.customMin !== undefined) setCustomMin(p.payload.customMin);
                          if (p.payload?.customMax !== undefined) setCustomMax(p.payload.customMax);
                          if (p.payload?.imageOpt) {
                            const io = p.payload.imageOpt;
                            setOptEnabled(Boolean(io.optEnabled));
                            if (io.onlyAbovePx !== undefined) setOnlyAbovePx(Number(io.onlyAbovePx));
                            if (io.onlyAboveMb !== undefined) setOnlyAboveMb(Number(io.onlyAboveMb));
                            if (io.maxDimensionPx !== undefined) setMaxDimensionPx(Number(io.maxDimensionPx));
                            if (io.optFormat) setOptFormat(io.optFormat);
                            if (io.optQuality !== undefined) setOptQuality(Number(io.optQuality));
                            if (io.alphaMode) setAlphaMode(io.alphaMode);
                            if (io.flattenLayers !== undefined) setFlattenLayers(Boolean(io.flattenLayers));
                          }
                          setSubTab("social");
                        }}>{t("col_btn_load")}</button>
                        <button className="danger" onClick={async () => {
                          await api(`/api/presets/${p.id}`, { method: "DELETE" });
                          loadMeta();
                        }}>{t("col_btn_delete")}</button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {preview && preview.total > 0 && (
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>
                {t("col_detected_targets").replace("{n}", String(preview.total))}
              </h3>
              <div className="row">
                {Object.entries(preview.by_platform).map(([plat, n]) => (
                  <span key={plat} className="badge running">{plat}: {n}</span>
                ))}
              </div>
            </div>
            <div className="table-wrap" style={{ maxHeight: 280 }}>
              <table>
                <thead>
                  <tr>
                    <th>{t("col_th_platform")}</th>
                    <th>{t("col_th_kind")}</th>
                    <th>{t("col_th_target")}</th>
                    <th>{t("col_th_engine")}</th>
                    <th>{t("col_th_cookies")}</th>
                  </tr>
                </thead>
                <tbody>
                  {preview.items.map((it, idx) => (
                    <tr key={idx}>
                      <td><strong>{it.platform}</strong></td>
                      <td><span className="badge">{it.kind}</span></td>
                      <td title={it.normalized_url}>{it.identifier}</td>
                      <td className="muted">{it.engine}</td>
                      <td>
                        <span className={`badge ${it.auth_hint === "required" ? "warn" : "ok"}`}>
                          {it.auth_hint}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      <div>
        <div className="card">
          <h3>{t("col_launch_title")}</h3>

          <div className="field">
            <label>{t("col_job_name")}</label>
            <input
              placeholder={t("col_job_name_ph")}
              value={jobName}
              onChange={(e) => setJobName(e.target.value)}
            />
          </div>

          <div className="field">
            <label>{t("col_th_engine")}</label>
            <select value={forceEngine} onChange={(e) => setForceEngine(e.target.value)}>
              <option value="">Auto (gallery-dl / Booru / Telegram / Hugging Face)</option>
              <option value="gallery-dl">gallery-dl (CLI)</option>
              <option value="huggingface">Hugging Face Datasets</option>
              <option value="playwright-firefox">Playwright (Firefox Browser)</option>
            </select>
          </div>

          <div className="field">
            <label>{t("col_max_items")}</label>
            <div className="row" style={{ gap: 6 }}>
              <input
                type="number"
                min={0}
                value={maxItems}
                onChange={(e) => setMaxItems(Number(e.target.value))}
                style={{ flex: 1 }}
              />
              <button
                type="button"
                onClick={() => setMaxItems(0)}
                style={{ padding: "6px 10px", fontSize: 12, whiteSpace: "nowrap" }}
                title="Crawl all pages without item cap"
              >
                0 (All)
              </button>
            </div>
          </div>

          {/* Random Request Delay / Jitter Selector */}
          <div className="field">
            <label>{t("col_delay_label")}</label>
            <select
              value={delayKey}
              onChange={(e) => setDelayKey(e.target.value as DelayPresetKey)}
            >
              <option value="site_default">{t("col_delay_site_default")}</option>
              <option value="0">{t("col_delay_none")}</option>
              <option value="0.5-1.5">0.5s – 1.5s</option>
              <option value="0.5-2.0">0.5s – 2.0s</option>
              <option value="1.0-2.0">1.0s – 2.0s</option>
              <option value="2.0-5.0">2.0s – 5.0s</option>
              <option value="custom">{t("col_delay_custom")}</option>
            </select>
          </div>

          {delayKey === "custom" && (
            <div className="row" style={{ marginBottom: 8 }}>
              <div className="field" style={{ marginBottom: 0 }}>
                <label>Min (s)</label>
                <input
                  type="number"
                  min={0}
                  step={0.1}
                  value={customMin}
                  onChange={(e) => setCustomMin(Number(e.target.value))}
                />
              </div>
              <div className="field" style={{ marginBottom: 0 }}>
                <label>Max (s)</label>
                <input
                  type="number"
                  min={0}
                  step={0.1}
                  value={customMax}
                  onChange={(e) => setCustomMax(Number(e.target.value))}
                />
              </div>
            </div>
          )}

          {/* Save / Load Default Preset Per Site */}
          <div
            style={{
              background: "var(--panel-alt)",
              border: "1px solid var(--border)",
              borderRadius: 9,
              padding: "10px 12px",
              margin: "10px 0 12px",
            }}
          >
            <div className="muted" style={{ fontWeight: 600, marginBottom: 6 }}>
              {t("col_site_preset_title")}
            </div>
            <div className="row">
              <select
                style={{ flex: 1, minWidth: 130 }}
                value={targetSite}
                onChange={(e) => {
                  setTargetSite(e.target.value);
                  loadSiteValuesIntoForm(e.target.value);
                }}
              >
                {platforms.map((p) => (
                  <option key={p.platform} value={p.platform}>
                    {p.platform} ({p.sleep_request?.[0]}–{p.sleep_request?.[1]}s)
                  </option>
                ))}
              </select>
              <button
                onClick={saveSiteDefault}
                title={activeSiteSavedRange}
                style={{ whiteSpace: "nowrap" }}
              >
                {t("col_site_save_btn").replace("{site}", targetSite)}
              </button>
            </div>
            {siteSavedMsg && (
              <div style={{ color: "var(--ok)", fontSize: 12, marginTop: 6 }}>{siteSavedMsg}</div>
            )}
          </div>

          <label className="row" style={{ margin: "8px 0", cursor: "pointer", fontSize: 13 }}>
            <input
              type="checkbox"
              style={{ width: "auto" }}
              checked={useArchive}
              onChange={(e) => setUseArchive(e.target.checked)}
            />
            {t("col_use_archive")}
          </label>

          <label className="row" style={{ margin: "6px 0 8px", cursor: "pointer", fontSize: 13 }}>
            <input
              type="checkbox"
              style={{ width: "auto" }}
              checked={xMediaOnly}
              onChange={(e) => setXMediaOnly(e.target.checked)}
            />
            {t("col_x_media_only")}
          </label>

          <label className="row" style={{ margin: "6px 0 12px", cursor: "pointer", fontSize: 13, fontWeight: optEnabled ? 600 : 400 }}>
            <input
              type="checkbox"
              style={{ width: "auto" }}
              checked={optEnabled}
              onChange={(e) => setOptEnabled(e.target.checked)}
            />
            {t("col_opt_checkbox")}
          </label>

          {optEnabled && (
            <div
              style={{
                background: "var(--panel-alt)",
                border: "1px solid var(--border)",
                borderRadius: 9,
                padding: "10px 12px",
                marginBottom: 14,
              }}
            >
              <div className="row" style={{ marginBottom: 6 }}>
                <div className="field" style={{ flex: 1, marginBottom: 0 }}>
                  <label>{t("col_opt_trigger_px")}</label>
                  <input
                    type="number"
                    min={0}
                    step={128}
                    placeholder="e.g. 2048"
                    value={onlyAbovePx}
                    onChange={(e) => setOnlyAbovePx(Number(e.target.value))}
                  />
                </div>
                <div className="field" style={{ flex: 1, marginBottom: 0 }}>
                  <label>{t("col_opt_trigger_mb")}</label>
                  <input
                    type="number"
                    min={0}
                    step={0.5}
                    placeholder="e.g. 5"
                    value={onlyAboveMb}
                    onChange={(e) => setOnlyAboveMb(Number(e.target.value))}
                  />
                </div>
              </div>
              <div className="muted" style={{ fontSize: 11.5, marginBottom: 10 }}>
                {t("col_opt_trigger_hint")}
              </div>

              <div className="row" style={{ marginBottom: 8 }}>
                <div className="field" style={{ flex: 1.2, marginBottom: 0 }}>
                  <label>{t("col_opt_max_dim")}</label>
                  <input
                    type="number"
                    min={0}
                    step={128}
                    placeholder="e.g. 2048"
                    value={maxDimensionPx}
                    onChange={(e) => setMaxDimensionPx(Number(e.target.value))}
                  />
                </div>
                <div className="field" style={{ flex: 1, marginBottom: 0 }}>
                  <label>{t("col_opt_format")}</label>
                  <select value={optFormat} onChange={(e) => setOptFormat(e.target.value as any)}>
                    <option value="keep">{t("col_opt_fmt_keep")}</option>
                    <option value="auto">Auto (WebP / JPG)</option>
                    <option value="webp">WebP</option>
                    <option value="jpg">JPEG</option>
                    <option value="png">PNG (Lossless)</option>
                  </select>
                </div>
                <div className="field" style={{ width: 84, marginBottom: 0 }}>
                  <label>{t("col_opt_quality")}</label>
                  <input
                    type="number"
                    min={40}
                    max={100}
                    value={optQuality}
                    onChange={(e) => setOptQuality(Number(e.target.value))}
                  />
                </div>
              </div>

              <div className="field" style={{ marginBottom: 8 }}>
                <label>{t("col_opt_alpha")}</label>
                <select value={alphaMode} onChange={(e) => setAlphaMode(e.target.value as any)}>
                  <option value="preserve">{t("col_opt_alpha_preserve")}</option>
                  <option value="flatten_white">{t("col_opt_alpha_white")}</option>
                  <option value="flatten_black">{t("col_opt_alpha_black")}</option>
                </select>
              </div>

              <label className="row" style={{ cursor: "pointer", fontSize: 12.5, margin: 0 }}>
                <input
                  type="checkbox"
                  style={{ width: "auto" }}
                  checked={flattenLayers}
                  onChange={(e) => setFlattenLayers(e.target.checked)}
                />
                {t("col_opt_flatten_layers")}
              </label>
            </div>
          )}

          <button
            className="primary"
            style={{ width: "100%", padding: "10px 14px" }}
            disabled={busy || !rawText.trim()}
            onClick={startJob}
          >
            {busy ? t("col_starting_btn") : t("col_start_btn")}
          </button>

          <div className="muted" style={{ marginTop: 10, fontSize: 12 }}>
            ⚠ {t("disc_inline_hint")}
          </div>
          {msg && <p className="muted" style={{ marginTop: 8 }}>{msg}</p>}
        </div>
      </div>
    </div>
  );
};
