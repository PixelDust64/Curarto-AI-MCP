import React, { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import { PreFlyPanel } from "./PreFlyPanel";

interface Props {
  refreshTick: number;
}

export const LibraryView: React.FC<Props> = ({ refreshTick }) => {
  const { t } = useI18n();
  const [subTab, setSubTab] = useState<"browse" | "prefly">("browse");
  const [items, setItems] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [authors, setAuthors] = useState<any[]>([]);
  const [subsets, setSubsets] = useState<any[]>([]);

  const [platform, setPlatform] = useState("");
  const [author, setAuthor] = useState("");
  const [q, setQ] = useState("");
  const [resThreshold, setResThreshold] = useState<number>(256);
  const [resMode, setResMode] = useState<"all" | "below" | "above">("all");
  const [lowResCount, setLowResCount] = useState<number>(0);
  const [canUndo, setCanUndo] = useState(false);
  const [permanentDelete, setPermanentDelete] = useState(false);
  const [confirmPermTarget, setConfirmPermTarget] = useState<"selected" | "below" | null>(null);
  const [actionMsg, setActionMsg] = useState("");
  const [busyDel, setBusyDel] = useState(false);

  // On-demand Library pure-pixel flatten / metadata cleaner / conditional compressor
  const [showLibOpt, setShowLibOpt] = useState(false);
  const [libOnlyAbovePx, setLibOnlyAbovePx] = useState<number>(0);
  const [libOnlyAboveMb, setLibOnlyAboveMb] = useState<number>(0);
  const [libMaxDimPx, setLibMaxDimPx] = useState<number>(0);
  const [libFormat, setLibFormat] = useState<"keep" | "auto" | "webp" | "jpg" | "png">("keep");
  const [libQuality, setLibQuality] = useState<number>(88);
  const [libAlphaMode, setLibAlphaMode] = useState<"preserve" | "flatten_white" | "flatten_black">("preserve");
  const [busyOpt, setBusyOpt] = useState(false);

  const [selected, setSelected] = useState<any | null>(null);
  const [checkedIds, setCheckedIds] = useState<Set<number>>(new Set());

  const [subsetName, setSubsetName] = useState("");
  const [subsetMsg, setSubsetMsg] = useState("");

  // Virtual Artist Aliases modal
  const [showAliases, setShowAliases] = useState(false);
  const [aliasEntities, setAliasEntities] = useState<any[]>([]);
  const [aliasSuggestions, setAliasSuggestions] = useState<any[]>([]);
  const [aliasCanonical, setAliasCanonical] = useState("");
  const [aliasRaw, setAliasRaw] = useState("");
  const [aliasPlatform, setAliasPlatform] = useState("*");
  const [aliasMsg, setAliasMsg] = useState("");

  const effectivePx = Math.max(1, Number(resThreshold) || 256);

  const load = async () => {
    const params = new URLSearchParams();
    if (platform) params.set("platform", platform);
    if (author) params.set("author", author);
    if (q) params.set("q", q);
    params.set("res_mode", resMode);
    params.set("res_threshold", String(effectivePx));
    params.set("limit", "120");
    const [a, s] = await Promise.all([
      api(`/api/assets?${params.toString()}`),
      api("/api/subsets"),
    ]);
    setItems(a.items || []);
    setTotal(a.total || 0);
    setLowResCount(a.low_res_count || 0);
    setCanUndo(Boolean(a.can_undo));
    setAuthors(a.top_authors || []);
    setSubsets(s.subsets || []);
  };

  useEffect(() => {
    const timer = setTimeout(() => {
      load().catch(() => {});
    }, 160);
    return () => clearTimeout(timer);
  }, [platform, author, resMode, resThreshold, refreshTick]);

  const inspect = async (id: number) => {
    const d = await api(`/api/assets/${id}`);
    setSelected(d);
  };

  const toggleSelect = (id: number, ev: React.MouseEvent) => {
    ev.stopPropagation();
    setCheckedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const selectAllShown = () => {
    setCheckedIds((prev) => {
      const next = new Set(prev);
      for (const it of items) next.add(it.id);
      return next;
    });
  };

  const clearSelection = () => {
    setCheckedIds(new Set());
    setConfirmPermTarget(null);
  };

  const runDelete = async (mode: "selected" | "below") => {
    if (permanentDelete && confirmPermTarget !== mode) {
      setConfirmPermTarget(mode);
      return;
    }
    setConfirmPermTarget(null);
    setBusyDel(true);
    setActionMsg("");
    try {
      const payload: any = { permanent: permanentDelete };
      if (mode === "selected") {
        payload.asset_ids = Array.from(checkedIds);
      } else {
        payload.below_px = effectivePx;
        if (platform) payload.platform = platform;
        if (author) payload.author = author;
        if (q) payload.q = q;
      }
      const res = await api("/api/assets/delete", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (mode === "selected") {
        if (selected && checkedIds.has(selected.id)) setSelected(null);
        setCheckedIds(new Set());
      } else if (selected && (selected.width < effectivePx || selected.height < effectivePx)) {
        setSelected(null);
      }
      setCanUndo(Boolean(res.can_undo));
      setActionMsg(
        t("lib_deleted_msg")
          .replace("{n}", String(res.deleted_count || 0))
          .replace("{mode}", permanentDelete ? "" : " (sandbox/library_trash)")
      );
      await load();
    } finally {
      setBusyDel(false);
    }
  };

  const runUndo = async () => {
    setBusyDel(true);
    setActionMsg("");
    try {
      const res = await api("/api/assets/undo", { method: "POST" });
      setCanUndo(Boolean(res.can_undo));
      if (res.restored_count) {
        setActionMsg(t("lib_restored_msg").replace("{n}", String(res.restored_count)));
      }
      await load();
    } finally {
      setBusyDel(false);
    }
  };

  const runLibraryOptimize = async (scope: "selected" | "filtered") => {
    setBusyOpt(true);
    setActionMsg("");
    try {
      const payload: any = {
        only_above_px: Math.max(0, Number(libOnlyAbovePx) || 0),
        only_above_mb: Math.max(0, Number(libOnlyAboveMb) || 0),
        max_dimension_px: Math.max(0, Number(libMaxDimPx) || 0),
        format: libFormat,
        quality: Math.max(40, Math.min(100, Number(libQuality) || 88)),
        alpha_mode: libAlphaMode,
        flatten_layers: true,
      };
      if (scope === "selected") {
        payload.asset_ids = Array.from(checkedIds);
      } else {
        if (platform) payload.platform = platform;
        if (author) payload.author = author;
        if (q) payload.q = q;
        payload.res_mode = resMode;
        payload.res_threshold = effectivePx;
      }
      const res = await api("/api/assets/optimize", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const savedMb = ((res.saved_bytes || 0) / (1024 * 1024)).toFixed(2);
      setActionMsg(
        t("lib_opt_done_msg")
          .replace("{opt}", String(res.optimized || 0))
          .replace("{scan}", String(res.scanned || 0))
          .replace("{mb}", savedMb)
      );
      await load();
      if (selected) {
        inspect(selected.id).catch(() => setSelected(null));
      }
    } finally {
      setBusyOpt(false);
    }
  };

  const runQuickWipeMetadata = async () => {
    setBusyOpt(true);
    setActionMsg("");
    try {
      const payload: any = {
        only_above_px: 0,
        only_above_mb: 0,
        max_dimension_px: 0,
        format: "keep",
        quality: 92,
        alpha_mode: "preserve",
        flatten_layers: true,
      };
      if (checkedIds.size > 0) {
        payload.asset_ids = Array.from(checkedIds);
      } else {
        if (platform) payload.platform = platform;
        if (author) payload.author = author;
        if (q) payload.q = q;
        payload.res_mode = resMode;
        payload.res_threshold = effectivePx;
      }
      const res = await api("/api/assets/optimize", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const savedMb = ((res.saved_bytes || 0) / (1024 * 1024)).toFixed(2);
      setActionMsg(
        t("lib_wipe_meta_done")
          .replace("{opt}", String(res.optimized || 0))
          .replace("{scan}", String(res.scanned || 0))
          .replace("{mb}", savedMb)
      );
      await load();
      if (selected) {
        inspect(selected.id).catch(() => setSelected(null));
      }
    } finally {
      setBusyOpt(false);
    }
  };

  const createSubset = async () => {
    if (!subsetName.trim()) return;
    const ids = Array.from(checkedIds);
    const res = await api("/api/subsets", {
      method: "POST",
      body: JSON.stringify({
        name: subsetName,
        asset_ids: ids,
        filters: ids.length === 0 ? { platform, author, q, res_mode: resMode, res_threshold: effectivePx } : {},
      }),
    });
    setSubsetName("");
    setSubsetMsg(`${res.subset.slug} (${res.subset.count})`);
    load();
  };

  const splitRandomSubsets = async (nSplits = 8) => {
    const prefix = subsetName.trim() || author.trim() || platform.trim() || "dataset";
    const ids = Array.from(checkedIds);
    try {
      const res = await api("/api/subsets/random-split", {
        method: "POST",
        body: JSON.stringify({
          name_prefix: prefix,
          n_splits: nSplits,
          seed: 42,
          author: ids.length === 0 && author.trim() ? author.trim() : null,
          platform: ids.length === 0 && platform.trim() ? platform.trim() : null,
          asset_ids: ids.length > 0 ? ids : null,
          move_to_subfolders: true,
        }),
      });
      setSubsetMsg(`Split ${res.total_assets} into ${res.n_splits} subsets`);
      load();
    } catch (e: any) {
      setSubsetMsg(String(e?.message || e));
    }
  };

  const loadAliases = async () => {
    const [eRes, sRes] = await Promise.all([
      api("/api/aliases"),
      api("/api/aliases/suggestions"),
    ]);
    setAliasEntities(eRes.entities || []);
    setAliasSuggestions(sRes.suggestions || []);
  };

  const openAliasesModal = async () => {
    setShowAliases(true);
    setAliasMsg("");
    await loadAliases();
  };

  const saveAlias = async () => {
    if (!aliasCanonical.trim() || !aliasRaw.trim()) return;
    await api("/api/aliases", {
      method: "POST",
      body: JSON.stringify({
        canonical_name: aliasCanonical.trim(),
        aliases: [{ platform: aliasPlatform.trim() || "*", raw_author: aliasRaw.trim() }],
      }),
    });
    setAliasRaw("");
    setAliasMsg(`Mapped to ${aliasCanonical.trim()}`);
    await loadAliases();
    load();
  };

  const applySuggestion = async (sug: any) => {
    await api("/api/aliases", {
      method: "POST",
      body: JSON.stringify({
        canonical_name: sug.canonical_suggestion,
        aliases: sug.members || [],
      }),
    });
    setAliasMsg(`Merged into ${sug.canonical_suggestion}`);
    await loadAliases();
    load();
  };

  const removeAlias = async (aliasId: number) => {
    await api(`/api/aliases/${aliasId}`, { method: "DELETE" });
    await loadAliases();
    load();
  };

  const removeEntity = async (entityId: number) => {
    await api(`/api/aliases/entity/${entityId}`, { method: "DELETE" });
    await loadAliases();
    load();
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Library Sub-Navigation: Browse vs Pre-Fly */}
      <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
        <div className="seg-pills">
          <button
            className={`seg-pill ${subTab === "browse" ? "active" : ""}`}
            onClick={() => setSubTab("browse")}
          >
            {t("lib_title")} ({total})
          </button>
          <button
            className={`seg-pill ${subTab === "prefly" ? "active" : ""}`}
            onClick={() => setSubTab("prefly")}
          >
            ✈ Pre-Fly
          </button>
        </div>
      </div>

      {subTab === "prefly" ? (
        <PreFlyPanel refreshTick={refreshTick} onQuarantined={() => load().catch(() => {})} />
      ) : (
    <div className="grid-2">
      <div>
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10, flexWrap: "wrap", gap: 8 }}>
            <h3 style={{ margin: 0 }}>{t("lib_title")} ({total} {t("lib_unique_assets")})</h3>
            <div className="row" style={{ gap: 8 }}>
              <button
                onClick={runQuickWipeMetadata}
                disabled={busyOpt || total === 0}
                title={t("lib_wipe_meta_title")}
              >
                {busyOpt
                  ? t("lib_opt_running")
                  : checkedIds.size > 0
                    ? t("lib_wipe_meta_sel").replace("{n}", String(checkedIds.size))
                    : t("lib_wipe_meta_btn")}
              </button>
              <button
                className={showLibOpt ? "primary" : ""}
                onClick={() => setShowLibOpt((v) => !v)}
              >
                {t("lib_opt_toggle_btn")}
              </button>
              <button onClick={load}>{t("lib_btn_refresh")}</button>
            </div>
          </div>

          {showLibOpt && (
            <div
              style={{
                background: "var(--panel-alt)",
                border: "1px solid var(--border)",
                borderRadius: 9,
                padding: "11px 13px",
                marginBottom: 12,
              }}
            >
              <div className="muted" style={{ fontSize: 12, marginBottom: 10 }}>
                {t("lib_opt_desc")}
              </div>
              <div className="row" style={{ flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
                <div className="field" style={{ flex: 1, minWidth: 130, marginBottom: 0 }}>
                  <label>{t("col_opt_trigger_px")}</label>
                  <input
                    type="number"
                    min={0}
                    step={128}
                    placeholder="e.g. 2048"
                    value={libOnlyAbovePx}
                    onChange={(e) => setLibOnlyAbovePx(Number(e.target.value))}
                  />
                </div>
                <div className="field" style={{ flex: 1, minWidth: 130, marginBottom: 0 }}>
                  <label>{t("col_opt_trigger_mb")}</label>
                  <input
                    type="number"
                    min={0}
                    step={0.5}
                    placeholder="e.g. 5"
                    value={libOnlyAboveMb}
                    onChange={(e) => setLibOnlyAboveMb(Number(e.target.value))}
                  />
                </div>
                <div className="field" style={{ flex: 1, minWidth: 140, marginBottom: 0 }}>
                  <label>{t("col_opt_max_dim")}</label>
                  <input
                    type="number"
                    min={0}
                    step={128}
                    placeholder="0 = keep"
                    value={libMaxDimPx}
                    onChange={(e) => setLibMaxDimPx(Number(e.target.value))}
                  />
                </div>
              </div>

              <div className="row" style={{ flexWrap: "wrap", gap: 8, alignItems: "flex-end" }}>
                <div className="field" style={{ flex: 1.3, minWidth: 190, marginBottom: 0 }}>
                  <label>{t("col_opt_format")}</label>
                  <select value={libFormat} onChange={(e) => setLibFormat(e.target.value as any)}>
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
                    value={libQuality}
                    onChange={(e) => setLibQuality(Number(e.target.value))}
                  />
                </div>
                <div className="field" style={{ flex: 1.5, minWidth: 210, marginBottom: 0 }}>
                  <label>{t("col_opt_alpha")}</label>
                  <select value={libAlphaMode} onChange={(e) => setLibAlphaMode(e.target.value as any)}>
                    <option value="preserve">{t("col_opt_alpha_preserve")}</option>
                    <option value="flatten_white">{t("col_opt_alpha_white")}</option>
                    <option value="flatten_black">{t("col_opt_alpha_black")}</option>
                  </select>
                </div>
                <div className="row" style={{ gap: 6 }}>
                  {checkedIds.size > 0 && (
                    <button
                      className="primary"
                      disabled={busyOpt}
                      onClick={() => runLibraryOptimize("selected")}
                    >
                      {busyOpt
                        ? t("lib_opt_running")
                        : t("lib_opt_run_selected").replace("{n}", String(checkedIds.size))}
                    </button>
                  )}
                  <button
                    className={checkedIds.size === 0 ? "primary" : ""}
                    disabled={busyOpt || total === 0}
                    onClick={() => runLibraryOptimize("filtered")}
                  >
                    {busyOpt
                      ? t("lib_opt_running")
                      : t("lib_opt_run_filtered").replace("{n}", String(total))}
                  </button>
                </div>
              </div>
            </div>
          )}

          <div className="row">
            <div className="field">
              <label>{t("col_th_platform")}</label>
              <input placeholder="x, instagram, e621..." value={platform} onChange={(e) => setPlatform(e.target.value)} />
            </div>
            <div className="field">
              <label>{t("lib_author_label")}</label>
              <input list="authors-list" placeholder={t("lib_author_ph")} value={author} onChange={(e) => setAuthor(e.target.value)} />
              <datalist id="authors-list">
                {authors.map((a, i) => (
                  <option key={i} value={a.author}>
                    {a.platform} ({a.count}{a.alias_count > 1 ? ` · ${a.alias_count} aliases` : ""})
                  </option>
                ))}
              </datalist>
            </div>
            <div className="field" style={{ flex: 1.4 }}>
              <label>{t("lib_search_label")}</label>
              <div className="row">
                <input
                  placeholder={t("lib_search_ph")}
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && load()}
                />
                <button onClick={load}>{t("lib_btn_filter")}</button>
                <button type="button" onClick={openAliasesModal} title="Manage virtual artist trees & aliases">
                  🌳 Aliases
                </button>
              </div>
            </div>
          </div>

          {/* Resolution Filter (default 256px) & Low-Res Delete Controls */}
          <div
            style={{
              background: "var(--panel-alt)",
              border: "1px solid var(--border)",
              borderRadius: 9,
              padding: "8px 11px",
              marginBottom: 10,
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 8,
            }}
          >
            <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
              <div className="row" style={{ gap: 5 }}>
                <span className="muted" style={{ fontSize: 12, fontWeight: 600 }}>
                  {t("lib_res_label")}:
                </span>
                <input
                  type="number"
                  min={1}
                  step={16}
                  value={resThreshold}
                  onChange={(e) => {
                    setResThreshold(Number(e.target.value));
                    setConfirmPermTarget(null);
                  }}
                  style={{ width: 78, padding: "4px 7px" }}
                />
              </div>

              <div className="seg-pills" style={{ marginBottom: 0 }}>
                <button
                  className={`seg-pill ${resMode === "all" ? "active" : ""}`}
                  style={{ padding: "4px 9px", fontSize: 12 }}
                  onClick={() => setResMode("all")}
                >
                  {t("lib_res_all")}
                </button>
                <button
                  className={`seg-pill ${resMode === "below" ? "active" : ""}`}
                  style={{ padding: "4px 9px", fontSize: 12 }}
                  onClick={() => setResMode("below")}
                >
                  {t("lib_res_only_below")
                    .replace("{px}", String(effectivePx))
                    .replace("{n}", String(lowResCount))}
                </button>
                <button
                  className={`seg-pill ${resMode === "above" ? "active" : ""}`}
                  style={{ padding: "4px 9px", fontSize: 12 }}
                  onClick={() => setResMode("above")}
                >
                  {t("lib_res_hide_below").replace("{px}", String(effectivePx))}
                </button>
              </div>
            </div>

            <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
              {items.length > 0 && (
                <button style={{ padding: "4px 8px", fontSize: 12 }} onClick={selectAllShown}>
                  {t("lib_select_shown")}
                </button>
              )}
              {checkedIds.size > 0 && (
                <button style={{ padding: "4px 8px", fontSize: 12 }} onClick={clearSelection}>
                  {t("lib_clear_sel")}
                </button>
              )}

              {checkedIds.size > 0 && (
                <button
                  className="danger"
                  style={{ padding: "4px 9px", fontSize: 12 }}
                  disabled={busyDel}
                  onClick={() => runDelete("selected")}
                >
                  {confirmPermTarget === "selected"
                    ? t("lib_del_confirm_perm").replace("{n}", String(checkedIds.size))
                    : t("lib_del_selected").replace("{n}", String(checkedIds.size))}
                </button>
              )}

              {lowResCount > 0 && (
                <button
                  className="danger"
                  style={{ padding: "4px 9px", fontSize: 12 }}
                  disabled={busyDel}
                  onClick={() => runDelete("below")}
                >
                  {confirmPermTarget === "below"
                    ? t("lib_del_confirm_perm").replace("{n}", String(lowResCount))
                    : t("lib_del_all_lowres")
                        .replace("{px}", String(effectivePx))
                        .replace("{n}", String(lowResCount))}
                </button>
              )}

              {canUndo && (
                <button
                  style={{ padding: "4px 9px", fontSize: 12 }}
                  disabled={busyDel}
                  onClick={runUndo}
                >
                  {t("lib_btn_undo")}
                </button>
              )}

              <label className="row" style={{ fontSize: 11.5, cursor: "pointer", marginLeft: 4 }} title="Delete file permanently instead of moving to sandbox/library_trash">
                <input
                  type="checkbox"
                  style={{ width: "auto" }}
                  checked={permanentDelete}
                  onChange={(e) => {
                    setPermanentDelete(e.target.checked);
                    setConfirmPermTarget(null);
                  }}
                />
                {t("lib_del_permanent")}
              </label>
            </div>
          </div>

          {actionMsg && (
            <div className="muted" style={{ fontSize: 12, marginBottom: 8 }}>
              {actionMsg}
            </div>
          )}

          {items.length === 0 ? (
            <p className="muted">{t("lib_empty")}</p>
          ) : (
            <div className="media-grid" style={{ marginTop: 10 }}>
              {items.map((it) => (
                <div
                  key={it.id}
                  className={`media-card ${selected?.id === it.id ? "selected" : ""}`}
                  onClick={() => inspect(it.id)}
                >
                  <div className="media-thumb">
                    {it.media_type === "image" ? (
                      <img src={`/api/assets/${it.id}/thumb`} alt={it.primary_author || ""} loading="lazy" />
                    ) : (
                      <span className="badge">{it.ext}</span>
                    )}
                  </div>
                  <div className="media-meta">
                    <div style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      <strong>{it.display_author || it.primary_author || "unknown"}</strong>
                      {it.alias_tree && it.alias_tree !== it.primary_author ? (
                        <span className="badge" style={{ marginLeft: 5, fontSize: 10 }} title={`Raw: ${it.primary_author}`}>
                          alias
                        </span>
                      ) : null}
                      <div className="muted">
                        {it.platforms}
                        {it.width && it.height ? (
                          <span
                            style={{
                              marginLeft: 5,
                              color: it.width < effectivePx || it.height < effectivePx ? "var(--warn)" : undefined,
                              fontWeight: it.width < effectivePx || it.height < effectivePx ? 600 : 400,
                            }}
                          >
                            · {it.width}×{it.height}
                          </span>
                        ) : null}
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      style={{ width: "auto" }}
                      checked={checkedIds.has(it.id)}
                      onClick={(ev) => toggleSelect(it.id, ev)}
                      onChange={() => {}}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div>
        <div className="card">
          <h3>{t("lib_subset_title")}</h3>
          <div className="muted" style={{ marginBottom: 8 }}>
            {checkedIds.size > 0
              ? t("lib_subset_checked").replace("{n}", String(checkedIds.size))
              : t("lib_subset_all_filter")}
          </div>
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <input
              placeholder={t("lib_subset_ph")}
              value={subsetName}
              onChange={(e) => setSubsetName(e.target.value)}
              style={{ flex: 1 }}
            />
            <button className="primary" onClick={createSubset} disabled={!subsetName.trim()}>
              {t("lib_subset_save")}
            </button>
            <button type="button" onClick={() => splitRandomSubsets(8)} title="Split filtered/selected assets into 8 random subsets">
              🎲 Split 8
            </button>
          </div>
          {subsetMsg && <p className="muted" style={{ marginTop: 6 }}>{subsetMsg}</p>}
          {subsets.length > 0 && (
            <div className="row" style={{ marginTop: 10 }}>
              {subsets.map((s) => (
                <span key={s.slug} className="badge">{s.slug} ({s.count})</span>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3>{t("lib_inspector_title")}</h3>
          {!selected ? (
            <p className="muted">{t("lib_inspector_empty")}</p>
          ) : (
            <>
              {selected.media_type === "image" && (
                <div style={{ background: "var(--input-bg)", borderRadius: 8, padding: 8, marginBottom: 10, textAlign: "center" }}>
                  <img
                    src={`/api/assets/${selected.id}/file`}
                    alt=""
                    style={{ maxWidth: "100%", maxHeight: 320, objectFit: "contain" }}
                  />
                </div>
              )}
              <div className="muted" style={{ marginBottom: 10 }}>
                #{selected.id} · {selected.width}×{selected.height} · {(selected.size_bytes / 1024).toFixed(1)} KB
              </div>

              <h4>{t("lib_origins_title")} ({selected.origins?.length || 0})</h4>
              {(selected.origins || []).map((o: any) => (
                <div key={o.id} style={{ borderTop: "1px solid var(--border)", paddingTop: 8, marginTop: 8 }}>
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span className="badge running">{o.platform}</span>
                    <strong>{o.author || "unknown"}</strong>
                    {o.post_url && (
                      <a href={o.post_url} target="_blank" rel="noreferrer" style={{ color: "var(--accent)" }}>
                        {t("lib_open_post")}
                      </a>
                    )}
                  </div>
                  {o.text && <p style={{ margin: "6px 0", whiteSpace: "pre-wrap" }}>{o.text}</p>}
                  {o.tags && <div className="muted">{o.tags}</div>}
                </div>
              ))}
            </>
          )}
        </div>
      </div>
    </div>
      )}

      {showAliases && (
        <div className="modal-backdrop" onClick={() => setShowAliases(false)}>
          <div className="modal-card wide" onClick={(e) => e.stopPropagation()} style={{ maxWidth: 720 }}>
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>🌳 Artist Aliases (Virtual Tree)</h3>
              <button onClick={() => setShowAliases(false)}>Close</button>
            </div>
            <p className="muted" style={{ fontSize: 12.5, marginTop: 0 }}>
              Group multiple accounts, platforms, or subfolders under one virtual artist name without moving physical folders.
            </p>
            <div className="row" style={{ gap: 8, marginBottom: 10, flexWrap: "wrap" }}>
              <input
                placeholder="Canonical name (e.g. Luckyonn)"
                value={aliasCanonical}
                onChange={(e) => setAliasCanonical(e.target.value)}
                style={{ flex: 1 }}
              />
              <input
                placeholder="Account / folder alias"
                list="authors-list"
                value={aliasRaw}
                onChange={(e) => setAliasRaw(e.target.value)}
                style={{ flex: 1 }}
              />
              <input
                placeholder="Platform (* = any)"
                value={aliasPlatform}
                onChange={(e) => setAliasPlatform(e.target.value)}
                style={{ width: 110 }}
              />
              <button className="primary" onClick={saveAlias} disabled={!aliasCanonical.trim() || !aliasRaw.trim()}>
                Add Alias
              </button>
            </div>
            {aliasMsg && <p className="muted" style={{ marginBottom: 8 }}>{aliasMsg}</p>}

            {aliasSuggestions.length > 0 && (
              <div style={{ marginBottom: 12 }}>
                <strong style={{ fontSize: 12.5 }}>Auto-Detected Suggestions ({aliasSuggestions.length})</strong>
                <div className="status-list" style={{ maxHeight: 160, overflowY: "auto", marginTop: 6 }}>
                  {aliasSuggestions.map((s, idx) => (
                    <div key={idx} className="status-row">
                      <div>
                        <strong>{s.canonical_suggestion}</strong>
                        <div className="muted" style={{ fontSize: 11.5 }}>
                          {(s.members || []).map((m: any) => `${m.platform}:${m.raw_author}`).join(" + ")} · {s.reason}
                        </div>
                      </div>
                      <button className="primary" onClick={() => applySuggestion(s)} style={{ padding: "4px 10px", fontSize: 12 }}>
                        Merge
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <strong style={{ fontSize: 12.5 }}>Configured Trees ({aliasEntities.length})</strong>
            <div className="status-list" style={{ maxHeight: 220, overflowY: "auto", marginTop: 6 }}>
              {aliasEntities.length === 0 ? (
                <p className="muted">No artist alias trees defined yet.</p>
              ) : (
                aliasEntities.map((ent) => (
                  <div key={ent.id} className="status-row" style={{ alignItems: "flex-start" }}>
                    <div>
                      <strong>{ent.canonical_name}</strong>{" "}
                      <span className="badge ok">{ent.asset_count} assets</span>
                      <div className="row" style={{ flexWrap: "wrap", gap: 4, marginTop: 4 }}>
                        {(ent.aliases || []).map((al: any) => (
                          <span key={al.id} className="badge" style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
                            {al.platform}:{al.raw_author}
                            <button
                              type="button"
                              onClick={() => removeAlias(al.id)}
                              style={{ padding: "0 4px", fontSize: 10, border: "none", background: "transparent" }}
                              title="Remove alias"
                            >
                              ×
                            </button>
                          </span>
                        ))}
                      </div>
                    </div>
                    <button className="danger" onClick={() => removeEntity(ent.id)} style={{ padding: "4px 8px", fontSize: 11 }}>
                      Delete
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
