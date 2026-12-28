import React, { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

function fmtBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const val = bytes / Math.pow(1024, i);
  return `${val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[i]}`;
}

interface Props {
  refreshTick: number;
  onNavigate: (tab: "collect" | "jobs" | "library" | "credentials", subMode?: "social" | "booru") => void;
  onSelectJob: (jobId: string) => void;
  onOpenSettings: () => void;
}

export const DashboardView: React.FC<Props> = ({
  refreshTick,
  onNavigate,
  onSelectJob,
  onOpenSettings,
}) => {
  const { t } = useI18n();
  const [data, setData] = useState<any | null>(null);
  const [coverage, setCoverage] = useState<any | null>(null);
  const [libPath, setLibPath] = useState("");
  const [savedFlag, setSavedFlag] = useState(false);
  const [updatingTools, setUpdatingTools] = useState(false);

  const load = async () => {
    const [d, cov] = await Promise.all([
      api("/api/dashboard"),
      api("/api/analytics/coverage").catch(() => null),
    ]);
    setData(d);
    if (cov) setCoverage(cov);
    setLibPath((prev) => prev || d.library_path || "");
  };

  useEffect(() => {
    load().catch(() => {});
  }, [refreshTick]);

  const saveWorkspacePath = async () => {
    await api("/api/settings", {
      method: "PATCH",
      body: JSON.stringify({ paths: { library: libPath } }),
    });
    setSavedFlag(true);
    setTimeout(() => setSavedFlag(false), 2000);
    load();
  };

  const updateToolsNow = async () => {
    setUpdatingTools(true);
    try {
      await api("/api/tools/update", { method: "POST" });
      await load();
    } finally {
      setUpdatingTools(false);
    }
  };

  const counts = data?.counts || {};
  const disk = data?.disk || { total: 0, used: 0, free: 0 };
  const toolsList: any[] = data?.tools?.tools || [];
  const readyTools = toolsList.filter((x) => x.installed_version).length;
  const gpu = data?.gpus?.[0];

  return (
    <div>
      {/* KPI Overview Row */}
      <h2 className="section-label">{t("dash_overview")}</h2>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div>
            <div className="kpi-label">{t("dash_kpi_media")}</div>
            <div className="kpi-value">{counts.total_assets ?? 0}</div>
            <div className="kpi-sub">
              {t("dash_kpi_subsets").replace("{n}", String(data?.subsets_count ?? 0))}
            </div>
          </div>
          <div className="kpi-icon">🖼</div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">{t("dash_kpi_jobs")}</div>
            <div className="kpi-value">{counts.total_jobs ?? 0}</div>
            <div className="kpi-sub">
              {t("dash_kpi_jobs_sub")
                .replace("{done}", String(counts.completed_jobs ?? 0))
                .replace("{active}", String(counts.active_jobs ?? 0))}
            </div>
          </div>
          <div className="kpi-icon">⬇</div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">{t("dash_kpi_scrapers")}</div>
            <div className="kpi-value">
              {readyTools} / {toolsList.length || 3}
            </div>
            <div className="kpi-sub">{t("dash_kpi_scrapers_ok")}</div>
          </div>
          <div className="kpi-icon">⚡</div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">{t("dash_kpi_storage")}</div>
            <div className="kpi-value">{fmtBytes(counts.dataset_bytes || 0)}</div>
            <div className="kpi-sub" style={{ color: "var(--muted)" }}>
              {t("dash_kpi_free_of")
                .replace("{free}", fmtBytes(disk.free))
                .replace("{total}", fmtBytes(disk.total))}
            </div>
          </div>
          <div className="kpi-icon">💾</div>
        </div>
      </div>

      {/* Quick Actions Row */}
      <h2 className="section-label">{t("dash_quick_actions")}</h2>
      <div className="quick-grid">
        <button className="quick-card" onClick={() => onNavigate("collect", "social")}>
          <div>
            <strong>{t("dash_qa_social")}</strong>
            <span>{t("dash_qa_social_sub")}</span>
          </div>
          <span style={{ color: "var(--accent)", fontSize: 16 }}>»</span>
        </button>

        <button className="quick-card" onClick={() => onNavigate("collect", "booru")}>
          <div>
            <strong>{t("dash_qa_booru")}</strong>
            <span>{t("dash_qa_booru_sub")}</span>
          </div>
          <span style={{ color: "var(--accent)", fontSize: 16 }}>»</span>
        </button>

        <button className="quick-card" onClick={() => onNavigate("credentials")}>
          <div>
            <strong>{t("dash_qa_cookies")}</strong>
            <span>{t("dash_qa_cookies_sub")}</span>
          </div>
          <span style={{ color: "var(--accent)", fontSize: 16 }}>»</span>
        </button>

        <button className="quick-card" onClick={onOpenSettings}>
          <div>
            <strong>{t("dash_qa_hw")}</strong>
            <span>{t("dash_qa_hw_sub")}</span>
          </div>
          <span style={{ color: "var(--accent)", fontSize: 16 }}>⚙</span>
        </button>
      </div>

      {/* Main Two-Column Area: Workspace + Recent Jobs (Left) | System & Scrapers Readiness (Right) */}
      <div className="grid-2">
        <div>
          <div className="card">
            <h3>{t("dash_workspace_card")}</h3>
            <p className="muted" style={{ marginTop: -4, marginBottom: 12 }}>
              {t("dash_workspace_desc")}
            </p>
            <div className="field" style={{ marginBottom: 6 }}>
              <label>{t("dash_lib_label")}</label>
              <div className="row">
                <input
                  value={libPath}
                  onChange={(e) => setLibPath(e.target.value)}
                  placeholder="/home/lsd/Projetos/curator/workspace/library"
                  style={{ flex: 1 }}
                />
                <button className="primary" onClick={saveWorkspacePath}>
                  {savedFlag ? t("dash_saved_ok") : t("dash_save_btn")}
                </button>
              </div>
            </div>
            <div className="muted">
              SQLite WAL: <code>{data?.db_path}</code>
            </div>
          </div>

          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>{t("dash_recent_media")}</h3>
              {counts.total_assets > 0 && (
                <button onClick={() => onNavigate("library")} style={{ padding: "4px 10px", fontSize: 12 }}>
                  {t("nav_library")} »
                </button>
              )}
            </div>
            {!data?.recent_assets?.length ? (
              <p className="muted">{t("dash_no_media")}</p>
            ) : (
              <div className="media-grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(120px, 1fr))" }}>
                {data.recent_assets.map((it: any) => (
                  <div key={it.id} className="media-card" onClick={() => onNavigate("library")}>
                    <div className="media-thumb">
                      {it.media_type === "image" ? (
                        <img src={`/api/assets/${it.id}/thumb`} alt={it.author || ""} loading="lazy" />
                      ) : (
                        <span className="badge">{it.ext}</span>
                      )}
                    </div>
                    <div className="media-meta">
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {it.author || it.platform}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        <div>
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
              <h3 style={{ margin: 0 }}>{t("dash_readiness_card")}</h3>
              <div className="row">
                <button
                  onClick={updateToolsNow}
                  disabled={updatingTools}
                  style={{ padding: "5px 10px", fontSize: 12 }}
                >
                  {updatingTools ? t("dash_updating") : t("dash_btn_update_tools")}
                </button>
                <button
                  onClick={onOpenSettings}
                  title={t("nav_settings")}
                  style={{ padding: "5px 9px", fontSize: 12 }}
                >
                  ⚙
                </button>
              </div>
            </div>

            <div className="status-list">
              {toolsList.map((tl: any) => (
                <div key={tl.name} className="status-row">
                  <div>
                    <strong>{tl.name}</strong>
                    <div className="muted" style={{ fontSize: 11.5 }}>{tl.upstream}</div>
                  </div>
                  <span className={`badge ${tl.installed_version ? "ok" : "err"}`}>
                    ● {tl.installed_version ? `v${tl.installed_version}` : "missing"}
                  </span>
                </div>
              ))}

              <div className="status-row" onClick={onOpenSettings} style={{ cursor: "pointer" }}>
                <div>
                  <strong>{gpu ? gpu.name : "CPU Mode"}</strong>
                  <div className="muted" style={{ fontSize: 11.5 }}>
                    {gpu
                      ? `${Math.round((gpu.memory_free_mb || 0) / 1024)} / ${Math.round((gpu.memory_total_mb || 0) / 1024)} GB VRAM`
                      : "Fallback CPU"}
                  </div>
                </div>
                <span className="badge ok">● {gpu ? "Detected" : "Ready"}</span>
              </div>

              {data?.runtime_stacks && (
                <div className="status-row" onClick={onOpenSettings} style={{ cursor: "pointer" }}>
                  <div>
                    <strong>ML & Vision Runtimes</strong>
                    <div className="muted" style={{ fontSize: 11.5 }}>
                      PyTorch · ONNX · Hydra · YOLO/SAM · FAISS · OCR
                    </div>
                  </div>
                  <span
                    className={`badge ${
                      Object.values(data.runtime_stacks).every(Boolean) ? "ok" : "warn"
                    }`}
                  >
                    ● {Object.values(data.runtime_stacks).filter(Boolean).length} /{" "}
                    {Object.keys(data.runtime_stacks).length}
                  </span>
                </div>
              )}
            </div>
          </div>

          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>{t("dash_recent_jobs")}</h3>
              {(data?.recent_jobs?.length || 0) > 0 && (
                <button onClick={() => onNavigate("jobs")} style={{ padding: "4px 10px", fontSize: 12 }}>
                  {t("nav_jobs")} »
                </button>
              )}
            </div>
            {!data?.recent_jobs?.length ? (
              <p className="muted">{t("dash_no_jobs")}</p>
            ) : (
              <div className="status-list">
                {data.recent_jobs.map((j: any) => (
                  <div
                    key={j.id}
                    className="status-row"
                    style={{ cursor: "pointer" }}
                    onClick={() => {
                      onSelectJob(j.id);
                      onNavigate("jobs");
                    }}
                  >
                    <div>
                      <strong>{j.name}</strong>
                      <div className="muted" style={{ fontSize: 11.5 }}>
                        {j.done}/{j.total} · +{j.downloaded} media
                      </div>
                    </div>
                    <span className={`badge ${j.status}`}>{j.status}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {coverage && (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10, flexWrap: "wrap", gap: 8 }}>
            <div>
              <h3 style={{ margin: 0 }}>Dataset Coverage &amp; Quality Analytics</h3>
              <div className="muted" style={{ fontSize: 12 }}>
                Total: {coverage.summary?.total ?? 0} · Watermarks Cleaned: {coverage.summary?.watermark_edited ?? 0} ({coverage.summary?.watermark_edited_pct ?? 0}%) · Slop: {coverage.summary?.slop ?? 0} ({coverage.summary?.slop_pct ?? 0}%) · Tagged: {coverage.summary?.tagged ?? 0} ({coverage.summary?.tagged_pct ?? 0}%)
              </div>
            </div>
          </div>

          {coverage.by_subset?.length > 0 && (
            <div style={{ marginBottom: 12 }}>
              <strong style={{ fontSize: 12.5 }}>By Subset ({coverage.by_subset.length})</strong>
              <div className="table-wrap" style={{ maxHeight: 200, marginTop: 6 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Subset</th>
                      <th>Active</th>
                      <th>WM Cleaned</th>
                      <th>Slop</th>
                      <th>Tagged</th>
                      <th>Needs Review</th>
                    </tr>
                  </thead>
                  <tbody>
                    {coverage.by_subset.map((s: any) => (
                      <tr key={s.name}>
                        <td><strong>{s.name}</strong></td>
                        <td>{s.active}</td>
                        <td>{s.watermark_edited} ({s.watermark_edited_pct}%)</td>
                        <td>{s.slop} ({s.slop_pct}%)</td>
                        <td>{s.tagged} ({s.tagged_pct}%)</td>
                        <td>{s.needs_review}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {coverage.by_artist?.length > 0 && (
            <div>
              <strong style={{ fontSize: 12.5 }}>By Artist / Alias Tree (Top {coverage.by_artist.length})</strong>
              <div className="table-wrap" style={{ maxHeight: 260, marginTop: 6 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Artist</th>
                      <th>Total</th>
                      <th>Active</th>
                      <th>WM Cleaned</th>
                      <th>Slop</th>
                      <th>Tagged</th>
                      <th>Needs Review</th>
                    </tr>
                  </thead>
                  <tbody>
                    {coverage.by_artist.slice(0, 25).map((a: any) => (
                      <tr key={a.name}>
                        <td><strong>{a.name}</strong></td>
                        <td>{a.total}</td>
                        <td>{a.active}</td>
                        <td>{a.watermark_edited} ({a.watermark_edited_pct}%)</td>
                        <td>{a.slop} ({a.slop_pct}%)</td>
                        <td>{a.tagged} ({a.tagged_pct}%)</td>
                        <td>{a.needs_review}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
