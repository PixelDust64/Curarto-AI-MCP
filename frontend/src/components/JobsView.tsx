import React, { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

interface Props {
  selectedJobId: string | null;
  onSelectJob: (id: string) => void;
  refreshTick: number;
}

export const JobsView: React.FC<Props> = ({ selectedJobId, onSelectJob, refreshTick }) => {
  const { t } = useI18n();
  const [jobs, setJobs] = useState<any[]>([]);
  const [detail, setDetail] = useState<any | null>(null);
  const [platforms, setPlatforms] = useState<any[]>([]);
  const [captureText, setCaptureText] = useState<string | null>(null);
  const logBoxRef = useRef<HTMLDivElement | null>(null);

  const loadList = async () => {
    const [j, p] = await Promise.all([api("/api/jobs"), api("/api/platforms")]);
    setJobs(j.jobs || []);
    setPlatforms(p.platforms || []);
    if (!selectedJobId && j.jobs?.length) {
      onSelectJob(j.jobs[0].id);
    }
  };

  useEffect(() => {
    loadList().catch(() => {});
  }, [refreshTick]);

  useEffect(() => {
    if (!selectedJobId) return;
    api(`/api/jobs/${selectedJobId}`)
      .then((r) => setDetail(r.job))
      .catch(() => {});
  }, [selectedJobId, refreshTick]);

  // Fast live polling fallback while any job is running/queued + auto-scroll live logs
  const hasActiveJob = jobs.some((j) => j.status === "running" || j.status === "queued")
    || detail?.status === "running"
    || detail?.status === "queued";

  useEffect(() => {
    if (!hasActiveJob) return;
    const iv = setInterval(() => {
      loadList().catch(() => {});
      if (selectedJobId) {
        api(`/api/jobs/${selectedJobId}`)
          .then((r) => setDetail(r.job))
          .catch(() => {});
      }
    }, 1000);
    return () => clearInterval(iv);
  }, [hasActiveJob, selectedJobId]);

  useEffect(() => {
    if (logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [detail?.logs?.length]);

  const actJob = async (action: "pause" | "resume" | "cancel") => {
    if (!selectedJobId) return;
    const r = await api(`/api/jobs/${selectedJobId}/${action}`, { method: "POST" });
    setDetail(r.job);
    loadList();
  };

  const togglePlatformPause = async (plat: string, paused: boolean) => {
    const r = await api(`/api/platforms/${plat}`, {
      method: "PATCH",
      body: JSON.stringify({ paused }),
    });
    setPlatforms(r.platforms || []);
  };

  const openCapture = async (jobId: string, itemId: number) => {
    const txt = await api<string>(`/api/jobs/${jobId}/items/${itemId}/capture`);
    setCaptureText(txt);
  };

  return (
    <div className="grid-2">
      <div>
        <div className="card">
          <h3>{t("jobs_queue_title")}</h3>
          {jobs.length === 0 ? (
            <p className="muted">{t("jobs_empty")}</p>
          ) : (
            <div className="table-wrap" style={{ maxHeight: 260 }}>
              <table>
                <thead>
                  <tr>
                    <th>{t("col_th_name")}</th>
                    <th>{t("jobs_th_status")}</th>
                    <th>{t("jobs_th_progress")}</th>
                    <th>{t("jobs_th_new_media")}</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.map((j) => {
                    const pct = j.total ? Math.round(((j.done + j.failed) / j.total) * 100) : 0;
                    return (
                      <tr
                        key={j.id}
                        style={{
                          cursor: "pointer",
                          background: j.id === selectedJobId ? "var(--accent-soft)" : undefined,
                        }}
                        onClick={() => onSelectJob(j.id)}
                      >
                        <td><strong>{j.name}</strong></td>
                        <td><span className={`badge ${j.status}`}>{j.status}</span></td>
                        <td style={{ minWidth: 110 }}>
                          <div className="progress-bar"><div className="progress-fill" style={{ width: `${pct}%` }} /></div>
                          <span className="muted">
                            {j.done}/{j.total} {t("jobs_done_summary")}
                          </span>
                        </td>
                        <td><strong>+{j.downloaded}</strong></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {detail && (
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
              <div>
                <h3 style={{ margin: 0 }}>{detail.name}</h3>
                <span className="muted">
                  {detail.status} · +{detail.downloaded}
                </span>
              </div>
              <div className="row">
                <button onClick={() => actJob("pause")} disabled={detail.status !== "running" && detail.status !== "queued"}>
                  {t("jobs_btn_pause")}
                </button>
                <button className="primary" onClick={() => actJob("resume")} disabled={detail.status === "running"}>
                  {t("jobs_btn_resume")}
                </button>
                <button className="danger" onClick={() => actJob("cancel")} disabled={detail.status === "cancelled"}>
                  {t("jobs_btn_cancel")}
                </button>
              </div>
            </div>

            <div className="table-wrap" style={{ maxHeight: 240, marginBottom: 12 }}>
              <table>
                <thead>
                  <tr>
                    <th>#</th>
                    <th>{t("col_th_platform")}</th>
                    <th>{t("col_th_target")}</th>
                    <th>{t("jobs_th_status")}</th>
                    <th>{t("jobs_th_downloaded")}</th>
                    <th>{t("jobs_th_capture")}</th>
                  </tr>
                </thead>
                <tbody>
                  {(detail.items || []).map((it: any) => (
                    <tr key={it.id}>
                      <td>{it.seq}</td>
                      <td>{it.platform} <span className="muted">({it.kind})</span></td>
                      <td title={it.normalized_url}>{it.identifier}</td>
                      <td>
                        <span className={`badge ${it.status}`}>{it.status}</span>
                        {it.last_error && <div className="muted" style={{ maxWidth: 220 }}>{it.last_error}</div>}
                      </td>
                      <td>+{it.downloaded}</td>
                      <td>
                        <button onClick={() => openCapture(detail.id, it.id)}>{t("jobs_btn_view_log")}</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="log-box" ref={logBoxRef}>
              {(detail.logs || []).map((l: any) => `[${l.ts.slice(11, 19)}] ${l.message}`).join("\n") ||
                t("jobs_waiting_events")}
            </div>
          </div>
        )}

        {captureText !== null && (
          <div className="modal-backdrop" onClick={() => setCaptureText(null)}>
            <div className="modal-card wide" onClick={(e) => e.stopPropagation()}>
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
                <h3 style={{ margin: 0 }}>{t("jobs_raw_capture")}</h3>
                <button onClick={() => setCaptureText(null)}>{t("jobs_btn_close")}</button>
              </div>
              <div className="log-box" style={{ maxHeight: 420 }}>{captureText}</div>
            </div>
          </div>
        )}
      </div>

      <div>
        <div className="card">
          <h3>{t("jobs_antiblock_title")}</h3>
          <div className="status-list" style={{ maxHeight: 540, overflowY: "auto" }}>
            {platforms.slice(0, 14).map((p) => (
              <div key={p.platform} className="status-row">
                <div>
                  <strong>{p.label}</strong>
                  <div className="muted" style={{ fontSize: 11.5 }}>
                    {t("jobs_th_req_jitter")}: {p.sleep_request?.[0]}–{p.sleep_request?.[1]}s
                  </div>
                </div>
                <div className="row">
                  {p.paused ? (
                    <span className="badge needs_action">{t("jobs_state_paused")}</span>
                  ) : p.cooldown_remaining_s > 0 ? (
                    <span className="badge warn">{p.cooldown_remaining_s}s</span>
                  ) : p.busy ? (
                    <span className="badge running">{t("jobs_state_collecting")}</span>
                  ) : (
                    <span className="badge ok">● {t("jobs_state_ready")}</span>
                  )}
                  {p.paused ? (
                    <button className="primary" onClick={() => togglePlatformPause(p.platform, false)}>
                      {t("jobs_btn_resume_plat")}
                    </button>
                  ) : (
                    <button onClick={() => togglePlatformPause(p.platform, true)} style={{ padding: "4px 9px", fontSize: 12 }}>
                      {t("jobs_btn_pause")}
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
