import React, { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

export const PipelineView: React.FC = () => {
  const { t, lang } = useI18n();
  const isPt = lang === "pt-BR";
  const [presets, setPresets] = useState<Record<string, any>>({});
  const [profiles, setProfiles] = useState<string[]>(["illustration_2d"]);
  const [selectedPreset, setSelectedPreset] = useState("cost_optimal");
  const [datasetProfile, setDatasetProfile] = useState("illustration_2d");
  const [stages, setStages] = useState<any[]>([]);
  const [author, setAuthor] = useState("");
  const [subsetName, setSubsetName] = useState("");
  const [limit, setLimit] = useState(50);
  const [runs, setRuns] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");

  const load = async () => {
    const [pRes, rRes] = await Promise.all([
      api("/api/pipeline/presets"),
      api("/api/pipeline/runs"),
    ]);
    const pMap = pRes.presets || {};
    setPresets(pMap);
    setProfiles(pRes.profiles || ["illustration_2d"]);
    setRuns(rRes.runs || []);
    if (stages.length === 0 && pMap[selectedPreset]) {
      setStages(pMap[selectedPreset].stages || []);
    }
  };

  useEffect(() => {
    load().catch(() => {});
  }, []);

  const choosePreset = (pid: string) => {
    setSelectedPreset(pid);
    if (presets[pid]) {
      setDatasetProfile(presets[pid].dataset_profile || "illustration_2d");
      setStages(JSON.parse(JSON.stringify(presets[pid].stages || [])));
    }
  };

  const toggleStage = (idx: number) => {
    setStages((prev) =>
      prev.map((s, i) => (i === idx ? { ...s, enabled: !s.enabled } : s))
    );
  };

  const updateStageParam = (idx: number, key: string, val: any) => {
    setStages((prev) =>
      prev.map((s, i) =>
        i === idx ? { ...s, params: { ...(s.params || {}), [key]: val } } : s
      )
    );
  };

  const startPipeline = async () => {
    setBusy(true);
    setMsg("");
    try {
      const res = await api("/api/pipeline/run", {
        method: "POST",
        body: JSON.stringify({
          preset: selectedPreset,
          dataset_profile: datasetProfile,
          stages,
          filters: {
            author: author.trim() || null,
            subset_name: subsetName.trim() || null,
            limit,
          },
        }),
      });
      setMsg(`Started pipeline run ${res.id}`);
      await load();
    } catch (e: any) {
      setMsg(String(e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  const retryRun = async (runId: string) => {
    await api(`/api/pipeline/runs/${encodeURIComponent(runId)}/retry`, { method: "POST" });
    setMsg(`Retrying ${runId}...`);
    await load();
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <div>
            <h3 style={{ margin: 0 }}>{t("pl_title")}</h3>
            <p className="muted" style={{ margin: "4px 0 0 0", fontSize: 12.5 }}>
              {t("pl_desc")}
            </p>
          </div>
          <button onClick={() => load()}>{t("pl_refresh")}</button>
        </div>

        <div className="row" style={{ gap: 10, marginTop: 12, flexWrap: "wrap" }}>
          <div className="field" style={{ flex: 1, minWidth: 220 }}>
            <label>{t("pl_preset")}</label>
            <select value={selectedPreset} onChange={(e) => choosePreset(e.target.value)}>
              {Object.entries(presets).map(([k, v]: [string, any]) => (
                <option key={k} value={k}>{v.label}</option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: 1, minWidth: 180 }}>
            <label>{t("pl_profile")}</label>
            <select value={datasetProfile} onChange={(e) => setDatasetProfile(e.target.value)}>
              {profiles.map((p) => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: 1, minWidth: 140 }}>
            <label>Author / Alias</label>
            <input value={author} onChange={(e) => setAuthor(e.target.value)} placeholder="e.g. Luckyonn" />
          </div>
          <div className="field" style={{ flex: 1, minWidth: 140 }}>
            <label>Subset Name</label>
            <input value={subsetName} onChange={(e) => setSubsetName(e.target.value)} placeholder="e.g. Luckyonn_subset_01" />
          </div>
          <div className="field" style={{ width: 95 }}>
            <label>Limit</label>
            <input type="number" min={1} max={2000} value={limit} onChange={(e) => setLimit(Number(e.target.value))} />
          </div>
        </div>

        {presets[selectedPreset]?.description && (
          <p className="muted" style={{ fontSize: 12, marginTop: 4 }}>{presets[selectedPreset].description}</p>
        )}

        <div className="status-list" style={{ marginTop: 10 }}>
          {stages.map((st, idx) => (
            <div key={st.id} className="status-row" style={{ flexWrap: "wrap", gap: 8 }}>
              <label className="row" style={{ gap: 8, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={!!st.enabled}
                  onChange={() => toggleStage(idx)}
                  style={{ width: "auto" }}
                />
                <strong>{idx + 1}. {st.id}</strong>
                <span className="badge">{st.gate}</span>
              </label>
              {st.id === "hf_export" && st.enabled && (
                <input
                  placeholder="HF repo_id (e.g. user/dataset)"
                  value={st.params?.repo_id || ""}
                  onChange={(e) => updateStageParam(idx, "repo_id", e.target.value)}
                  style={{ width: 240 }}
                />
              )}
              {st.id === "watermark" && st.enabled && (
                <div className="row" style={{ gap: 6 }}>
                  <span className="muted" style={{ fontSize: 11.5 }}>pad:</span>
                  <input
                    type="number"
                    value={st.params?.pad ?? 22}
                    onChange={(e) => updateStageParam(idx, "pad", Number(e.target.value))}
                    style={{ width: 70 }}
                  />
                </div>
              )}
            </div>
          ))}
        </div>

        <div className="row" style={{ marginTop: 12, gap: 10 }}>
          <button className="primary" onClick={startPipeline} disabled={busy}>
            {busy ? "Starting..." : "▶ Run Pipeline"}
          </button>
          {msg && <span className="muted" style={{ fontSize: 12.5 }}>{msg}</span>}
        </div>
      </div>

      <div className="card">
        <h3 style={{ marginTop: 0 }}>Pipeline Runs ({runs.length})</h3>
        {runs.length === 0 ? (
          <p className="muted">No pipeline runs yet.</p>
        ) : (
          <div className="status-list">
            {runs.map((r) => (
              <div key={r.id} className="status-row">
                <div>
                  <strong>{r.id}</strong> · <span className="badge">{r.preset}</span>{" "}
                  <span className={`badge ${r.status === "completed" ? "ok" : r.status === "error" ? "needs_action" : "running"}`}>
                    {r.status}
                  </span>
                  <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
                    Total: {r.total} · Done: {r.done} · Needs Review: {r.needs_review} · Failed: {r.failed}
                    {r.error ? ` · Error: ${r.error}` : ""}
                  </div>
                </div>
                {(r.failed > 0 || r.status === "error") && (
                  <button onClick={() => retryRun(r.id)}>Retry Failed</button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
