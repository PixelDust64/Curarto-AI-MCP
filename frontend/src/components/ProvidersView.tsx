import React, { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

const CAPABILITY_OPTIONS = ["vision", "tagging", "captioning", "classification", "bbox", "chat", "embeddings"];

export const ProvidersView: React.FC = () => {
  const { t } = useI18n();
  const [providerTypes, setProviderTypes] = useState<any[]>([]);
  const [providers, setProviders] = useState<any[]>([]);
  const [testingId, setTestingId] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editModelId, setEditModelId] = useState("");
  const [editApiKey, setEditApiKey] = useState("");
  const [msg, setMsg] = useState<string>("");

  // Form state
  const [name, setName] = useState("");
  const [providerType, setProviderType] = useState("local_openai");
  const [location, setLocation] = useState("local");
  const [baseUrl, setBaseUrl] = useState("http://127.0.0.1:11434/v1");
  const [modelId, setModelId] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [capabilities, setCapabilities] = useState<string[]>(["vision", "tagging"]);
  const [notes, setNotes] = useState("");

  const load = async () => {
    const data = await api("/api/providers");
    setProviderTypes(data.provider_types || []);
    setProviders(data.providers || []);
  };

  useEffect(() => {
    load().catch(() => {});
  }, []);

  const handleTypeChange = (nextType: string) => {
    setProviderType(nextType);
    const meta = providerTypes.find((t) => t.id === nextType);
    if (meta) {
      setLocation(meta.default_location || "local");
      setBaseUrl(meta.default_url || "");
    }
  };

  const toggleCap = (cap: string) => {
    setCapabilities((prev) =>
      prev.includes(cap) ? prev.filter((c) => c !== cap) : [...prev, cap]
    );
  };

  const saveProvider = async () => {
    if (!name.trim() || !baseUrl.trim()) return;
    await api("/api/providers", {
      method: "POST",
      body: JSON.stringify({
        name: name.trim(),
        provider_type: providerType,
        location,
        base_url: baseUrl.trim(),
        model_id: modelId.trim(),
        api_key: apiKey.trim(),
        capabilities,
        enabled: true,
        notes: notes.trim(),
      }),
    });
    setName("");
    setModelId("");
    setApiKey("");
    setNotes("");
    setMsg("Provider saved.");
    setTimeout(() => setMsg(""), 2500);
    await load();
  };

  const testProvider = async (id: string) => {
    setTestingId(id);
    try {
      await api(`/api/providers/${encodeURIComponent(id)}/test`, { method: "POST" });
      await load();
    } finally {
      setTestingId(null);
    }
  };

  const toggleProvider = async (p: any) => {
    await api(`/api/providers/${encodeURIComponent(p.id)}`, {
      method: "PATCH",
      body: JSON.stringify({ enabled: !p.enabled }),
    });
    await load();
  };

  const deleteProvider = async (id: string) => {
    await api(`/api/providers/${encodeURIComponent(id)}`, { method: "DELETE" });
    await load();
  };

  const startEdit = (p: any) => {
    if (editingId === p.id) {
      setEditingId(null);
      return;
    }
    setEditingId(p.id);
    setEditModelId(p.model_id || "");
    setEditApiKey("");
  };

  const saveEdit = async (p: any) => {
    const patch: any = { model_id: editModelId.trim() };
    if (editApiKey.trim()) {
      patch.api_key = editApiKey.trim();
    }
    await api(`/api/providers/${encodeURIComponent(p.id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
    setEditingId(null);
    setEditApiKey("");
    setMsg("Provider updated.");
    setTimeout(() => setMsg(""), 2500);
    await load();
  };

  const selectedTypeMeta = providerTypes.find((t) => t.id === providerType);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Header */}
      <div className="card">
        <h2 style={{ margin: 0, fontSize: 18 }}>{t("nav_providers")}</h2>
        <div className="muted" style={{ marginTop: 4 }}>
          Configure and test local OpenAI-compatible servers (Ollama, llama.cpp, vLLM, LM Studio),
          remote LAN GPU workers (e.g. another machine running Hydra or vLLM), or paid cloud APIs
          (OpenAI, OpenRouter, Gemini, Anthropic). Standalone configuration — not wired into pipelines yet.
        </div>
      </div>

      <div className="grid-2" style={{ alignItems: "start" }}>
        {/* Add Provider Form */}
        <div className="card">
          <h3>Add Model Provider</h3>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div>
              <label className="muted">Provider Type</label>
              <select value={providerType} onChange={(e) => handleTypeChange(e.target.value)}>
                {providerTypes.map((pt) => (
                  <option key={pt.id} value={pt.id}>{pt.label}</option>
                ))}
              </select>
            </div>

            <div className="grid-2" style={{ gap: 10 }}>
              <div>
                <label className="muted">Label / Name</label>
                <input
                  placeholder="e.g. Local Ollama Qwen2.5-VL / LAN Rig"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              </div>
              <div>
                <label className="muted">Location</label>
                <select value={location} onChange={(e) => setLocation(e.target.value)}>
                  <option value="local">Local (this machine)</option>
                  <option value="lan">Remote / LAN machine</option>
                  <option value="cloud">Cloud / Paid API</option>
                </select>
              </div>
            </div>

            <div>
              <label className="muted">Base URL</label>
              <input
                placeholder="http://127.0.0.1:11434/v1"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
              />
            </div>

            <div className="grid-2" style={{ gap: 10 }}>
              <div>
                <label className="muted">Default Model ID (optional)</label>
                <input
                  placeholder="e.g. gpt-4o-mini, qwen2.5vl:7b"
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                />
              </div>
              <div>
                <label className="muted">
                  API Key {selectedTypeMeta?.needs_api_key ? "(required for cloud)" : "(optional for local/LAN)"}
                </label>
                <input
                  type="password"
                  placeholder="sk-..."
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                />
              </div>
            </div>

            <div>
              <label className="muted">Intended Capabilities</label>
              <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 4 }}>
                {CAPABILITY_OPTIONS.map((cap) => (
                  <button
                    key={cap}
                    type="button"
                    className={`seg-pill ${capabilities.includes(cap) ? "active" : ""}`}
                    onClick={() => toggleCap(cap)}
                  >
                    {cap}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="muted">Notes (optional)</label>
              <input
                placeholder="GPU info, rate limits, pricing notes..."
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
              />
            </div>

            <div className="row" style={{ gap: 10 }}>
              <button className="primary" onClick={saveProvider} disabled={!name.trim() || !baseUrl.trim()}>
                Save Provider
              </button>
              {msg && <span style={{ color: "var(--ok)", fontSize: 12, fontWeight: 600 }}>{msg}</span>}
            </div>
          </div>
        </div>

        {/* Configured Providers List */}
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
            <h3 style={{ margin: 0 }}>Configured Providers ({providers.length})</h3>
            <button onClick={() => load()}>Refresh</button>
          </div>

          {providers.length === 0 ? (
            <div className="muted" style={{ padding: "12px 0" }}>
              No external or local providers configured yet. Add a local Ollama/llama.cpp server, a LAN machine,
              or a cloud API on the left and click <strong>Test Connection</strong> to inspect available models.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {providers.map((p) => {
                const lt = p.last_test;
                return (
                  <div
                    key={p.id}
                    style={{
                      border: "1px solid var(--border)",
                      borderRadius: 10,
                      padding: 12,
                      background: "var(--bg-soft)",
                      opacity: p.enabled ? 1 : 0.7,
                    }}
                  >
                    <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
                      <div>
                        <strong>{p.name}</strong>
                        <div className="row" style={{ gap: 6, marginTop: 4, flexWrap: "wrap" }}>
                          <span className="pill">{p.location}</span>
                          <span className="pill">{p.provider_type}</span>
                          {p.has_api_key && <span className="pill">key: {p.api_key_masked}</span>}
                        </div>
                      </div>
                      {lt ? (
                        <span className={`pill ${lt.ok ? "ok" : "err"}`}>
                          {lt.ok ? `OK · ${lt.latency_ms}ms` : `Error · ${lt.status_code || "net"}`}
                        </span>
                      ) : (
                        <span className="pill">untested</span>
                      )}
                    </div>

                    <div className="muted" style={{ fontSize: 12, marginTop: 6 }}>
                      URL: <code>{p.base_url}</code>
                      {p.model_id && (
                        <> · Model: <code>{p.model_id}</code></>
                      )}
                    </div>

                    {p.capabilities?.length > 0 && (
                      <div className="row" style={{ gap: 4, marginTop: 6, flexWrap: "wrap" }}>
                        {p.capabilities.map((c: string) => (
                          <span key={c} className="pill" style={{ fontSize: 11 }}>{c}</span>
                        ))}
                      </div>
                    )}

                    {lt && (
                      <div
                        style={{
                          marginTop: 8,
                          padding: 8,
                          borderRadius: 8,
                          background: "var(--bg)",
                          border: "1px solid var(--border)",
                          fontSize: 12,
                        }}
                      >
                        <div style={{ color: lt.ok ? "var(--ok)" : "var(--err)", fontWeight: 600 }}>
                          {lt.message}
                        </div>
                        {lt.models_found?.length > 0 && (
                          <div className="muted" style={{ marginTop: 4, fontSize: 11 }}>
                            Discovered models ({lt.models_found.length}):{" "}
                            <code>{lt.models_found.slice(0, 8).join(", ")}</code>
                            {lt.models_found.length > 8 && " ..."}
                          </div>
                        )}
                      </div>
                    )}

                    <div className="row" style={{ marginTop: 10, gap: 6, flexWrap: "wrap" }}>
                      <button
                        className="primary"
                        onClick={() => testProvider(p.id)}
                        disabled={testingId === p.id}
                      >
                        {testingId === p.id ? "Testing..." : "Test Connection"}
                      </button>
                      <button onClick={() => startEdit(p)}>
                        {editingId === p.id ? "Cancel" : "Edit Key / Model"}
                      </button>
                      <button onClick={() => toggleProvider(p)}>
                        {p.enabled ? "Disable" : "Enable"}
                      </button>
                      <button className="danger" onClick={() => deleteProvider(p.id)}>
                        Delete
                      </button>
                    </div>

                    {editingId === p.id && (
                      <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 8 }}>
                        <div>
                          <label className="muted" style={{ fontSize: 11.5 }}>Default Model ID</label>
                          <input
                            list={`models-${p.id}`}
                            value={editModelId}
                            onChange={(e) => setEditModelId(e.target.value)}
                            placeholder="Select or type model id"
                          />
                          {lt?.models_found?.length > 0 && (
                            <datalist id={`models-${p.id}`}>
                              {lt.models_found.map((mid: string) => (
                                <option key={mid} value={mid} />
                              ))}
                            </datalist>
                          )}
                        </div>
                        <div>
                          <label className="muted" style={{ fontSize: 11.5 }}>
                            API Key (optional — leave blank to keep current{p.has_api_key ? ` ${p.api_key_masked}` : " / anonymous"})
                          </label>
                          <input
                            type="password"
                            value={editApiKey}
                            onChange={(e) => setEditApiKey(e.target.value)}
                            placeholder="Paste API key (optional)"
                          />
                        </div>
                        <div className="row" style={{ gap: 6 }}>
                          <button className="primary" onClick={() => saveEdit(p)}>Save Changes</button>
                          {p.has_api_key && (
                            <button
                              onClick={async () => {
                                await api(`/api/providers/${encodeURIComponent(p.id)}`, {
                                  method: "PATCH",
                                  body: JSON.stringify({ api_key: "" }),
                                });
                                setEditingId(null);
                                await load();
                              }}
                            >
                              Clear Key (Use Anonymous)
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
