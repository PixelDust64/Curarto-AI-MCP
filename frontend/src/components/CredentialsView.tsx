import React, { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";

const DEFAULT_PLATFORMS = [
  "x", "instagram", "reddit", "bluesky", "pexels", "cara", "inkbunny", "pawchive",
  "pixiv", "furaffinity", "deviantart", "newgrounds", "tumblr", "kemono", "artstation",
  "huggingface",
  "e621", "e926", "danbooru", "gelbooru", "safebooru", "rule34", "konachan", "yandere", "generic-json",
];

function detectPlatformFromCookies(raw: string): string | null {
  const low = raw.toLowerCase();
  const pairs: [string, string][] = [
    ["pixiv.net", "pixiv"],
    ["x.com", "x"],
    ["twitter.com", "x"],
    ["instagram.com", "instagram"],
    ["reddit.com", "reddit"],
    ["bsky.app", "bluesky"],
    ["pexels.com", "pexels"],
    ["cara.app", "cara"],
    ["inkbunny.net", "inkbunny"],
    ["pawchive.pw", "pawchive"],
    ["pawchive.st", "pawchive"],
    ["furaffinity.net", "furaffinity"],
    ["deviantart.com", "deviantart"],
    ["newgrounds.com", "newgrounds"],
    ["tumblr.com", "tumblr"],
    ["artstation.com", "artstation"],
    ["e621.net", "e621"],
    ["danbooru.donmai.us", "danbooru"],
  ];
  for (const [domain, plat] of pairs) {
    if (low.includes(domain)) return plat;
  }
  return null;
}

export const CredentialsView: React.FC = () => {
  const { t } = useI18n();
  const [creds, setCreds] = useState<any[]>([]);
  const [platformOptions, setPlatformOptions] = useState<string[]>(DEFAULT_PLATFORMS);
  const [platform, setPlatform] = useState("x");
  const [name, setName] = useState("");
  const [credType, setCredType] = useState("cookies_netscape");
  const [priority, setPriority] = useState(100);
  const [cookiesText, setCookiesText] = useState("");
  const [browser, setBrowser] = useState("firefox");
  const [browserProfile, setBrowserProfile] = useState("");
  const [username, setUsername] = useState("");
  const [userId, setUserId] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [msg, setMsg] = useState("");

  const isCookieMode = credType === "cookies_netscape" || credType === "cookies_json";

  const onCookiesChange = (val: string) => {
    setCookiesText(val);
    const trimmed = val.trim();
    if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
      setCredType("cookies_json");
    } else if (trimmed.includes("# Netscape") || trimmed.includes("\t")) {
      setCredType("cookies_netscape");
    }
    const guessed = detectPlatformFromCookies(trimmed);
    if (guessed && platformOptions.includes(guessed)) {
      setPlatform(guessed);
    }
  };

  const load = async () => {
    const [r, pl] = await Promise.all([api("/api/credentials"), api("/api/platforms")]);
    setCreds(r.credentials || []);
    if (pl.platforms?.length) {
      setPlatformOptions(pl.platforms.map((p: any) => p.platform).filter((k: string) => k !== "other"));
    }
  };

  useEffect(() => {
    load().catch(() => {});
  }, []);

  const handleCookieFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const text = await f.text();
    onCookiesChange(text);
    if (!name) setName(f.name.replace(/\.[^.]+$/, ""));
    e.target.value = "";
  };

  const submit = async () => {
    setMsg("");
    const apiCredType = isCookieMode ? "cookies_file" : credType;
    try {
      await api("/api/credentials", {
        method: "POST",
        body: JSON.stringify({
          platform,
          name: name || `${platform}-${apiCredType}`,
          cred_type: apiCredType,
          priority,
          cookies_text: cookiesText || undefined,
          browser: browser || undefined,
          browser_profile: browserProfile || undefined,
          username: username || undefined,
          user_id: userId || undefined,
          api_key: apiKey || undefined,
        }),
      });
      setCookiesText("");
      setApiKey("");
      setName("");
      setMsg(t("cred_saved_msg"));
      load();
    } catch (err: any) {
      setMsg(`Error: ${err.message}`);
    }
  };

  return (
    <div className="grid-2">
      <div className="card">
        <h3>{t("cred_title")}</h3>
        <div className="muted" style={{ marginBottom: 14 }}>
          ⚠ {t("disc_inline_hint")}
        </div>

        <div className="row">
          <div className="field">
            <label>{t("col_th_platform")}</label>
            <select
              value={platform}
              onChange={(e) => {
                const next = e.target.value;
                setPlatform(next);
                if (next === "huggingface") setCredType("api_key");
              }}
            >
              {platformOptions.map((p) => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>{t("cred_type_label")}</label>
            <select value={credType} onChange={(e) => setCredType(e.target.value)}>
              <option value="cookies_netscape">Netscape (cookies.txt)</option>
              <option value="cookies_json">JSON (Cookie-Editor)</option>
              <option value="cookies_browser">{t("cred_type_browser")}</option>
              <option value="api_key">{t("cred_type_apikey")}</option>
            </select>
          </div>
        </div>

        <div className="row">
          <div className="field" style={{ flex: 2 }}>
            <label>{t("cred_alias_label")}</label>
            <input placeholder={t("cred_alias_ph")} value={name} onChange={(e) => setName(e.target.value)} />
          </div>
          <div className="field">
            <label>{t("cred_prio_label")}</label>
            <input type="number" value={priority} onChange={(e) => setPriority(Number(e.target.value))} />
          </div>
        </div>

        {isCookieMode && (
          <>
            <div className="row" style={{ marginBottom: 8 }}>
              <label style={{ cursor: "pointer" }}>
                <span className="badge">{t("cred_upload_btn")}</span>
                <input type="file" accept=".txt,.json" style={{ display: "none" }} onChange={handleCookieFile} />
              </label>
              <span className="badge ok">
                {credType === "cookies_json" ? "JSON → Netscape" : "Netscape cookies.txt"}
              </span>
            </div>
            <div className="field">
              <label>{t("cred_cookies_label")}</label>
              <textarea
                rows={5}
                placeholder={'# Netscape HTTP Cookie File  or  [{"domain":".x.com", "name":"auth_token", ...}]'}
                value={cookiesText}
                onChange={(e) => onCookiesChange(e.target.value)}
              />
            </div>
          </>
        )}

        {credType === "cookies_browser" && (
          <div className="row">
            <div className="field">
              <label>{t("cred_browser_label")}</label>
              <select value={browser} onChange={(e) => setBrowser(e.target.value)}>
                <option value="firefox">Firefox</option>
                <option value="chromium">Chromium</option>
                <option value="chrome">Chrome</option>
                <option value="brave">Brave</option>
              </select>
            </div>
            <div className="field">
              <label>{t("cred_browser_prof_label")}</label>
              <input placeholder="default-release" value={browserProfile} onChange={(e) => setBrowserProfile(e.target.value)} />
            </div>
          </div>
        )}

        {credType === "api_key" && (
          <div className="row">
            <div className="field">
              <label>{t("cred_username_label")}</label>
              <input value={username} onChange={(e) => setUsername(e.target.value)} />
            </div>
            <div className="field">
              <label>{t("cred_userid_label")}</label>
              <input value={userId} onChange={(e) => setUserId(e.target.value)} />
            </div>
            <div className="field" style={{ flex: 2 }}>
              <label>{t("cred_apikey_label")}</label>
              <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} />
            </div>
          </div>
        )}

        <button className="primary" onClick={submit}>{t("cred_save_btn")}</button>
        {msg && <p className="muted" style={{ marginTop: 8 }}>{msg}</p>}
      </div>

      <div className="card">
        <h3>{t("cred_list_title")} ({creds.length})</h3>
        {creds.length === 0 ? (
          <p className="muted">{t("cred_empty")}</p>
        ) : (
          <div className="status-list">
            {creds.map((c) => (
              <div key={c.id} className="status-row">
                <div>
                  <strong>{c.platform}</strong> · {c.name} <span className="muted">(#{c.priority})</span>
                  {c.check?.warnings?.length > 0 && (
                    <div className="muted" style={{ fontSize: 11.5 }}>{c.check.warnings.join("; ")}</div>
                  )}
                  {c.check?.error && <div className="muted" style={{ color: "var(--err)", fontSize: 11.5 }}>{c.check.error}</div>}
                </div>
                <div className="row">
                  <span className={`badge ${c.status}`}>{c.status}</span>
                  <button onClick={async () => { await api(`/api/credentials/${c.id}/validate`, { method: "POST" }); load(); }}>
                    {t("cred_btn_validate")}
                  </button>
                  <button onClick={async () => { await api(`/api/credentials/${c.id}?enabled=${!c.enabled}`, { method: "PATCH" }); load(); }}>
                    {c.enabled ? t("cred_btn_disable") : t("cred_btn_enable")}
                  </button>
                  <button className="danger" onClick={async () => { await api(`/api/credentials/${c.id}`, { method: "DELETE" }); load(); }}>
                    ×
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
