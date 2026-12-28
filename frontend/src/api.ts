export interface ClassifiedItem {
  raw: string;
  normalized_url: string;
  platform: string;
  kind: string;
  identifier: string;
  engine: string;
  auth_hint: string;
  notes: string;
}

export interface ClassifyResult {
  total: number;
  by_platform: Record<string, number>;
  by_kind: Record<string, number>;
  items: ClassifiedItem[];
  filename?: string;
}

export async function api<T = any>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = { ...(init?.headers as Record<string, string> || {}) };
  if (init?.body && !(init.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const resp = await fetch(path, { ...init, headers });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(txt || `HTTP ${resp.status}`);
  }
  const ct = resp.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    return resp.json();
  }
  return (await resp.text()) as unknown as T;
}

export function subscribeEvents(onEvent: (event: string, data: any) => void): () => void {
  const es = new EventSource("/api/events");
  es.onmessage = (ev) => {
    try {
      const parsed = JSON.parse(ev.data);
      if (parsed?.event) onEvent(parsed.event, parsed.data);
    } catch {
      // ignora keepalive
    }
  };
  return () => es.close();
}
