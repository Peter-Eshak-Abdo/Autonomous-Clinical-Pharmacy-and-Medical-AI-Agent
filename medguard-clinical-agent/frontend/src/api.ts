import type { ChatResult, Health, McpServer, PatientSummary, PromptMode, PromptPreview, Source, TechniqueResult } from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error((body as { detail?: string }).detail ?? `HTTP ${res.status}`);
  return body as T;
}

export const api = {
  health: () => req<Health>("/api/health"),
  patients: () => req<{ patients: PatientSummary[] }>("/api/patients"),
  tools: () => req<{ servers: McpServer[]; total_tools: number }>("/api/mcp/tools"),
  kbStats: () => req<Record<string, unknown>>("/api/kb/stats"),
  kbSearch: (query: string, k: number, threshold: number, category?: string) =>
    req<{ results: Source[]; count: number }>("/api/kb/search", {
      method: "POST",
      body: JSON.stringify({ query, k, threshold, category: category || null }),
    }),
  compare: (question: string, patient_id?: string) =>
    req<{ results: TechniqueResult[] }>("/api/prompt-lab/compare", {
      method: "POST",
      body: JSON.stringify({ question, patient_id: patient_id || null }),
    }),
  preview: (question: string, patient_id?: string) =>
    req<{ previews: PromptPreview[] }>("/api/prompt-lab/preview", {
      method: "POST",
      body: JSON.stringify({ question, patient_id: patient_id || null }),
    }),
};

export interface StreamHandlers {
  onEvent: (event: string, data: unknown) => void;
}

/** POST + Server-Sent Events reader (EventSource only supports GET). */
export async function streamChat(
  body: { message: string; thread_id?: string; patient_id?: string; prompt_mode: PromptMode },
  { onEvent }: StreamHandlers,
  signal?: AbortSignal,
): Promise<ChatResult | null> {
  const res = await fetch(`${BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let final: ChatResult | null = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      let event = "message";
      const dataLines: string[] = [];
      for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (!dataLines.length) continue;
      let data: unknown = dataLines.join("\n");
      try {
        data = JSON.parse(data as string);
      } catch {
        /* keep raw text */
      }
      if (event === "final") final = data as ChatResult;
      onEvent(event, data);
    }
  }
  return final;
}
