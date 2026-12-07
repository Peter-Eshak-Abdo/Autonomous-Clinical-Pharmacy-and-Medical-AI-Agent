import { useEffect, useState } from "react";
import { Activity, Database, FlaskConical, MessagesSquare, Plug, ShieldPlus } from "lucide-react";
import { api } from "./api";
import { CopilotTab } from "./components/CopilotTab";
import { LabTab } from "./components/LabTab";
import { McpExplorerTab } from "./components/McpExplorerTab";
import type { Health, PatientSummary } from "./types";

type Tab = "copilot" | "mcp" | "lab";

export default function App() {
  const [tab, setTab] = useState<Tab>("copilot");
  const [health, setHealth] = useState<Health | null>(null);
  const [patients, setPatients] = useState<PatientSummary[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch((e: Error) => setError(`Backend unreachable: ${e.message}. Start it with: uvicorn backend.main:app --port 8000`));
    api.patients().then((d) => setPatients(d.patients)).catch(() => undefined);
  }, []);

  const tabs: { id: Tab; label: string; icon: typeof Activity }[] = [
    { id: "copilot", label: "Clinical Agent Copilot", icon: MessagesSquare },
    { id: "mcp", label: "MCP Servers & Tools", icon: Plug },
    { id: "lab", label: "Semantic Search & Prompt Lab", icon: FlaskConical },
  ];
  const mcpUp = health ? Object.values(health.mcp.servers).filter((s) => s === "connected").length : 0;

  return (
    <div className="flex h-full flex-col">
      <header className="flex flex-wrap items-center gap-4 border-b border-slate-800 bg-slate-950/90 px-5 py-3">
        <div className="flex items-center gap-2">
          <ShieldPlus className="h-6 w-6 text-teal-400" />
          <div>
            <h1 className="text-base font-semibold text-slate-50">MedGuard</h1>
            <p className="text-[11px] text-slate-500">Autonomous Clinical Pharmacy & Medication-Safety Agent</p>
          </div>
        </div>
        <nav className="flex gap-1">
          {tabs.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm ${tab === t.id ? "bg-slate-800 text-teal-300" : "text-slate-400 hover:text-slate-200"}`}>
              <t.icon className="h-4 w-4" /> {t.label}
            </button>
          ))}
        </nav>
        {health && (
          <div className="ml-auto flex flex-wrap items-center gap-2 text-[11px]">
            <span className={`rounded-full px-2 py-0.5 ${health.llm.configured ? "bg-emerald-500/15 text-emerald-300" : "bg-amber-500/15 text-amber-300"}`}>
              LLM: {health.llm.provider} · {health.llm.model ?? "—"} {health.llm.configured ? "" : "(no key → evidence mode)"}
            </span>
            <span className={`rounded-full px-2 py-0.5 ${mcpUp === 3 ? "bg-emerald-500/15 text-emerald-300" : "bg-red-500/15 text-red-300"}`}>MCP {mcpUp}/3 · {health.mcp.tools} tools</span>
            <span className="flex items-center gap-1 rounded-full bg-slate-800 px-2 py-0.5 text-slate-300"><Database className="h-3 w-3" /> {health.kb.chunks} chunks · {health.db.patients} patients</span>
            <span className="rounded-full bg-slate-800 px-2 py-0.5 text-slate-300">{health.checkpointer}{health.langsmith_tracing ? " · LangSmith" : ""}</span>
          </div>
        )}
      </header>
      {error && <div className="border-b border-red-500/30 bg-red-500/10 px-5 py-2 text-sm text-red-300">{error}</div>}
      <main className="min-h-0 flex-1 p-4">
        {tab === "copilot" && <CopilotTab patients={patients} threshold={health?.graph.safety_threshold ?? 75} />}
        {tab === "mcp" && <McpExplorerTab />}
        {tab === "lab" && <LabTab patients={patients} llmConfigured={health?.llm.configured ?? false} />}
      </main>
    </div>
  );
}
