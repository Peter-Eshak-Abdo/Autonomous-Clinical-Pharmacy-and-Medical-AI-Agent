import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, Bot, Loader2, Plus, Send, User } from "lucide-react";
import { streamChat } from "../api";
import type { Alert, ChatResult, ContextStats, PatientSummary, PromptMode, SafetyInfo, Source, ToolResult, Usage } from "../types";
import { GRAPH_NODES, NodeStepper, type NodeState } from "./NodeStepper";
import { SourceBadge } from "./SourceBadge";
import { ToolCallCard } from "./ToolCallCard";
import { UsageMeter } from "./UsageMeter";

interface Msg {
  role: "user" | "assistant";
  content: string;
  result?: ChatResult;
}

const MODES: { id: PromptMode; label: string }[] = [
  { id: "cot", label: "Chain-of-Thought" },
  { id: "few_shot", label: "Few-Shot" },
  { id: "one_shot", label: "One-Shot" },
  { id: "zero_shot", label: "Zero-Shot" },
];

const EXAMPLES = [
  { text: "Is ibuprofen 400 mg three times daily safe for this patient?", patient: "P003" },
  { text: "What are the risks of starting ranolazine 500 mg twice daily for this patient?", patient: "P005" },
  { text: "هل يوجد تداخل دوائي بين الوارفارين والأميودارون؟", patient: "" },
  { text: "Calculate the amoxicillin dose: 90 mg/kg/day divided twice daily, max 4000 mg/day.", patient: "P012" },
  { text: "Calculate CrCl and tell me if metformin needs adjustment.", patient: "P002" },
  { text: "Top reported adverse reactions and recalls for atorvastatin", patient: "" },
];

const isArabic = (t: string) => /[؀-ۿ]/.test(t);

export function CopilotTab({ patients, threshold }: { patients: PatientSummary[]; threshold: number }) {
  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [patient, setPatient] = useState("");
  const [mode, setMode] = useState<PromptMode>("cot");
  const [threadId, setThreadId] = useState<string | undefined>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [nodeStates, setNodeStates] = useState<Record<string, NodeState>>({});
  const [visits, setVisits] = useState<Record<string, number>>({});
  const [tools, setTools] = useState<ToolResult[]>([]);
  const [sources, setSources] = useState<Source[]>([]);
  const [safety, setSafety] = useState<SafetyInfo | null>(null);
  const [usage, setUsage] = useState<Usage | null>(null);
  const [ctx, setCtx] = useState<ContextStats | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, busy]);

  const reset = () => {
    setNodeStates({}); setVisits({}); setTools([]); setSources([]); setSafety(null); setAlerts([]);
  };

  async function send(text?: string, patientOverride?: string) {
    const message = (text ?? input).trim();
    const pid = patientOverride ?? patient;
    if (!message || busy) return;
    setInput("");
    setError(null);
    reset();
    setBusy(true);
    setMessages((m) => [...m, { role: "user", content: message }]);
    try {
      const final = await streamChat(
        { message, thread_id: threadId, patient_id: pid || undefined, prompt_mode: mode },
        {
          onEvent: (event, data) => {
            const d = data as Record<string, unknown>;
            if (event === "start") setThreadId(d.thread_id as string);
            if (event === "node_start") {
              const n = d.node as string;
              setNodeStates((s) => ({ ...s, [n]: "active" }));
              setVisits((v) => ({ ...v, [n]: (v[n] ?? 0) + 1 }));
            }
            if (event === "node_end") setNodeStates((s) => ({ ...s, [d.node as string]: "done" }));
            if (event === "tool") setTools((t) => [...t, data as ToolResult]);
            if (event === "sources")
              setSources((prev) => {
                const map = new Map(prev.map((s) => [s.chunk_id, s]));
                for (const s of data as Source[]) if (!map.has(s.chunk_id) || map.get(s.chunk_id)!.similarity < s.similarity) map.set(s.chunk_id, s);
                return [...map.values()].sort((a, b) => b.similarity - a.similarity);
              });
            if (event === "safety") { setSafety(data as SafetyInfo); setAlerts((data as SafetyInfo).alerts ?? []); }
            if (event === "usage") setUsage(data as Usage);
            if (event === "context") setCtx(data as ContextStats);
            if (event === "error") setError((d.detail as string) ?? "stream error");
          },
        },
      );
      if (final) {
        setMessages((m) => [...m, { role: "assistant", content: final.answer, result: final }]);
        setUsage(final.token_usage);
        setCtx(final.context_stats);
        setSources(final.sources);
        setTools(final.tool_results);
        setAlerts(final.alerts);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const selected = patients.find((p) => p.patient_id === patient);

  return (
    <div className="grid h-full min-h-0 grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_380px]">
      {/* chat column */}
      <div className="flex min-h-0 flex-col rounded-xl border border-slate-800 bg-slate-900/40">
        <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 p-3 text-sm">
          <select value={patient} onChange={(e) => setPatient(e.target.value)}
            className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-slate-100">
            <option value="">No patient context</option>
            {patients.map((p) => (
              <option key={p.patient_id} value={p.patient_id}>
                {p.patient_id} · {p.display_name} · {p.age_years}y {p.sex[0].toUpperCase()} · eGFR {p.egfr_ml_min_1_73m2 ?? "—"}
              </option>
            ))}
          </select>
          <div className="flex overflow-hidden rounded-md border border-slate-700">
            {MODES.map((m) => (
              <button key={m.id} onClick={() => setMode(m.id)}
                className={`px-2.5 py-1.5 text-xs ${mode === m.id ? "bg-teal-600 text-white" : "bg-slate-900 text-slate-300 hover:bg-slate-800"}`}>
                {m.label}
              </button>
            ))}
          </div>
          <button onClick={() => { setMessages([]); setThreadId(undefined); reset(); setUsage(null); setCtx(null); }}
            className="ml-auto flex items-center gap-1 rounded-md border border-slate-700 px-2 py-1.5 text-xs text-slate-300 hover:bg-slate-800">
            <Plus className="h-3.5 w-3.5" /> New thread
          </button>
        </div>
        {selected && (
          <div className="border-b border-slate-800 bg-slate-900/60 px-3 py-2 text-xs text-slate-400">
            <span className="text-slate-200">{selected.notes}</span>
            {selected.allergies.length > 0 && <span className="ml-2 text-red-300">Allergies: {selected.allergies.join(", ")}</span>}
          </div>
        )}
        <div className="scroll-thin min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
          {messages.length === 0 && (
            <div className="mx-auto max-w-2xl space-y-3 pt-6 text-center">
              <Bot className="mx-auto h-10 w-10 text-teal-400" />
              <h2 className="text-lg font-semibold text-slate-100">Clinical Pharmacy Copilot</h2>
              <p className="text-sm text-slate-400">Prescription safety, interactions, renal & paediatric dosing, FDA safety data and guideline search — every answer cites its evidence.</p>
              <div className="grid gap-2 pt-2 sm:grid-cols-2">
                {EXAMPLES.map((e) => (
                  <button key={e.text} dir={isArabic(e.text) ? "rtl" : "ltr"}
                    onClick={() => { setPatient(e.patient); void send(e.text, e.patient); }}
                    className="rounded-lg border border-slate-800 bg-slate-900/70 p-2 text-left text-xs text-slate-300 hover:border-teal-600">
                    {e.patient && <span className="mr-1 rounded bg-slate-800 px-1 font-mono text-teal-300">{e.patient}</span>}
                    {e.text}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`flex gap-3 ${m.role === "user" ? "justify-end" : ""}`}>
              {m.role === "assistant" && <Bot className="mt-1 h-5 w-5 shrink-0 text-teal-400" />}
              <div dir={isArabic(m.content) ? "rtl" : "ltr"}
                className={`max-w-[85%] rounded-xl px-4 py-3 ${m.role === "user" ? "bg-teal-700/40 text-slate-100" : "border border-slate-800 bg-slate-900/80"}`}>
                {m.role === "user" ? <p className="text-sm whitespace-pre-wrap">{m.content}</p> : (
                  <div className="prose-med"><ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown></div>
                )}
                {m.result && (
                  <div className="mt-2 flex flex-wrap gap-1.5 text-[10px] text-slate-400" dir="ltr">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5">intent: {m.result.intent}</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5">score {m.result.safety_score}</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5">loops {m.result.loop_count}</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5">{m.result.tool_results.length} tool calls</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5">{m.result.sources.length} sources</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5">{m.result.token_usage.total_tokens} tokens · ${m.result.token_usage.cost_usd.toFixed(5)}</span>
                  </div>
                )}
              </div>
              {m.role === "user" && <User className="mt-1 h-5 w-5 shrink-0 text-slate-400" />}
            </div>
          ))}
          {busy && <div className="flex items-center gap-2 text-sm text-slate-400"><Loader2 className="h-4 w-4 animate-spin" /> Agent working…</div>}
          {error && <div className="rounded-lg border border-red-500/40 bg-red-500/10 p-2 text-sm text-red-300">{error}</div>}
          <div ref={endRef} />
        </div>
        <form onSubmit={(e) => { e.preventDefault(); void send(); }} className="flex gap-2 border-t border-slate-800 p-3">
          <input value={input} onChange={(e) => setInput(e.target.value)} dir={isArabic(input) ? "rtl" : "ltr"}
            placeholder="Ask in English or Arabic… e.g. Is clarithromycin safe for P020?"
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-teal-500" />
          <button disabled={busy || !input.trim()} className="flex items-center gap-1 rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white disabled:opacity-40">
            <Send className="h-4 w-4" /> Send
          </button>
        </form>
      </div>

      {/* live inspector column */}
      <aside className="scroll-thin min-h-0 space-y-3 overflow-y-auto">
        <NodeStepper states={nodeStates} visits={visits} loopCount={safety?.loop_count ?? 0} threshold={threshold} />
        <UsageMeter usage={usage} ctx={ctx} score={safety?.safety_score ?? null} threshold={threshold} />
        {alerts.length > 0 && (
          <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-3 text-xs">
            <div className="mb-1 flex items-center gap-1 font-semibold text-red-300"><AlertTriangle className="h-3.5 w-3.5" /> High-severity alerts</div>
            <ul className="space-y-1">
              {alerts.map((a, i) => (
                <li key={i}><span className="font-semibold uppercase text-red-200">{a.severity}</span> · <span className="text-slate-200">{a.title}</span></li>
              ))}
            </ul>
          </div>
        )}
        {safety && safety.evidence_gaps.length > 0 && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/5 p-3 text-xs text-amber-200">
            <div className="mb-1 font-semibold">Evidence gaps ({safety.loop_requested ? "looping back" : "final"})</div>
            <ul className="list-disc space-y-0.5 pl-4">{safety.evidence_gaps.map((g, i) => <li key={i}>{g.detail}</li>)}</ul>
          </div>
        )}
        <section>
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-400">MCP tool calls ({tools.length})</h3>
          <div className="space-y-1.5">{tools.map((t, i) => <ToolCallCard key={i} r={t} />)}</div>
        </section>
        <section>
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-400">ChromaDB sources ({sources.length})</h3>
          <div className="space-y-1.5">{sources.slice(0, 8).map((s, i) => <SourceBadge key={s.chunk_id} s={s} index={i + 1} />)}</div>
        </section>
        <p className="text-[10px] text-slate-500">Graph nodes: {GRAPH_NODES.length} · thread {threadId?.slice(0, 8) ?? "—"}</p>
      </aside>
    </div>
  );
}
