import { CheckCircle2, Circle, Loader2, RotateCcw } from "lucide-react";

export const GRAPH_NODES = [
  { id: "context_guard", label: "Context Guard", hint: "language · entities · guardrails · token budget" },
  { id: "intent_router", label: "Intent Router", hint: "conditional edge" },
  { id: "rag_retriever", label: "RAG Retriever", hint: "ChromaDB semantic search" },
  { id: "mcp_tool_agent", label: "MCP Tool Agent", hint: "3 FastMCP servers" },
  { id: "hybrid_clinical_pipeline", label: "Hybrid Pipeline", hint: "RAG + MCP in parallel" },
  { id: "clinical_safety_evaluator", label: "Safety Evaluator", hint: "score < 75 → loop" },
  { id: "final_synthesizer", label: "Final Synthesizer", hint: "prompt template + sources" },
];

export type NodeState = "idle" | "active" | "done";

export function NodeStepper({ states, visits, loopCount, threshold }: {
  states: Record<string, NodeState>;
  visits: Record<string, number>;
  loopCount: number;
  threshold: number;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
      <div className="mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wide text-slate-400">
        <span>LangGraph execution</span>
        <span className={`flex items-center gap-1 ${loopCount ? "text-amber-300" : "text-slate-500"}`}>
          <RotateCcw className="h-3 w-3" /> safety loops {loopCount}
        </span>
      </div>
      <ol className="space-y-1">
        {GRAPH_NODES.map((n) => {
          const s = states[n.id] ?? "idle";
          const v = visits[n.id] ?? 0;
          return (
            <li
              key={n.id}
              className={`flex items-center gap-2 rounded-md px-2 py-1 text-xs transition ${
                s === "active" ? "bg-teal-500/15 text-teal-200 ring-1 ring-teal-500/50" : s === "done" ? "text-slate-200" : "text-slate-500"
              }`}
            >
              {s === "active" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-teal-300" />
              ) : s === "done" ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Circle className="h-3.5 w-3.5" />
              )}
              <span className="font-medium">{n.label}</span>
              {v > 1 && <span className="rounded bg-amber-500/20 px-1 text-[10px] text-amber-300">×{v}</span>}
              <span className="ml-auto hidden text-[10px] text-slate-500 xl:inline">
                {n.id === "clinical_safety_evaluator" ? `score < ${threshold} → loop` : n.hint}
              </span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
