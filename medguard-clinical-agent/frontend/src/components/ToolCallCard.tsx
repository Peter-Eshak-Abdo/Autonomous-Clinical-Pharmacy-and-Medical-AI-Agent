import { useState } from "react";
import { ChevronDown, ChevronRight, Server, Wrench } from "lucide-react";
import type { ToolResult } from "../types";

const SERVER_COLORS: Record<string, string> = {
  openfda_rxnorm: "text-sky-300 border-sky-500/40",
  clinical_calculators: "text-violet-300 border-violet-500/40",
  clinic_ehr_pharmacy: "text-emerald-300 border-emerald-500/40",
};

export function ToolCallCard({ r }: { r: ToolResult }) {
  const [open, setOpen] = useState(false);
  const verdict = typeof r.output?.verdict === "string" ? (r.output.verdict as string) : null;
  const color = SERVER_COLORS[r.server ?? ""] ?? "text-slate-300 border-slate-600";
  return (
    <div className={`rounded-lg border bg-slate-900/70 text-xs ${color.split(" ")[1]}`}>
      <button onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 px-2 py-1.5 text-left">
        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
        <Wrench className="h-3.5 w-3.5 text-slate-400" />
        <span className="font-mono text-slate-100">{r.tool}</span>
        {verdict && (
          <span className={`rounded px-1.5 font-semibold ${verdict === "UNSAFE" ? "bg-red-500/20 text-red-300" : verdict === "CAUTION" ? "bg-amber-500/20 text-amber-300" : "bg-emerald-500/20 text-emerald-300"}`}>
            {verdict}
          </span>
        )}
        <span className={`ml-auto rounded px-1.5 ${r.ok ? "bg-emerald-500/15 text-emerald-300" : "bg-red-500/15 text-red-300"}`}>{r.ok ? "ok" : "error"}</span>
        <span className="text-slate-500">{Math.round(r.latency_ms)} ms</span>
      </button>
      {open && (
        <div className="space-y-1 border-t border-slate-800 px-2 py-2">
          <div className={`flex items-center gap-1 ${color.split(" ")[0]}`}>
            <Server className="h-3 w-3" /> {r.server}
            {r.loop ? <span className="ml-2 text-amber-300">loop {r.loop}</span> : null}
            {r.requested_by ? <span className="ml-2 text-slate-400">requested by {r.requested_by}</span> : null}
          </div>
          <div className="text-slate-400">input</div>
          <pre className="scroll-thin max-h-32 overflow-auto rounded bg-slate-950 p-2 text-[11px] text-slate-300">{JSON.stringify(r.args, null, 2)}</pre>
          <div className="text-slate-400">output (raw JSON)</div>
          <pre className="scroll-thin max-h-72 overflow-auto rounded bg-slate-950 p-2 text-[11px] text-slate-300">{JSON.stringify(r.output, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}
