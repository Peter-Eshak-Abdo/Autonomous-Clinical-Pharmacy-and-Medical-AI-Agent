import { FileText } from "lucide-react";
import type { Source } from "../types";

export function SourceBadge({ s, index }: { s: Source; index: number }) {
  const pct = Math.round(s.similarity * 100);
  const tone = s.similarity >= 0.6 ? "bg-emerald-500" : s.similarity >= 0.45 ? "bg-teal-500" : "bg-amber-500";
  return (
    <div className="group relative rounded-lg border border-slate-800 bg-slate-900/70 p-2 text-xs" title={s.snippet}>
      <div className="flex items-center gap-1.5">
        <span className="rounded bg-slate-800 px-1 font-mono text-[10px] text-teal-300">S{index}</span>
        <FileText className="h-3 w-3 text-slate-400" />
        <span className="truncate font-medium text-slate-100">{s.title}</span>
      </div>
      <div className="mt-1 truncate text-[11px] text-slate-400">
        {s.section} · <span className="font-mono">{s.source}</span>
      </div>
      <div className="mt-1.5 flex items-center gap-2">
        <div className="h-1.5 flex-1 rounded bg-slate-800">
          <div className={`h-1.5 rounded ${tone}`} style={{ width: `${pct}%` }} />
        </div>
        <span className="font-mono text-[11px] text-slate-300">{s.similarity.toFixed(3)}</span>
      </div>
    </div>
  );
}
