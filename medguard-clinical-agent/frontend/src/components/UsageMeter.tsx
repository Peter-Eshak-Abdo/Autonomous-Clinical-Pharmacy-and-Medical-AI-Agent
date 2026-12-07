import { Coins, Gauge, Hash } from "lucide-react";
import type { ContextStats, Usage } from "../types";

export function UsageMeter({ usage, ctx, score, threshold }: { usage: Usage | null; ctx: ContextStats | null; score: number | null; threshold: number }) {
  const util = ctx?.utilisation ?? (ctx?.tokens_after && ctx?.budget ? ctx.tokens_after / ctx.budget : 0);
  return (
    <div className="grid grid-cols-2 gap-2 text-xs">
      <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2">
        <div className="flex items-center gap-1 text-slate-400"><Hash className="h-3 w-3" /> Tokens</div>
        <div className="mt-1 font-mono text-slate-100">{usage?.total_tokens ?? 0}</div>
        <div className="text-[10px] text-slate-500">prompt {usage?.prompt_tokens ?? 0} · completion {usage?.completion_tokens ?? 0} · calls {usage?.calls ?? 0}</div>
      </div>
      <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2">
        <div className="flex items-center gap-1 text-slate-400"><Coins className="h-3 w-3" /> Cost</div>
        <div className="mt-1 font-mono text-slate-100">${(usage?.cost_usd ?? 0).toFixed(6)}</div>
        <div className="text-[10px] text-slate-500">exact usage_metadata × price table</div>
      </div>
      <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2">
        <div className="flex items-center gap-1 text-slate-400"><Gauge className="h-3 w-3" /> Context window</div>
        <div className="mt-1 h-1.5 rounded bg-slate-800">
          <div className={`h-1.5 rounded ${util > 0.9 ? "bg-red-500" : util > 0.6 ? "bg-amber-500" : "bg-teal-500"}`} style={{ width: `${Math.min(100, util * 100)}%` }} />
        </div>
        <div className="mt-1 text-[10px] text-slate-500">
          {ctx?.tokens_after ?? 0}/{ctx?.budget ?? 0} history tokens · {ctx?.strategy ?? "—"}
          {ctx?.evidence_pack ? ` · evidence ${ctx.evidence_pack.tokens_after}/${ctx.evidence_pack.budget}` : ""}
        </div>
      </div>
      <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2">
        <div className="text-slate-400">Evidence / safety score</div>
        <div className={`mt-1 font-mono text-lg ${score === null ? "text-slate-500" : score >= threshold ? "text-emerald-300" : "text-amber-300"}`}>
          {score === null ? "—" : `${score}/100`}
        </div>
        <div className="text-[10px] text-slate-500">threshold {threshold}</div>
      </div>
    </div>
  );
}
