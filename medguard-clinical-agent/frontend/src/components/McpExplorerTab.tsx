import { useEffect, useState } from "react";
import { Loader2, Plug, RefreshCw } from "lucide-react";
import { api } from "../api";
import type { McpServer } from "../types";

export function McpExplorerTab() {
  const [servers, setServers] = useState<McpServer[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    api.tools().then((d) => { setServers(d.servers); setError(null); }).catch((e: Error) => setError(e.message)).finally(() => setLoading(false));
  };
  useEffect(() => { load(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="scroll-thin h-full space-y-4 overflow-y-auto">
      <div className="flex items-center gap-3">
        <p className="text-sm text-slate-400">
          LangGraph agent ⇄ <span className="font-mono text-teal-300">MultiServerMCPClient</span> ⇄ 3 independent FastMCP servers (stdio JSON-RPC). Schemas below are discovered live via <span className="font-mono">tools/list</span>.
        </p>
        <button onClick={load} className="ml-auto flex items-center gap-1 rounded-md border border-slate-700 px-2 py-1 text-xs text-slate-300 hover:bg-slate-800">
          <RefreshCw className="h-3.5 w-3.5" /> Refresh
        </button>
      </div>
      {loading && <Loader2 className="h-5 w-5 animate-spin text-slate-400" />}
      {error && <div className="rounded border border-red-500/40 bg-red-500/10 p-2 text-sm text-red-300">{error}</div>}
      <div className="grid gap-4 xl:grid-cols-3">
        {servers.map((s) => (
          <div key={s.name} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
            <div className="flex items-center gap-2">
              <Plug className="h-4 w-4 text-teal-400" />
              <h3 className="font-mono font-semibold text-slate-100">{s.name}</h3>
              <span className={`ml-auto flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] ${s.status === "connected" ? "bg-emerald-500/15 text-emerald-300" : "bg-red-500/15 text-red-300"}`}>
                <span className={`h-1.5 w-1.5 rounded-full ${s.status === "connected" ? "bg-emerald-400" : "bg-red-400"}`} /> {s.status}
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400">{s.description}</p>
            <p className="mt-1 font-mono text-[11px] text-slate-500">{s.transport} · {s.command}</p>
            {s.error && <p className="mt-1 text-xs text-red-300">{s.error}</p>}
            <div className="mt-3 space-y-2">
              {s.tools.map((t) => (
                <details key={t.name} className="rounded-lg border border-slate-800 bg-slate-950/60 p-2 text-xs">
                  <summary className="cursor-pointer font-mono text-teal-200">@mcp.tool() {t.name}</summary>
                  <p className="mt-1 whitespace-pre-wrap text-slate-400">{t.description}</p>
                  <table className="mt-2 w-full text-[11px]">
                    <thead><tr className="text-left text-slate-500"><th>param</th><th>type</th><th>req</th></tr></thead>
                    <tbody>
                      {Object.entries(t.input_schema.properties ?? {}).map(([k, v]) => (
                        <tr key={k} className="border-t border-slate-800">
                          <td className="py-0.5 font-mono text-slate-200">{k}</td>
                          <td className="text-slate-400">{v.type}{v.items?.type ? `<${v.items.type}>` : ""}</td>
                          <td className="text-slate-400">{t.input_schema.required?.includes(k) ? "✓" : ""}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </details>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
