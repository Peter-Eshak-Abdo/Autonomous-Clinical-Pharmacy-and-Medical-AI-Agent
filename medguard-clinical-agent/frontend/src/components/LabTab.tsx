import { useEffect, useState } from "react";
import { FlaskConical, Loader2, Search } from "lucide-react";
import { api } from "../api";
import type { PatientSummary, PromptPreview, Source, TechniqueResult } from "../types";
import { SourceBadge } from "./SourceBadge";

const CATEGORIES = ["", "diabetes", "renal_dosing", "anticoagulation", "infectious_disease", "cardiovascular", "geriatrics",
  "pharmacology", "pediatrics", "electrolytes", "drug_safety", "fda_label"];

export function LabTab({ patients, llmConfigured }: { patients: PatientSummary[]; llmConfigured: boolean }) {
  // semantic search
  const [query, setQuery] = useState("high blood sugar pill kidney risk");
  const [threshold, setThreshold] = useState(0.3);
  const [k, setK] = useState(6);
  const [category, setCategory] = useState("");
  const [results, setResults] = useState<Source[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchErr, setSearchErr] = useState<string | null>(null);
  // prompt lab
  const [question, setQuestion] = useState("Is it safe to add ibuprofen 400 mg three times daily for knee pain?");
  const [patient, setPatient] = useState("P003");
  const [previews, setPreviews] = useState<PromptPreview[]>([]);
  const [compare, setCompare] = useState<TechniqueResult[]>([]);
  const [running, setRunning] = useState(false);
  const [labErr, setLabErr] = useState<string | null>(null);

  const search = () => {
    setSearching(true);
    api.kbSearch(query, k, threshold, category).then((d) => { setResults(d.results); setSearchErr(null); })
      .catch((e: Error) => setSearchErr(e.message)).finally(() => setSearching(false));
  };
  // live re-query when the threshold slider moves
  useEffect(() => { const t = setTimeout(search, 250); return () => clearTimeout(t); }, [threshold, k, category]); // eslint-disable-line react-hooks/exhaustive-deps

  const preview = () => api.preview(question, patient).then((d) => setPreviews(d.previews)).catch((e: Error) => setLabErr(e.message));
  const run = () => {
    setRunning(true); setLabErr(null); setCompare([]);
    void preview();
    api.compare(question, patient).then((d) => setCompare(d.results)).catch((e: Error) => setLabErr(e.message)).finally(() => setRunning(false));
  };

  return (
    <div className="scroll-thin grid h-full gap-4 overflow-y-auto xl:grid-cols-[420px_minmax(0,1fr)]">
      <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="flex items-center gap-2 font-semibold text-slate-100"><Search className="h-4 w-4 text-teal-400" /> Semantic search (ChromaDB)</h2>
        <p className="text-xs text-slate-400">all-MiniLM-L6-v2 · 384-d · cosine similarity = 1 − distance · chunk 600 / overlap 120</p>
        <form onSubmit={(e) => { e.preventDefault(); search(); }} className="flex gap-2">
          <input value={query} onChange={(e) => setQuery(e.target.value)} className="flex-1 rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm" />
          <button className="rounded-md bg-teal-600 px-3 text-sm text-white">Search</button>
        </form>
        <label className="block text-xs text-slate-400">
          Score threshold: <span className="font-mono text-teal-300">{threshold.toFixed(2)}</span>
          <input type="range" min={0} max={0.9} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="mt-1 w-full accent-teal-500" />
        </label>
        <div className="flex gap-2 text-xs">
          <label className="flex items-center gap-1 text-slate-400">top-k
            <input type="number" min={1} max={20} value={k} onChange={(e) => setK(Number(e.target.value))} className="w-14 rounded border border-slate-700 bg-slate-950 px-1" />
          </label>
          <select value={category} onChange={(e) => setCategory(e.target.value)} className="flex-1 rounded border border-slate-700 bg-slate-950 px-1 py-1">
            {CATEGORIES.map((c) => <option key={c} value={c}>{c || "all categories"}</option>)}
          </select>
        </div>
        {searching && <Loader2 className="h-4 w-4 animate-spin text-slate-400" />}
        {searchErr && <p className="text-xs text-red-300">{searchErr}</p>}
        <p className="text-xs text-slate-500">{results.length} chunk(s) at or above threshold</p>
        <div className="space-y-1.5">
          {results.map((s, i) => (
            <details key={s.chunk_id}>
              <summary className="list-none"><SourceBadge s={s} index={i + 1} /></summary>
              <p className="mt-1 rounded bg-slate-950 p-2 text-[11px] text-slate-300">{s.text}</p>
            </details>
          ))}
        </div>
      </section>

      <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="flex items-center gap-2 font-semibold text-slate-100"><FlaskConical className="h-4 w-4 text-teal-400" /> Prompt Engineering Lab</h2>
        <p className="text-xs text-slate-400">Same question → Zero-Shot vs One-Shot vs Few-Shot vs Chain-of-Thought (ChatPromptTemplate | LLM | PydanticOutputParser).</p>
        <div className="flex flex-wrap gap-2">
          <input value={question} onChange={(e) => setQuestion(e.target.value)} className="min-w-[280px] flex-1 rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm" />
          <select value={patient} onChange={(e) => setPatient(e.target.value)} className="rounded-md border border-slate-700 bg-slate-950 px-2 text-sm">
            <option value="">no patient</option>
            {patients.map((p) => <option key={p.patient_id} value={p.patient_id}>{p.patient_id}</option>)}
          </select>
          <button onClick={() => void preview()} className="rounded-md border border-slate-700 px-3 py-1.5 text-sm text-slate-200 hover:bg-slate-800">Preview prompts</button>
          <button onClick={run} disabled={running || !llmConfigured} title={llmConfigured ? "" : "Configure an LLM key in .env"}
            className="flex items-center gap-1 rounded-md bg-teal-600 px-3 py-1.5 text-sm text-white disabled:opacity-40">
            {running && <Loader2 className="h-4 w-4 animate-spin" />} Run comparison
          </button>
        </div>
        {!llmConfigured && <p className="text-xs text-amber-300">No LLM API key configured — prompt previews and token estimates work; live comparison needs LLM_PROVIDER + key in .env.</p>}
        {labErr && <p className="text-xs text-red-300">{labErr}</p>}
        <div className="grid gap-3 lg:grid-cols-2 2xl:grid-cols-4">
          {(compare.length ? compare.map((c) => c.technique) : previews.map((p) => p.technique)).map((t) => {
            const c = compare.find((x) => x.technique === t);
            const p = previews.find((x) => x.technique === t);
            return (
              <div key={t} className="flex flex-col rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-semibold text-teal-300">{c?.label ?? p?.label}</span>
                  {p && <span className="text-slate-500">{p.message_count} msgs · ~{p.prompt_tokens_estimate} tok</span>}
                </div>
                {c ? (
                  c.error ? <p className="text-red-300">{c.error}</p> : c.output && (
                    <div className="space-y-1.5">
                      <p className="text-slate-200">{c.output.answer}</p>
                      <p><span className="text-slate-500">risk</span> <span className="font-semibold uppercase text-amber-300">{c.output.risk_level}</span> · <span className="text-slate-500">confidence</span> {(c.output.confidence * 100).toFixed(0)}%</p>
                      {c.output.reasoning_steps.length > 0 && (
                        <ol className="list-decimal space-y-0.5 pl-4 text-slate-400">{c.output.reasoning_steps.map((s, i) => <li key={i}>{s}</li>)}</ol>
                      )}
                      <ul className="list-disc pl-4 text-slate-300">{c.output.recommendations.map((s, i) => <li key={i}>{s}</li>)}</ul>
                    </div>
                  )
                ) : p ? (
                  <pre className="scroll-thin max-h-64 overflow-auto whitespace-pre-wrap text-[10px] text-slate-400">
                    {p.messages.map((m) => `[${m.role}] ${m.content.slice(0, 400)}${m.content.length > 400 ? "…" : ""}`).join("\n\n")}
                  </pre>
                ) : null}
                {c && (
                  <div className="mt-auto pt-2 font-mono text-[10px] text-slate-500">
                    {c.prompt_tokens}+{c.completion_tokens}={c.total_tokens} tok · ${c.cost_usd.toFixed(6)} · {c.latency_ms} ms
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
