"""MedGuard LangGraph agent.

START → context_guard ─┬─(guardrail)──────────────────────────────────────────────┐
                       └→ intent_router ─┬→ rag_retriever ───────────┐             │
                                         ├→ mcp_tool_agent ──────────┼→ clinical_safety_evaluator
                                         └→ hybrid_clinical_pipeline ┘        │
              (score < 75 and loops < 2: back to rag_retriever / mcp_tool_agent / hybrid)   │
                                                         else → final_synthesizer → END ◄─┘
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import BaseModel, Field

from backend.clinical_nlp import (
    check_guardrails,
    detect_language,
    extract_entities,
    normalize_arabic,
    proposed_dose_for,
)
from backend.config import settings
from backend.context_manager import ContextWindowGuard, count_tokens, truncate_to_tokens
from backend.graph_state import RESET, ClinicalAgentState
from backend.llm_factory import TokenCostTracker, get_llm, is_llm_configured, llm_info, model_name
from backend.mcp_client import MCPHub
from backend.prompt_lab import TECHNIQUE_LABELS, build_chain
from backend.rag_store import ClinicalKnowledgeBase

log = logging.getLogger("medguard.graph")

NODE_NAMES = ["context_guard", "intent_router", "rag_retriever", "mcp_tool_agent", "hybrid_clinical_pipeline",
              "clinical_safety_evaluator", "final_synthesizer"]

_usage_tracker: contextvars.ContextVar[TokenCostTracker | None] = contextvars.ContextVar("usage_tracker", default=None)

TOOL_KEYWORDS = ["interact", "safe", "prescrib", "dose", "dosing", "calculat", "crcl", "clearance", "creatinine",
                 "renal", "kidney", "bmi", "bsa", "body surface", "recall", "adverse", "side effect", "faers", "label",
                 "boxed", "contraindicat", "inventory", "stock", "formulary", "available", "rxcui", "rxnorm", "brand",
                 "generic", "audit", "intervention", "mg/kg", "pediatric", "paediatric", "child", "start", "give"]
KNOWLEDGE_KEYWORDS = ["guideline", "what is", "what are", "explain", "mechanism", "why", "how does", "principle",
                      "management", "monitor", "criteria", "protocol", "overview", "risk", "recommend", "beers",
                      "stewardship", "target", "first-line", "first line"]
DISCLAIMER = {
    "en": "_MedGuard is clinical decision support for licensed professionals. It does not replace clinical judgment; "
          "verify against the full prescribing information and the patient's clinician._",
    "ar": "_MedGuard أداة لدعم القرار السريري للمهنيين الصحيين المرخصين، ولا تغني عن الحكم السريري؛ "
          "يرجى التحقق من النشرة الدوائية الكاملة ومراجعة الطبيب المعالج._",
}


class IntentDecision(BaseModel):
    intent: Literal["knowledge", "tools", "hybrid"] = Field(
        description="knowledge = guideline/explanation questions answered from documents; tools = patient data, "
                    "calculations, interaction checks, FDA lookups; hybrid = needs both.")
    reason: str = Field(description="One short sentence explaining the choice.")


def _sig(tool: str, args: dict) -> str:
    return tool + json.dumps(args, sort_keys=True, default=str)


def _profile_from(results: list[dict]) -> dict | None:
    for r in reversed(results):
        if r["tool"] == "get_patient_profile" and r["ok"]:
            return r["output"].get("patient")
    return None


def _strip_norm(q: str) -> str:
    return re.sub(r"\n\[normalized:[^\]]*\]$", "", q)


# ============================================================================ planner
def plan_tool_calls(query: str, entities: dict, patient_id: str | None, profile: dict | None) -> list[tuple[str, dict]]:
    """Deterministic clinical tool planner (used without an LLM, and to guarantee core safety checks)."""
    q = query.lower().replace("[normalized:", "[")
    drugs: list[str] = entities.get("drugs", [])
    calls: list[tuple[str, dict]] = []
    has = lambda *kws: any(k in q for k in kws)  # noqa: E731
    active = [m["drug_name"] for m in (profile or {}).get("medications", [])]

    if patient_id and profile:
        new_drugs = [d for d in drugs if d not in active]
        if new_drugs and has("prescrib", "safe", "start", "give", "add", "initiat", "dose", "dispens", "can ", "ok to",
                             "should", "risk", "instead", "what about", "switch", "alternative", "وصف", "آمن", "امن", "بدلا"):
            for d in new_drugs[:3]:
                calls.append(("audit_prescription_safety", {"patient_id": patient_id, "proposed_drug": d,
                                                            "proposed_dose": proposed_dose_for(query, d)}))
        combo = list(dict.fromkeys(drugs + active))
        if len(combo) >= 2 and (drugs or has("interact", "تداخل", "تفاعل", "medication review", "polypharmacy", "review")):
            calls.append(("check_drug_interactions", {"drug_list": combo}))
        if has("renal", "kidney", "crcl", "creatinine", "clearance", "كلى") and profile.get("age_years", 0) >= 18:
            calls.append(("calculate_creatinine_clearance", {
                "age_years": int(profile["age_years"]), "weight_kg": float(profile["weight_kg"]),
                "serum_creatinine_mg_dl": float(profile["serum_creatinine_mg_dl"]), "sex": profile["sex"]}))
        if has("bmi", "bsa", "body surface", "obes"):
            calls.append(("calculate_bmi_and_bsa", {"weight_kg": float(profile["weight_kg"]), "height_cm": float(profile["height_cm"])}))
    elif len(drugs) >= 2:
        calls.append(("check_drug_interactions", {"drug_list": drugs}))

    if entities.get("mg_per_kg_per_day") and entities.get("max_daily_dose_mg") and drugs:
        weight = (profile or {}).get("weight_kg")
        m = re.search(r"(\d+(?:\.\d+)?)\s*kg\b(?!\s*/)", query, re.I)
        if m:
            weight = float(m.group(1))
        if weight:
            calls.append(("calculate_pediatric_dose", {
                "drug_name": drugs[0], "weight_kg": float(weight), "dose_mg_per_kg_per_day": entities["mg_per_kg_per_day"],
                "frequency_per_day": int(entities.get("frequency_per_day") or 2), "max_daily_dose_mg": entities["max_daily_dose_mg"]}))
    if not patient_id and has("crcl", "creatinine clearance", "cockcroft"):
        age = re.search(r"(\d{2,3})\s*(?:-?\s*year|yo|y/o)", q)
        wt = re.search(r"(\d+(?:\.\d+)?)\s*kg", q)
        scr = re.search(r"(?:scr|creatinine)[^\d]{0,15}(\d+(?:\.\d+)?)", q)
        sex = "female" if has("female", "woman") else "male" if has("male", "man") else None
        if age and wt and scr and sex:
            calls.append(("calculate_creatinine_clearance", {"age_years": int(age.group(1)), "weight_kg": float(wt.group(1)),
                                                             "serum_creatinine_mg_dl": float(scr.group(1)), "sex": sex}))
    for d in drugs[:2]:
        if has("adverse", "side effect", "faers", "reported reaction", "آثار جانبية"):
            calls.append(("get_fda_adverse_events", {"drug_name": d, "limit": 10}))
        if has("recall", "سحب"):
            calls.append(("get_fda_drug_recalls", {"drug_name": d, "limit": 5}))
        if has("label", "boxed", "black box", "indication", "contraindicat", "prescribing information"):
            calls.append(("get_fda_drug_label", {"drug_name": d}))
        if has("rxcui", "rxnorm", "normaliz", "normalis", "brand name", "generic name"):
            calls.append(("normalize_drug_rxnorm", {"drug_name": d}))
    for d in drugs[:3]:
        if has("stock", "inventory", "formulary", "available", "in stock", "المخزون", "متوفر"):
            calls.append(("check_pharmacy_inventory", {"drug_name": d}))
    if patient_id and has("log intervention", "log an intervention", "record intervention", "document intervention", "log this"):
        sev = "critical" if "critical" in q else "high" if "high" in q else "moderate"
        rec = re.search(r"recommend(?:ation)?[:\s]+(.+)$", query, re.I)
        calls.append(("log_clinical_intervention", {"patient_id": patient_id, "pharmacist_note": _strip_norm(query)[:500],
                                                    "severity": sev, "recommendation": (rec.group(1) if rec else "See MedGuard safety findings")[:500]}))
    # de-duplicate, keep order
    seen, out = set(), []
    for t, a in calls:
        s = _sig(t, a)
        if s not in seen:
            seen.add(s)
            out.append((t, a))
    return out


# ============================================================================ agent
class ClinicalAgent:
    def __init__(self, hub: MCPHub, kb: ClinicalKnowledgeBase, llm: BaseChatModel | None = None,
                 checkpointer: Any | None = None, use_llm: bool | None = None):
        self.hub = hub
        self.kb = kb
        if use_llm is None:
            use_llm = is_llm_configured()
        self.llm = llm if llm is not None else (get_llm(with_fallbacks=True) if use_llm else None)
        self.guard = ContextWindowGuard()
        self.checkpointer = checkpointer or InMemorySaver()
        self.graph = self.build_graph().compile(checkpointer=self.checkpointer)

    # ---------------------------------------------------------------- graph
    def build_graph(self) -> StateGraph:
        g = StateGraph(ClinicalAgentState)
        g.add_node("context_guard", self.context_guard)
        g.add_node("intent_router", self.intent_router)
        g.add_node("rag_retriever", self.rag_retriever)
        g.add_node("mcp_tool_agent", self.mcp_tool_agent)
        g.add_node("hybrid_clinical_pipeline", self.hybrid_clinical_pipeline)
        g.add_node("clinical_safety_evaluator", self.clinical_safety_evaluator)
        g.add_node("final_synthesizer", self.final_synthesizer)
        g.add_edge(START, "context_guard")
        g.add_conditional_edges("context_guard", route_after_guard, ["intent_router", "final_synthesizer"])
        g.add_conditional_edges("intent_router", route_by_intent, ["rag_retriever", "mcp_tool_agent", "hybrid_clinical_pipeline"])
        for n in ("rag_retriever", "mcp_tool_agent", "hybrid_clinical_pipeline"):
            g.add_edge(n, "clinical_safety_evaluator")
        g.add_conditional_edges("clinical_safety_evaluator", route_after_safety,
                                ["rag_retriever", "mcp_tool_agent", "hybrid_clinical_pipeline", "final_synthesizer"])
        g.add_edge("final_synthesizer", END)
        return g

    # ---------------------------------------------------------------- nodes
    async def context_guard(self, state: ClinicalAgentState, config: RunnableConfig) -> dict:
        query = state["query"]
        lang = detect_language(query)
        normalized = normalize_arabic(query)
        entities = extract_entities(normalized)
        prev = state.get("entities") or {}
        if not entities["drugs"] and prev.get("drugs") and len(query.split()) <= 25 and not check_guardrails(query):
            entities["drugs"] = prev["drugs"]
            entities["inherited_drugs"] = True
        patient_id = entities.get("patient_id") or state.get("patient_id")
        guardrail = check_guardrails(query)
        msgs = state.get("messages", [])
        fitted, stats = await self.guard.afit(msgs, llm=self.llm)
        update: dict[str, Any] = {
            "language": lang, "normalized_query": normalized, "entities": entities, "patient_id": patient_id,
            "guardrail": guardrail, "context_stats": stats.as_dict(), "node_trace": ["context_guard"],
        }
        if stats.strategy != "none":
            update["messages"] = [RemoveMessage(id=REMOVE_ALL_MESSAGES)] + fitted
        return update

    async def intent_router(self, state: ClinicalAgentState, config: RunnableConfig) -> dict:
        q = state["normalized_query"].lower()
        ents = state.get("entities", {})
        if self.llm is not None:
            try:
                decider = self.llm.with_structured_output(IntentDecision)
                d: IntentDecision = await decider.ainvoke([
                    SystemMessage(content="Route a clinical pharmacy question. Patient-specific questions, calculations, "
                                          "drug-interaction checks, FDA label/adverse event/recall/inventory lookups need tools; "
                                          "general guideline questions need knowledge; if both evidence types help, choose hybrid."),
                    HumanMessage(content=f"Question: {state['normalized_query']}\nPatient selected: {state.get('patient_id') or 'none'}\n"
                                         f"Drugs detected: {ents.get('drugs')}"),
                ], config=config)
                return {"intent": d.intent, "intent_reason": f"LLM router: {d.reason}", "node_trace": ["intent_router"]}
            except Exception as exc:  # noqa: BLE001
                log.warning("LLM intent routing failed, using rules: %s", exc)
        has_tool = bool(state.get("patient_id")) or any(k in q for k in TOOL_KEYWORDS)
        has_know = any(k in q for k in KNOWLEDGE_KEYWORDS) or (bool(ents.get("drugs")) and not state.get("patient_id"))
        calc_only = any(k in q for k in ("calculat", "bmi", "bsa", "mg/kg")) and not any(k in q for k in KNOWLEDGE_KEYWORDS)
        if calc_only:
            intent, why = "tools", "calculation request"
        elif has_tool and has_know:
            intent, why = "hybrid", "needs patient/tool data and guideline/label evidence"
        elif has_tool:
            intent, why = "tools", "patient-specific or tool keywords detected"
        else:
            intent, why = "knowledge", "general clinical knowledge question"
        return {"intent": intent, "intent_reason": f"Rule router: {why}", "node_trace": ["intent_router"]}

    async def _retrieve(self, state: ClinicalAgentState) -> list[dict]:
        loop = state.get("loop_count", 0)
        query = state["normalized_query"]
        drugs = state.get("entities", {}).get("drugs", [])
        threshold = max(0.20, settings.rag_score_threshold - 0.05 * loop)
        found = []
        found += self.kb.search(query, k=settings.rag_top_k + 3 * loop, threshold=threshold)
        gap_drugs = [g["drug"] for g in state.get("evidence_gaps", []) if g.get("type") == "rag" and g.get("drug")]
        for d in list(dict.fromkeys(gap_drugs + drugs))[:4]:
            found += self.kb.search(f"{d} {_strip_norm(query)}", k=3, threshold=threshold, drug_name=d)
            if loop and d in gap_drugs:
                found += self.kb.search(f"{d} drug interactions warnings dosing", k=4, threshold=threshold)
        return [s.model_dump() for s in found]

    async def rag_retriever(self, state: ClinicalAgentState, config: RunnableConfig) -> dict:
        srcs = await self._retrieve(state)
        return {"retrieved_sources": srcs, "node_trace": ["rag_retriever"]}

    async def _run_calls(self, calls: list[tuple[str, dict]], loop: int) -> list[dict]:
        results = []
        for tool, args in calls:
            r = await self.hub.call(tool, args)
            r["loop"] = loop
            results.append(r)
        return results

    async def _llm_tool_loop(self, state: ClinicalAgentState, config: RunnableConfig) -> list[dict]:
        tools = self.hub.all_tools()
        llm = self.llm.bind_tools(tools)
        msgs: list[Any] = [
            SystemMessage(content="You are a clinical pharmacist agent with MCP tools. Call the tools needed to gather "
                                  "evidence for the question (patient profile first if a patient is referenced). Do not answer "
                                  "the question yourself; when you have enough data reply with the single word DONE."),
            HumanMessage(content=f"Question: {state['normalized_query']}\nPatient ID: {state.get('patient_id') or 'none'}\n"
                                 f"Detected drugs: {state.get('entities', {}).get('drugs')}"),
        ]
        results: list[dict] = []
        for _ in range(4):
            ai: AIMessage = await llm.ainvoke(msgs, config=config)
            msgs.append(ai)
            if not ai.tool_calls:
                break
            for tc in ai.tool_calls:
                r = await self.hub.call(tc["name"], tc["args"])
                r["loop"] = state.get("loop_count", 0)
                r["requested_by"] = "llm"
                results.append(r)
                msgs.append(ToolMessage(content=truncate_to_tokens(json.dumps(r["output"], default=str), 1500), tool_call_id=tc["id"]))
        return results

    async def _tools(self, state: ClinicalAgentState, config: RunnableConfig) -> list[dict]:
        loop = state.get("loop_count", 0)
        done = {_sig(r["tool"], r["args"]) for r in state.get("tool_results", [])}
        attempts: dict[str, int] = {}
        for r in state.get("tool_results", []):
            attempts[_sig(r["tool"], r["args"])] = attempts.get(_sig(r["tool"], r["args"]), 0) + 1
        if loop > 0:
            calls = [(g["action"]["tool"], g["action"]["args"]) for g in state.get("evidence_gaps", [])
                     if g.get("type") == "tool" and g.get("action")]
            calls = [(t, a) for t, a in calls if attempts.get(_sig(t, a), 0) < 2]
            return await self._run_calls(calls, loop)
        results: list[dict] = []
        pid = state.get("patient_id")
        profile = None
        if pid:
            r = await self.hub.call("get_patient_profile", {"patient_id_or_name": pid})
            r["loop"] = loop
            results.append(r)
            profile = r["output"].get("patient") if r["ok"] else None
        if self.llm is not None:
            try:
                llm_results = await self._llm_tool_loop(state, config)
                results += [r for r in llm_results if _sig(r["tool"], r["args"]) not in {_sig(x["tool"], x["args"]) for x in results}]
            except Exception as exc:  # noqa: BLE001
                log.warning("LLM tool loop failed, using deterministic planner: %s", exc)
        planned = plan_tool_calls(state["normalized_query"], state.get("entities", {}), pid, profile)
        executed = done | {_sig(r["tool"], r["args"]) for r in results}
        results += await self._run_calls([(t, a) for t, a in planned if _sig(t, a) not in executed], loop)
        if not results and state.get("entities", {}).get("drugs"):
            results += await self._run_calls([("get_fda_drug_label", {"drug_name": state["entities"]["drugs"][0]})], loop)
        return results

    async def mcp_tool_agent(self, state: ClinicalAgentState, config: RunnableConfig) -> dict:
        return {"tool_results": await self._tools(state, config), "node_trace": ["mcp_tool_agent"]}

    async def hybrid_clinical_pipeline(self, state: ClinicalAgentState, config: RunnableConfig) -> dict:
        srcs, tools = await asyncio.gather(self._retrieve(state), self._tools(state, config))
        return {"retrieved_sources": srcs, "tool_results": tools, "node_trace": ["hybrid_clinical_pipeline"]}

    async def clinical_safety_evaluator(self, state: ClinicalAgentState, config: RunnableConfig) -> dict:
        score, breakdown, gaps, alerts = evaluate_evidence(state)
        loop = state.get("loop_count", 0)
        loop_requested = score < settings.safety_threshold and loop < settings.max_safety_loops and bool(gaps)
        return {"safety_score": score, "safety_breakdown": breakdown, "evidence_gaps": gaps, "alerts": alerts,
                "loop_requested": loop_requested, "loop_count": loop + 1 if loop_requested else loop,
                "node_trace": ["clinical_safety_evaluator"]}

    async def final_synthesizer(self, state: ClinicalAgentState, config: RunnableConfig) -> dict:
        lang = state.get("language", "en")
        if state.get("guardrail"):
            answer = state["guardrail"]["message"]
            return {"final_answer": answer, "messages": [AIMessage(content=answer)], "intent": "guardrail",
                    "node_trace": ["final_synthesizer"]}
        sources = state.get("retrieved_sources", [])[:8]
        tools = state.get("tool_results", [])
        alerts = state.get("alerts", [])
        low = state.get("safety_score", 0) < settings.safety_threshold
        footer = render_footer(sources, tools, state, lang)
        if self.llm is None:
            body = render_evidence_report(state)
            answer = body + "\n\n" + footer
            return {"final_answer": answer, "messages": [AIMessage(content=answer)], "node_trace": ["final_synthesizer"]}
        evidence_blocks = []
        profile = _profile_from(tools)
        if profile:
            from backend.prompt_lab import patient_context_text

            evidence_blocks.append("PATIENT PROFILE: " + patient_context_text(profile))
        if alerts:
            evidence_blocks.append("HIGH-SEVERITY ALERTS: " + json.dumps(alerts, ensure_ascii=False))
        for r in tools:
            if r["tool"] == "get_patient_profile":
                continue
            evidence_blocks.append(f"TOOL {r['server']}.{r['tool']}({json.dumps(r['args'], ensure_ascii=False)}) -> "
                                   + json.dumps(r["output"], ensure_ascii=False, default=str))
        for i, s in enumerate(sources, 1):
            evidence_blocks.append(f"[S{i}] {s['title']} — {s['section']} (similarity {s['similarity']}): {s['text']}")
        packed, pack_stats = ContextWindowGuard.pack_evidence(evidence_blocks)
        history = [m for m in state.get("messages", [])[:-1] if isinstance(m, (HumanMessage, AIMessage))][-4:]
        hist_txt = "\n".join(f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {truncate_to_tokens(str(m.content), 200)}" for m in history)
        context = ("Earlier conversation:\n" + hist_txt + "\n\n" if hist_txt else "") + "EVIDENCE (cite [S#] for documents):\n" + "\n\n".join(packed)
        mode = state.get("prompt_mode") or "cot"
        question = _strip_norm(state["query"]) + ("\n(Answer in Arabic.)" if lang == "ar" else "")
        try:
            result = await build_chain(mode, self.llm).ainvoke({"question": question, "context": context}, config=config)
            body = render_assessment(result.model_dump(), lang, mode, low)
        except Exception as exc:  # noqa: BLE001
            log.error("LLM synthesis failed: %s", exc)
            body = f"> LLM synthesis failed ({type(exc).__name__}); showing the verified evidence report instead.\n\n" + render_evidence_report(state)
        if alerts:
            body = render_alerts(alerts, lang) + "\n\n" + body
        answer = body + "\n\n" + footer
        ctx = dict(state.get("context_stats") or {})
        ctx["evidence_pack"] = pack_stats
        return {"final_answer": answer, "messages": [AIMessage(content=answer)], "context_stats": ctx,
                "node_trace": ["final_synthesizer"]}

    # ---------------------------------------------------------------- runners
    def _input(self, message: str, patient_id: str | None, prompt_mode: str | None) -> dict:
        inp: dict[str, Any] = {
            "messages": [HumanMessage(content=message, id=str(uuid.uuid4()))], "query": message,
            "prompt_mode": prompt_mode or "cot", "loop_count": 0, "loop_requested": False, "evidence_gaps": [],
            "alerts": [], "guardrail": None, "retrieved_sources": [RESET], "tool_results": [RESET], "node_trace": [RESET],
            "final_answer": "", "safety_score": 0.0, "safety_breakdown": {},
        }
        if patient_id:
            inp["patient_id"] = patient_id
        return inp

    @staticmethod
    def _config(thread_id: str, tracker: TokenCostTracker) -> RunnableConfig:
        info = llm_info()
        return {"configurable": {"thread_id": thread_id}, "callbacks": [tracker], "recursion_limit": 40,
                "tags": ["medguard", info["provider"]], "metadata": {"provider": info["provider"], "model": info["model"]}}

    async def run(self, message: str, thread_id: str | None = None, patient_id: str | None = None,
                  prompt_mode: str | None = None) -> dict[str, Any]:
        thread_id = thread_id or str(uuid.uuid4())
        tracker = TokenCostTracker(model=model_name() if self.llm else None)
        token = _usage_tracker.set(tracker)
        try:
            final = await self.graph.ainvoke(self._input(message, patient_id, prompt_mode), self._config(thread_id, tracker))
        finally:
            _usage_tracker.reset(token)
        return self.summarize(final, thread_id, tracker)

    async def stream(self, message: str, thread_id: str | None = None, patient_id: str | None = None,
                     prompt_mode: str | None = None) -> AsyncIterator[dict[str, Any]]:
        """Yield UI events: node_start, node_end, tool, sources, safety, context, usage, final."""
        thread_id = thread_id or str(uuid.uuid4())
        tracker = TokenCostTracker(model=model_name() if self.llm else None)
        token = _usage_tracker.set(tracker)
        try:
            yield {"event": "start", "data": {"thread_id": thread_id, "llm": llm_info(), "mode": "llm" if self.llm else "deterministic"}}
            async for mode, chunk in self.graph.astream(self._input(message, patient_id, prompt_mode),
                                                        self._config(thread_id, tracker), stream_mode=["tasks", "updates"]):
                if mode == "tasks":
                    if "result" not in chunk and chunk.get("name") in NODE_NAMES:
                        yield {"event": "node_start", "data": {"node": chunk["name"]}}
                    continue
                for node, upd in (chunk or {}).items():
                    if node not in NODE_NAMES or not isinstance(upd, dict):
                        continue
                    yield {"event": "node_end", "data": {"node": node, "intent": upd.get("intent"),
                                                         "intent_reason": upd.get("intent_reason"),
                                                         "loop_count": upd.get("loop_count")}}
                    for r in upd.get("tool_results", []) or []:
                        if r != RESET:
                            yield {"event": "tool", "data": r}
                    srcs = [s for s in (upd.get("retrieved_sources") or []) if s != RESET]
                    if srcs:
                        yield {"event": "sources", "data": srcs}
                    if "safety_score" in upd and node == "clinical_safety_evaluator":
                        yield {"event": "safety", "data": {k: upd.get(k) for k in (
                            "safety_score", "safety_breakdown", "evidence_gaps", "loop_count", "loop_requested", "alerts")}}
                    if "context_stats" in upd:
                        yield {"event": "context", "data": upd["context_stats"]}
                    yield {"event": "usage", "data": tracker.usage.as_dict()}
            state = (await self.graph.aget_state({"configurable": {"thread_id": thread_id}})).values
            yield {"event": "final", "data": self.summarize(state, thread_id, tracker)}
        finally:
            _usage_tracker.reset(token)

    @staticmethod
    def summarize(state: dict, thread_id: str, tracker: TokenCostTracker) -> dict[str, Any]:
        return {
            "thread_id": thread_id, "answer": state.get("final_answer", ""), "intent": state.get("intent"),
            "intent_reason": state.get("intent_reason"), "language": state.get("language"),
            "patient_id": state.get("patient_id"), "prompt_mode": state.get("prompt_mode"),
            "safety_score": state.get("safety_score"), "safety_breakdown": state.get("safety_breakdown"),
            "loop_count": state.get("loop_count", 0), "evidence_gaps": state.get("evidence_gaps", []),
            "alerts": state.get("alerts", []), "sources": state.get("retrieved_sources", []),
            "tool_results": state.get("tool_results", []), "entities": state.get("entities", {}),
            "context_stats": state.get("context_stats", {}), "node_trace": state.get("node_trace", []),
            "token_usage": tracker.usage.as_dict(), "llm": llm_info(),
        }


# ============================================================================ routers
def route_after_guard(state: ClinicalAgentState) -> str:
    return "final_synthesizer" if state.get("guardrail") else "intent_router"


def route_by_intent(state: ClinicalAgentState) -> str:
    return {"knowledge": "rag_retriever", "tools": "mcp_tool_agent"}.get(state.get("intent", "hybrid"), "hybrid_clinical_pipeline")


def route_after_safety(state: ClinicalAgentState) -> str:
    if not state.get("loop_requested"):
        return "final_synthesizer"
    kinds = {g["type"] for g in state.get("evidence_gaps", [])}
    if kinds == {"rag"}:
        return "rag_retriever"
    if kinds == {"tool"}:
        return "mcp_tool_agent"
    return "hybrid_clinical_pipeline" if kinds else "final_synthesizer"


# ============================================================================ evaluator
def _mentions(obj: Any, drug: str) -> bool:
    return drug.lower() in json.dumps(obj, default=str).lower()


def _tool_covers(r: dict, drug: str) -> bool:
    """Does a successful tool result provide substantive evidence about `drug`?"""
    o, t = r["output"], r["tool"]
    if t in ("get_fda_drug_label", "get_fda_adverse_events", "get_fda_drug_recalls", "normalize_drug_rxnorm",
             "check_pharmacy_inventory", "calculate_pediatric_dose"):
        return _mentions(r["args"], drug)
    if t == "check_drug_interactions":
        return any(drug in (i["drug_a"], i["drug_b"]) for i in o.get("interactions", []))
    if t == "audit_prescription_safety" and o.get("proposed_drug") == drug:
        # an audit of a drug unknown to the clinic knowledge base is not evidence about that drug
        return not any(f.get("rule") == "non-formulary" for f in o.get("findings", [])) or \
            any(f["type"] not in ("formulary", "duplicate") for f in o.get("findings", []))
    return False


def evaluate_evidence(state: ClinicalAgentState) -> tuple[float, dict, list[dict], list[dict]]:
    """Explainable evidence/safety score (0-100) + gaps that drive the self-evaluation loop."""
    intent = state.get("intent", "hybrid")
    sources = state.get("retrieved_sources", [])
    tools = state.get("tool_results", [])
    drugs = state.get("entities", {}).get("drugs", [])
    pid = state.get("patient_id")
    ok_tools = [r for r in tools if r["ok"]]
    needs_docs = intent in ("knowledge", "hybrid")

    evidence = 30 * min(1.0, len(sources) / 3) if needs_docs else (30.0 if ok_tools else 0.0)
    reliability = 25 * len(ok_tools) / len(tools) if tools else (25.0 if intent == "knowledge" else 0.0)
    covered, uncovered = [], []
    for d in drugs:
        hit = any(s.get("drug_name") == d or d in s.get("text", "").lower() for s in sources) or \
              any(_tool_covers(r, d) for r in ok_tools)
        (covered if hit else uncovered).append(d)
    coverage = 30 * len(covered) / len(drugs) if drugs else (30.0 if (sources or ok_tools) else 0.0)
    profile_ok = any(r["tool"] == "get_patient_profile" and r["ok"] for r in tools)
    patient = 15.0 if (not pid or profile_ok) else 0.0
    score = round(evidence + reliability + coverage + patient, 1)
    breakdown = {"evidence_relevance": round(evidence, 1), "tool_reliability": round(reliability, 1),
                 "drug_coverage": round(coverage, 1), "patient_context": patient}

    attempted = {}
    for r in tools:
        attempted[_sig(r["tool"], r["args"])] = attempted.get(_sig(r["tool"], r["args"]), 0) + 1
    gaps: list[dict] = []
    for d in uncovered:
        gaps.append({"type": "rag", "drug": d, "detail": f"No retrieved document covers {d}"})
        act = {"tool": "get_fda_drug_label", "args": {"drug_name": d}}
        if attempted.get(_sig(act["tool"], act["args"]), 0) < 2:
            gaps.append({"type": "tool", "detail": f"Fetch the FDA label for {d}", "action": act})
    if pid and not profile_ok:
        act = {"tool": "get_patient_profile", "args": {"patient_id_or_name": pid}}
        if attempted.get(_sig(act["tool"], act["args"]), 0) < 2:
            gaps.append({"type": "tool", "detail": f"Patient {pid} profile not loaded", "action": act})
    for r in tools:
        if not r["ok"] and attempted.get(_sig(r["tool"], r["args"]), 0) < 2 and r["tool"] != "get_fda_drug_label":
            gaps.append({"type": "tool", "detail": f"Retry failed tool {r['tool']}", "action": {"tool": r["tool"], "args": r["args"]}})
    if needs_docs and len(sources) < 3 and not uncovered:
        gaps.append({"type": "rag", "detail": "Fewer than 3 relevant documents above threshold — broaden search"})
    # de-duplicate gaps
    seen, uniq = set(), []
    for g in gaps:
        k = json.dumps(g, sort_keys=True)
        if k not in seen:
            seen.add(k)
            uniq.append(g)
    return score, breakdown, uniq, collect_alerts(tools)


def collect_alerts(tools: list[dict]) -> list[dict]:
    alerts, seen = [], set()
    for r in tools:
        if not r["ok"]:
            continue
        o = r["output"]
        items = []
        if r["tool"] == "audit_prescription_safety":
            items = [{"source": "audit", "severity": f["severity"], "title": f"{o.get('proposed_drug')}: {f.get('rule')}",
                      "detail": f.get("recommendation", ""), "verdict": o.get("verdict")}
                     for f in o.get("findings", []) if f["severity"] in ("contraindicated", "major")]
        elif r["tool"] == "check_drug_interactions":
            items = [{"source": "interaction", "severity": i["severity"], "title": f"{i['drug_a']} + {i['drug_b']} ({i['rule']})",
                      "detail": i["management"]} for i in o.get("interactions", []) if i["severity"] in ("contraindicated", "major")]
        elif r["tool"] == "calculate_pediatric_dose" and o.get("capped"):
            items = [{"source": "pediatric", "severity": "major", "title": "Paediatric dose capped", "detail": "; ".join(o.get("alerts", []))}]
        elif r["tool"] == "calculate_creatinine_clearance" and o.get("crcl_ml_min", 999) < 30:
            items = [{"source": "renal", "severity": "major", "title": f"CrCl {o['crcl_ml_min']} mL/min ({o['category']})",
                      "detail": "Renal dose adjustment required for renally cleared drugs."}]
        for it in items:
            key = (it["title"], it["severity"])
            if key not in seen:
                seen.add(key)
                alerts.append(it)
    rank = {"contraindicated": 0, "major": 1}
    return sorted(alerts, key=lambda a: rank.get(a["severity"], 2))


# ============================================================================ rendering
def render_alerts(alerts: list[dict], lang: str) -> str:
    head = "### ⚠️ تنبيهات عالية الخطورة" if lang == "ar" else "### ⚠️ High-severity alerts"
    lines = [head]
    for a in alerts[:10]:
        lines.append(f"- **{a['severity'].upper()}** — **{a['title']}**: {a['detail']}")
    return "\n".join(lines)


def render_assessment(a: dict, lang: str, mode: str, low: bool) -> str:
    L = {"en": ("Answer", "Risk level", "Key findings", "Recommendations", "Reasoning steps", "Confidence"),
         "ar": ("الإجابة", "مستوى الخطورة", "النتائج الرئيسية", "التوصيات", "خطوات الاستدلال", "درجة الثقة")}[lang]
    out = []
    if low:
        out.append("> **LOW EVIDENCE — verify with a clinician.**" if lang == "en" else "> **أدلة غير كافية — يرجى التحقق مع الطبيب.**")
    out += [f"### {L[0]}", a["answer"], f"**{L[1]}:** {a['risk_level']}  ·  **{L[5]}:** {a['confidence']:.0%}  ·  _{TECHNIQUE_LABELS.get(mode, mode)}_"]
    if a.get("key_findings"):
        out += [f"#### {L[2]}"] + [f"- {x}" for x in a["key_findings"]]
    if a.get("recommendations"):
        out += [f"#### {L[3]}"] + [f"- {x}" for x in a["recommendations"]]
    if a.get("reasoning_steps"):
        out += [f"<details><summary>{L[4]}</summary>\n"] + [f"{i}. {x}" for i, x in enumerate(a["reasoning_steps"], 1)] + ["\n</details>"]
    return "\n".join(out)


def render_evidence_report(state: dict) -> str:
    """Deterministic answer used when no LLM is configured: verified evidence only, no generated prose."""
    lang = state.get("language", "en")
    tools = state.get("tool_results", [])
    out = ["> **LLM not configured** — this is MedGuard's verified evidence report (deterministic, no generated text). "
           "Set `LLM_PROVIDER` and an API key in `.env` for a synthesized answer."]
    if state.get("safety_score", 0) < settings.safety_threshold:
        out.append("> **LOW EVIDENCE — verify with a clinician.**")
    alerts = state.get("alerts", [])
    if alerts:
        out.append(render_alerts(alerts, lang))
    for r in tools:
        o = r["output"]
        if not r["ok"]:
            out.append(f"#### ✖ {r['tool']}\n{o.get('error', 'failed') if isinstance(o, dict) else o}")
            continue
        t = r["tool"]
        if t == "get_patient_profile":
            p = o["patient"]
            meds = ", ".join(f"{m['drug_name']} {m['dose']}" for m in p["medications"]) or "none"
            alls = ", ".join(a["allergen"] for a in p["allergies"]) or "NKDA"
            out.append(f"#### Patient {p['patient_id']} — {p['age_years']} y {p['sex']}, {p['weight_kg']} kg\n"
                       f"SCr {p['serum_creatinine_mg_dl']} mg/dL · eGFR {p['egfr_ml_min_1_73m2']} · CrCl {p['computed_crcl_ml_min']} mL/min "
                       f"({p['renal_category']}) · K⁺ {p['potassium_mmol_l']} · INR {p['inr']}\n\n**Allergies:** {alls}\n\n**Active meds:** {meds}")
        elif t == "audit_prescription_safety":
            lines = [f"#### Prescription audit: {o['proposed_drug']} ({o['proposed_dose']}) → **{o['verdict']}**"]
            lines += [f"- **{f['severity']}** [{f['type']}] {f.get('rule', '')}: {f.get('recommendation', '')}" for f in o["findings"]] or ["- No findings"]
            out.append("\n".join(lines))
        elif t == "check_drug_interactions":
            lines = [f"#### Interaction check ({', '.join(o['drugs'])}) — highest: **{o['highest_severity']}**"]
            lines += [f"- **{i['severity']}** {i['drug_a']} + {i['drug_b']}: {i['clinical_effect']} _Management:_ {i['management']}"
                      for i in o["interactions"]] or ["- No clinically significant interactions found in the database."]
            out.append("\n".join(lines))
        elif t == "calculate_creatinine_clearance":
            out.append(f"#### Cockcroft-Gault CrCl: **{o['crcl_ml_min']} mL/min** ({o['category']})")
        elif t == "calculate_pediatric_dose":
            out.append(f"#### Paediatric dose — {o['drug_name']}: {o['final_daily_dose_mg']} mg/day → **{o['dose_per_administration_mg']} mg** "
                       f"× {o['frequency_per_day']}/day" + (" (capped at max)" if o["capped"] else ""))
        elif t == "calculate_bmi_and_bsa":
            out.append(f"#### BMI {o['bmi']} ({o['bmi_category']}) · BSA {o['bsa_m2']} m²")
        elif t == "get_fda_drug_label":
            lab = o["label"]
            parts = [f"#### FDA label — {', '.join(lab.get('generic_names', [])[:1]) or o['drug_name']} ({o['source']})"]
            for sec in ("boxed_warning", "contraindications", "drug_interactions"):
                if lab.get(sec):
                    parts.append(f"**{sec.replace('_', ' ').title()}:** {truncate_to_tokens(lab[sec], 120)}")
            out.append("\n\n".join(parts))
        elif t == "get_fda_adverse_events":
            out.append(f"#### FAERS top reactions — {o['drug_name']} ({o.get('total_reports')} reports)\n" +
                       ", ".join(f"{x['reaction']} ({x['count']})" for x in o["top_reactions"]))
        elif t == "get_fda_drug_recalls":
            out.append(f"#### FDA recalls — {o['drug_name']} ({o['total_recalls']} total)\n" +
                       "\n".join(f"- {x['recall_number']} {x['classification']} {x['report_date']}: {x['reason_for_recall']}" for x in o["recalls"][:5]))
        elif t == "check_pharmacy_inventory":
            item = o.get("item") or {}
            out.append(f"#### Inventory — {o['drug_name']}: " + (f"{item.get('stock_quantity')} in stock ({item.get('strengths')}), {item.get('rx_status')}"
                                                                 if o.get("on_formulary") else o.get("message", "not on formulary")))
        elif t == "normalize_drug_rxnorm":
            out.append(f"#### RxNorm — {o['query']} → RxCUI {o['rxcui']} ({o.get('name')}, {o.get('tty')}); ingredients: "
                       + ", ".join(i["name"] for i in o.get("ingredients", [])))
        elif t == "log_clinical_intervention":
            out.append(f"#### Intervention #{o['intervention_id']} logged for {o['patient_id']} ({o['severity']}) at {o['created_at']}")
    srcs = state.get("retrieved_sources", [])[:5]
    if srcs:
        out.append("#### Most relevant guideline / label excerpts")
        for i, s in enumerate(srcs, 1):
            out.append(f"- [S{i}] **{s['title']} — {s['section']}** (sim {s['similarity']}): {s['snippet'][:300]}…")
    if len(out) == 1:
        out.append("No evidence could be gathered for this question.")
    return "\n\n".join(out)


def render_footer(sources: list[dict], tools: list[dict], state: dict, lang: str) -> str:
    blocks = ["---"]
    src = ["**Sources**" if lang == "en" else "**المصادر**"]
    for i, s in enumerate(sources, 1):
        src.append(f"- [S{i}] {s['title']} — {s['section']} · `{s['source']}` · similarity {s['similarity']}")
    blocks.append("\n".join(src))
    used = sorted({f"{r['server']}.{r['tool']}" for r in tools if r.get("server")})
    if used:
        blocks.append(("**MCP tools used:** " if lang == "en" else "**أدوات MCP المستخدمة:** ") + ", ".join(f"`{u}`" for u in used))
    blocks.append(f"**Evidence score:** {state.get('safety_score', 0)}/100 · loops: {state.get('loop_count', 0)}")
    blocks.append(DISCLAIMER[lang])
    return "\n\n".join(blocks)


# ============================================================================ checkpointer
@asynccontextmanager
async def open_checkpointer(path: str | None = None):
    """AsyncSqliteSaver (persistent multi-turn memory) with InMemorySaver fallback."""
    cm = None
    try:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        cm = AsyncSqliteSaver.from_conn_string(str(path or settings.checkpoint_db))
        saver = await cm.__aenter__()
        await saver.setup()
    except Exception as exc:  # noqa: BLE001
        log.warning("SQLite checkpointer unavailable (%s); using in-memory checkpointer", exc)
        cm = None
    if cm is None:
        yield InMemorySaver(), "InMemorySaver"
        return
    try:
        yield saver, "AsyncSqliteSaver"
    finally:
        await cm.__aexit__(None, None, None)
