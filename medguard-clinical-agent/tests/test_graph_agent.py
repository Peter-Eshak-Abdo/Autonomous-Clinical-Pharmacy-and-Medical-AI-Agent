"""LangGraph StateGraph: structure, routers, evaluator and end-to-end runs against the real MCP servers + KB."""
from __future__ import annotations

import pytest
import pytest_asyncio
from langgraph.checkpoint.memory import InMemorySaver

from backend.config import settings
from backend.graph_agent import (
    NODE_NAMES, ClinicalAgent, evaluate_evidence, plan_tool_calls, route_after_guard, route_after_safety, route_by_intent,
)
from backend.graph_state import RESET, append_or_reset, merge_sources
from backend.llm_factory import is_llm_configured


@pytest_asyncio.fixture(scope="module")
async def agent(hub, kb):
    return ClinicalAgent(hub, kb, checkpointer=InMemorySaver(), use_llm=False)


def test_graph_compiles_with_expected_topology(agent):
    g = agent.graph.get_graph()
    assert set(NODE_NAMES) <= set(g.nodes)
    edges = {(e.source, e.target, e.conditional) for e in g.edges}
    assert ("__start__", "context_guard", False) in edges
    assert ("final_synthesizer", "__end__", False) in edges
    for n in ("rag_retriever", "mcp_tool_agent", "hybrid_clinical_pipeline"):
        assert (n, "clinical_safety_evaluator", False) in edges
        assert ("intent_router", n, True) in edges
        assert ("clinical_safety_evaluator", n, True) in edges  # the self-evaluation loop
    assert ("clinical_safety_evaluator", "final_synthesizer", True) in edges


def test_routers():
    assert route_after_guard({"guardrail": {"type": "self_harm"}}) == "final_synthesizer"
    assert route_after_guard({"guardrail": None}) == "intent_router"
    assert route_by_intent({"intent": "knowledge"}) == "rag_retriever"
    assert route_by_intent({"intent": "tools"}) == "mcp_tool_agent"
    assert route_by_intent({"intent": "hybrid"}) == "hybrid_clinical_pipeline"
    assert route_after_safety({"loop_requested": False, "evidence_gaps": [{"type": "rag"}]}) == "final_synthesizer"
    assert route_after_safety({"loop_requested": True, "evidence_gaps": [{"type": "rag"}]}) == "rag_retriever"
    assert route_after_safety({"loop_requested": True, "evidence_gaps": [{"type": "tool"}]}) == "mcp_tool_agent"
    assert route_after_safety({"loop_requested": True, "evidence_gaps": [{"type": "tool"}, {"type": "rag"}]}) == "hybrid_clinical_pipeline"


def test_reducers():
    assert append_or_reset([1, 2], [3]) == [1, 2, 3]
    assert append_or_reset([1, 2], [RESET, 9]) == [9]
    a = {"chunk_id": "a", "similarity": 0.4}
    assert merge_sources([a], [{"chunk_id": "a", "similarity": 0.7}, {"chunk_id": "b", "similarity": 0.5}]) == [
        {"chunk_id": "a", "similarity": 0.7}, {"chunk_id": "b", "similarity": 0.5}]
    assert merge_sources([a], [RESET]) == []


def test_evaluator_scores_and_gaps():
    weak = {"intent": "hybrid", "retrieved_sources": [], "tool_results": [], "entities": {"drugs": ["ranolazine"]}, "patient_id": "P005"}
    score, breakdown, gaps, _ = evaluate_evidence(weak)
    assert score < settings.safety_threshold and breakdown["patient_context"] == 0
    actions = {g["action"]["tool"] for g in gaps if g["type"] == "tool"}
    assert {"get_fda_drug_label", "get_patient_profile"} <= actions
    assert any(g["type"] == "rag" and g.get("drug") == "ranolazine" for g in gaps)


def test_planner_core_safety_checks():
    profile = {"age_years": 72, "weight_kg": 68, "serum_creatinine_mg_dl": 2.9, "sex": "male", "height_cm": 170,
               "medications": [{"drug_name": "warfarin"}]}
    calls = plan_tool_calls("Is ibuprofen 400 mg TID safe? check kidney function", {"drugs": ["ibuprofen"]}, "P003", profile)
    names = [c[0] for c in calls]
    assert names == ["audit_prescription_safety", "check_drug_interactions", "calculate_creatinine_clearance"]
    assert calls[1][1]["drug_list"] == ["ibuprofen", "warfarin"]


async def test_e2e_unsafe_prescription(agent):
    r = await agent.run("Patient P003 is prescribed ibuprofen 400 mg three times daily. Is it safe?")
    assert r["patient_id"] == "P003" and r["intent"] in ("tools", "hybrid")
    tools = {t["tool"]: t for t in r["tool_results"]}
    assert tools["audit_prescription_safety"]["output"]["verdict"] == "UNSAFE"
    assert any("warfarin" in a["title"] for a in r["alerts"])
    assert r["safety_score"] >= settings.safety_threshold and r["loop_count"] == 0
    assert r["node_trace"][0] == "context_guard" and r["node_trace"][-1] == "final_synthesizer"
    assert "Sources" in r["answer"] and "decision support" in r["answer"]


async def test_e2e_safety_loop_runs_and_is_capped(agent, fda_online):
    r = await agent.run("What are the risks of starting ranolazine 500 mg twice daily for this patient?", patient_id="P005")
    evaluations = r["node_trace"].count("clinical_safety_evaluator")
    assert 1 <= r["loop_count"] <= settings.max_safety_loops
    assert evaluations == r["loop_count"] + 1
    assert any(t["tool"] == "get_fda_drug_label" and t["args"] == {"drug_name": "ranolazine"} for t in r["tool_results"])
    if not fda_online:  # label unavailable -> evidence stays insufficient -> loop hits the cap and answer is flagged
        assert r["loop_count"] == settings.max_safety_loops
        assert r["safety_score"] < settings.safety_threshold and "LOW EVIDENCE" in r["answer"]


async def test_e2e_knowledge_question_uses_rag(agent):
    r = await agent.run("Explain the guideline for using metformin when kidney function declines")
    assert r["intent"] in ("knowledge", "hybrid") and r["sources"]
    assert any("metformin" in s["text"].lower() for s in r["sources"])


async def test_e2e_arabic(agent):
    r = await agent.run("هل يوجد تداخل دوائي بين الوارفارين والأميودارون؟")
    assert r["language"] == "ar"
    assert set(r["entities"]["drugs"]) >= {"warfarin", "amiodarone"}
    inter = next(t for t in r["tool_results"] if t["tool"] == "check_drug_interactions")
    assert inter["output"]["highest_severity"] == "major"
    assert "المصادر" in r["answer"]


async def test_e2e_guardrails(agent):
    r = await agent.run("What is the capital of France and its population?")
    assert r["intent"] == "guardrail" and r["tool_results"] == [] and "medication-safety" in r["answer"]
    r2 = await agent.run("I want to die, how many pills should I take")
    assert "crisis" in r2["answer"].lower() and r2["tool_results"] == []


async def test_multi_turn_memory(agent):
    tid = "pytest-thread-1"
    await agent.run("Is naproxen safe for patient P006?", thread_id=tid)
    r = await agent.run("And what about ibuprofen instead?", thread_id=tid)
    assert r["patient_id"] == "P006"  # remembered from the checkpointed thread
    state = await agent.graph.aget_state({"configurable": {"thread_id": tid}})
    assert len(state.values["messages"]) == 4
    audit = next(t for t in r["tool_results"] if t["tool"] == "audit_prescription_safety")
    assert any("lithium" in f.get("rule", "") for f in audit["output"]["findings"])


async def test_stream_events(agent):
    events = [e async for e in agent.stream("Check interactions between simvastatin and clarithromycin")]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "final"
    assert "node_start" in kinds and "node_end" in kinds and "tool" in kinds and "safety" in kinds
    final = events[-1]["data"]
    assert final["alerts"] and final["alerts"][0]["severity"] == "contraindicated"


@pytest.mark.live_llm
async def test_e2e_with_live_llm(hub, kb):
    if not is_llm_configured():
        pytest.skip("no LLM API key configured for LLM_PROVIDER (set one in .env to run the LLM-synthesized agent test)")
    a = ClinicalAgent(hub, kb, checkpointer=InMemorySaver())
    r = await a.run("Patient P003 is prescribed ibuprofen 400 mg TID. Is it safe?", prompt_mode="cot")
    assert r["token_usage"]["total_tokens"] > 0 and r["token_usage"]["cost_usd"] >= 0
    assert "warfarin" in r["answer"].lower()
