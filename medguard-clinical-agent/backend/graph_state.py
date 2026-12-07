"""Typed shared state for the MedGuard LangGraph agent, with custom reducers."""
from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

RESET = "__reset__"


def append_or_reset(left: list | None, right: list | None) -> list:
    """Append-only list reducer; a value starting with RESET clears previous turns' items."""
    left = left or []
    right = right or []
    if right and right[0] == RESET:
        return list(right[1:])
    return left + right


def merge_sources(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Union of SourceAttribution dicts by chunk_id (keep highest similarity), sorted best-first; RESET clears."""
    left = left or []
    right = right or []
    if right and right[0] == RESET:
        left, right = [], list(right[1:])
    by_id: dict[str, dict] = {s["chunk_id"]: s for s in left}
    for s in right:
        cur = by_id.get(s["chunk_id"])
        if cur is None or s["similarity"] > cur["similarity"]:
            by_id[s["chunk_id"]] = s
    return sorted(by_id.values(), key=lambda s: -s["similarity"])


class ClinicalAgentState(TypedDict, total=False):
    # conversation (persisted per thread_id by the checkpointer)
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    normalized_query: str
    language: Literal["en", "ar"]
    patient_id: str | None
    prompt_mode: Literal["zero_shot", "one_shot", "few_shot", "cot"]
    # planning
    intent: Literal["knowledge", "tools", "hybrid", "guardrail"]
    intent_reason: str
    entities: dict[str, Any]
    guardrail: dict[str, str] | None
    # evidence
    retrieved_sources: Annotated[list[dict], merge_sources]
    tool_results: Annotated[list[dict], append_or_reset]
    # self-evaluation loop
    safety_score: float
    safety_breakdown: dict[str, float]
    evidence_gaps: list[dict]
    loop_count: int
    loop_requested: bool
    # output
    final_answer: str
    alerts: list[dict]
    # telemetry
    context_stats: dict[str, Any]
    node_trace: Annotated[list[str], append_or_reset]
