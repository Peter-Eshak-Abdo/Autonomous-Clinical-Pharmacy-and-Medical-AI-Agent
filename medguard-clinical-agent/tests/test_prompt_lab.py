from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from backend.llm_factory import is_llm_configured
from backend.prompt_lab import (
    TECHNIQUES, ClinicalAssessment, build_chain, build_prompt, compare_techniques, get_parser, render_prompt_preview,
)

Q = "Is ibuprofen safe for a patient on warfarin with eGFR 22?"


def _fmt(t):
    return build_prompt(t).format_messages(question=Q, context="none", format_instructions=get_parser().get_format_instructions())


def test_template_shapes():
    assert [len(_fmt(t)) for t in TECHNIQUES] == [2, 4, 8, 2]
    few = _fmt("few_shot")
    assert isinstance(few[0], SystemMessage) and isinstance(few[1], HumanMessage) and isinstance(few[2], AIMessage)
    assert Q in few[-1].content


def test_cot_requests_reasoning():
    assert "step by step" in _fmt("cot")[0].content.lower()
    assert "step by step" not in _fmt("zero_shot")[0].content.lower()


def test_examples_are_valid_structured_outputs():
    for m in _fmt("few_shot")[2:-1:2]:
        ClinicalAssessment.model_validate_json(m.content)


def test_parser_format_instructions():
    fi = get_parser().get_format_instructions()
    assert "risk_level" in fi and "reasoning_steps" in fi


def test_lcel_chain_structure(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used-for-calls")
    from backend.llm_factory import get_llm

    chain = build_chain("cot", get_llm(provider="openai"))
    assert type(chain).__name__ == "RunnableSequence" and len(chain.steps) == 3


def test_preview_counts_tokens():
    prev = render_prompt_preview(Q)
    toks = {p["technique"]: p["prompt_tokens_estimate"] for p in prev}
    assert toks["few_shot"] > toks["one_shot"] > toks["zero_shot"] and toks["cot"] > toks["zero_shot"]


@pytest.mark.live_llm
async def test_live_compare():
    if not is_llm_configured():
        pytest.skip("no LLM API key configured for LLM_PROVIDER (set one in .env to run live prompt-lab comparison)")
    res = await compare_techniques(Q, "72-year-old man, warfarin, eGFR 22")
    assert len(res) == 4
    for r in res:
        assert r["error"] is None, r
        assert r["output"]["risk_level"] in ("high", "critical")
        assert r["prompt_tokens"] > 0 and r["completion_tokens"] > 0
