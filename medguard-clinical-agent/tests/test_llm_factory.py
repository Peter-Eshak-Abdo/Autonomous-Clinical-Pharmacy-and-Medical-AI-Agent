"""Provider switching, exact usage extraction and cost maths (no network calls)."""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from backend import llm_factory as lf


@pytest.mark.parametrize("provider,cls,key", [
    ("openai", "ChatOpenAI", "OPENAI_API_KEY"), ("gemini", "ChatGoogleGenerativeAI", "GOOGLE_API_KEY"),
    ("groq", "ChatGroq", "GROQ_API_KEY"), ("openrouter", "ChatOpenAI", "OPENROUTER_API_KEY"),
])
def test_provider_switch(monkeypatch, provider, cls, key):
    monkeypatch.setenv(key, "test-key-not-used-for-calls")
    llm = lf.get_llm(provider=provider)
    assert type(llm).__name__ == cls
    if provider == "openrouter":
        assert "openrouter.ai" in str(llm.openai_api_base)


def test_missing_key_and_bad_provider(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        lf.get_llm(provider="groq")
    with pytest.raises(ValueError):
        lf.get_llm(provider="nope")


def test_cost_estimation():
    # gpt-4.1-mini: $0.40 / 1M input, $1.60 / 1M output
    assert lf.estimate_cost_usd("gpt-4.1-mini", 1_000_000, 1_000_000) == pytest.approx(2.0)
    assert lf.estimate_cost_usd("gpt-4.1-mini", 1200, 300) == pytest.approx(0.00048 + 0.00048)
    assert lf.estimate_cost_usd("gpt-4o-mini-2024-07-18", 1_000_000, 0) == pytest.approx(0.15)


def test_price_override(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_1M", "1")
    monkeypatch.setenv("LLM_PRICE_OUTPUT_PER_1M", "2")
    assert lf.estimate_cost_usd("anything", 500_000, 500_000) == pytest.approx(1.5)


def test_extract_usage_from_usage_metadata_and_response_metadata():
    m = AIMessage(content="x", usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150})
    assert lf.extract_usage(m) == {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
    m2 = AIMessage(content="x", response_metadata={"token_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
    assert lf.extract_usage(m2) == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_tracker_accumulates():
    t = lf.TokenCostTracker(model="gpt-4.1-mini")
    t.add("gpt-4.1-mini", 1000, 200)
    t.add("gpt-4.1-mini", 500, 100)
    u = t.usage.as_dict()
    assert u["prompt_tokens"] == 1500 and u["completion_tokens"] == 300 and u["total_tokens"] == 1800 and u["calls"] == 2
    assert u["cost_usd"] == pytest.approx(1500 * 0.4e-6 + 300 * 1.6e-6)
