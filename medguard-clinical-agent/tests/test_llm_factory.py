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


def test_gemini_fallback_models_and_chain(monkeypatch):
    from dataclasses import replace

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-not-used-for-calls")
    monkeypatch.delenv("GEMINI_FALLBACK_MODELS", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setattr(lf, "settings", replace(lf.settings, llm_model=None))
    fbs = lf.gemini_fallback_models("gemini-3.5-flash-lite")
    assert "gemini-3.5-flash-lite" not in fbs
    assert fbs[:3] == ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-hydrogen"]

    chain = lf.get_llm(provider="gemini", with_fallbacks=True)
    assert type(chain).__name__ == "RunnableWithFallbacks"
    assert chain.runnable.model == "gemini-3.5-flash-lite"
    assert [m.model for m in chain.fallbacks] == fbs

    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-3.6-flash, gemini-3.8-flash, gemini-3.6-flash")
    assert lf.gemini_fallback_models("gemini-3.6-flash") == ["gemini-3.8-flash"]

    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "none")
    single = lf.get_llm(provider="gemini", with_fallbacks=True)
    assert type(single).__name__ == "ChatGoogleGenerativeAI"


async def test_fallback_executes_when_primary_fails():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from backend.prompt_lab import ClinicalAssessment, build_chain

    class FailingChat(GenericFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("429 ResourceExhausted")

    ok_json = ClinicalAssessment(
        answer="Safe.", risk_level="low", key_findings=["none"], recommendations=["proceed"],
        reasoning_steps=[], confidence=0.95,
    ).model_dump_json()
    p1 = FailingChat(messages=iter([]))
    p2 = GenericFakeChatModel(messages=iter([AIMessage(
        content=ok_json,
        usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        response_metadata={"model_name": "gemini-3.6-flash"},
    )]))
    tracker = lf.TokenCostTracker(model="gemini-2.5-flash-lite")
    res = await build_chain("zero_shot", p1.with_fallbacks([p2])).ainvoke(
        {"question": "q", "context": "c"}, config={"callbacks": [tracker]},
    )
    assert res.answer == "Safe."
    assert "gemini-3.6-flash" in tracker.usage.as_dict()["by_model"]
