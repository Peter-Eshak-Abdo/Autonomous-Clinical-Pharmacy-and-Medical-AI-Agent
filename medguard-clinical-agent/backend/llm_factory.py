"""Multi-provider LLM factory + exact token usage extraction + USD cost engineering.

Switch providers with ONE env var: LLM_PROVIDER = openai | gemini | groq | openrouter
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import LLMResult
from langchain_core.runnables import Runnable

from backend.config import settings

PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {"key_env": "OPENAI_API_KEY", "default_model": "gpt-4.1-mini"},
    "gemini": {"key_env": "GOOGLE_API_KEY", "default_model": "gemini-2.5-flash-lite"},
    "groq": {"key_env": "GROQ_API_KEY", "default_model": "openai/gpt-oss-120b"},
    "openrouter": {"key_env": "OPENROUTER_API_KEY", "default_model": "openai/gpt-4.1-mini"},
}

DEFAULT_GEMINI_FALLBACKS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
    "gemini-2.5-flash-lite",
)

# USD per 1M tokens (input, output), standard tier, from the providers' public pricing pages
# (developers.openai.com/api/docs/pricing, aistudio.google.com/docs/pricing, console.groq.com/docs/models),
# checked December 2026. Prices change: override with LLM_PRICE_INPUT_PER_1M / LLM_PRICE_OUTPUT_PER_1M.
PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    # Google Gemini
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    # Groq
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    # OpenRouter (passes through the upstream provider price)
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4o-mini": (0.15, 0.60),
}


def provider_name(provider: str | None = None) -> str:
    p = (provider or settings.llm_provider).lower()
    if p not in PROVIDERS:
        raise ValueError(f"Unsupported LLM_PROVIDER '{p}'. Choose one of: {', '.join(PROVIDERS)}")
    return p


def model_name(provider: str | None = None, model: str | None = None) -> str:
    return model or os.getenv("LLM_MODEL") or settings.llm_model or PROVIDERS[provider_name(provider)]["default_model"]


def gemini_fallback_models(primary: str | None = None) -> list[str]:
    """Return ordered Gemini fallback model IDs excluding the active primary model."""
    primary_model = primary or model_name("gemini")
    raw = os.getenv("GEMINI_FALLBACK_MODELS")
    if raw is None:
        candidates = list(DEFAULT_GEMINI_FALLBACKS)
    elif raw.strip().lower() in ("", "none", "off", "false"):
        return []
    else:
        candidates = [m.strip() for m in raw.split(",") if m.strip()]
    seen = {primary_model}
    out: list[str] = []
    for m in candidates:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def is_llm_configured(provider: str | None = None) -> bool:
    try:
        return bool(os.getenv(PROVIDERS[provider_name(provider)]["key_env"]))
    except ValueError:
        return False


def _build_chat_model(p: str, m: str, t: float, key: str, **kwargs: Any) -> BaseChatModel:
    if p == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=m, temperature=t, api_key=key, stream_usage=True, **kwargs)
    if p == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=m, temperature=t, google_api_key=key, **kwargs)
    if p == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=m, temperature=t, api_key=key, **kwargs)
    from langchain_openai import ChatOpenAI  # openrouter: OpenAI-compatible API

    return ChatOpenAI(model=m, temperature=t, api_key=key, base_url="https://openrouter.ai/api/v1", stream_usage=True,
                      default_headers={"X-Title": "MedGuard Clinical Agent"}, **kwargs)


def get_llm(provider: str | None = None, model: str | None = None, temperature: float | None = None,
            with_fallbacks: bool = False, **kwargs: Any) -> BaseChatModel | Runnable:
    """Return a LangChain chat model (optionally wrapped with Gemini multi-model fallbacks)."""
    p = provider_name(provider)
    m = model_name(p, model)
    t = settings.llm_temperature if temperature is None else temperature
    key = os.getenv(PROVIDERS[p]["key_env"])
    if not key:
        raise RuntimeError(f"{PROVIDERS[p]['key_env']} is not set; add it to .env to use provider '{p}'.")
    if with_fallbacks and p == "gemini":
        call_kwargs = dict(kwargs)
        call_kwargs.setdefault("max_retries", 1)
        primary = _build_chat_model(p, m, t, key, **call_kwargs)
        fallbacks = [_build_chat_model(p, fm, t, key, **call_kwargs) for fm in gemini_fallback_models(m)]
        return primary.with_fallbacks(fallbacks) if fallbacks else primary
    return _build_chat_model(p, m, t, key, **kwargs)


def get_llm_with_fallbacks(provider: str | None = None, model: str | None = None, temperature: float | None = None,
                           **kwargs: Any) -> BaseChatModel | Runnable:
    """Convenience wrapper returning the chat model with provider fallbacks enabled."""
    return get_llm(provider=provider, model=model, temperature=temperature, with_fallbacks=True, **kwargs)


def price_for(model: str) -> tuple[float, float]:
    env_in, env_out = os.getenv("LLM_PRICE_INPUT_PER_1M"), os.getenv("LLM_PRICE_OUTPUT_PER_1M")
    if env_in and env_out:
        return float(env_in), float(env_out)
    if model in PRICING_USD_PER_1M:
        return PRICING_USD_PER_1M[model]
    for k, v in PRICING_USD_PER_1M.items():  # tolerate dated suffixes e.g. gpt-4o-mini-2024-07-18
        if model.startswith(k):
            return v
    return (0.0, 0.0)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pin, pout = price_for(model)
    return round(prompt_tokens * pin / 1_000_000 + completion_tokens * pout / 1_000_000, 8)


def extract_usage(message: BaseMessage | Any) -> dict[str, int]:
    """Exact token counts reported by the provider (AIMessage.usage_metadata, falling back to response_metadata)."""
    um = getattr(message, "usage_metadata", None) or {}
    if um:
        p, c = int(um.get("input_tokens", 0)), int(um.get("output_tokens", 0))
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": int(um.get("total_tokens", p + c))}
    rm = getattr(message, "response_metadata", {}) or {}
    tu = rm.get("token_usage") or rm.get("usage") or rm.get("usage_metadata") or {}
    p = int(tu.get("prompt_tokens", tu.get("input_tokens", tu.get("prompt_token_count", 0))) or 0)
    c = int(tu.get("completion_tokens", tu.get("output_tokens", tu.get("candidates_token_count", 0))) or 0)
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": int(tu.get("total_tokens", p + c) or p + c)}


@dataclass
class UsageRecord:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    by_model: dict[str, dict[str, float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens, "cost_usd": round(self.cost_usd, 6), "calls": self.calls,
                "by_model": self.by_model}


class TokenCostTracker(BaseCallbackHandler):
    """LangChain callback summing exact token usage and USD cost across every LLM call in a run."""

    def __init__(self, model: str | None = None):
        self.default_model = model or "unknown"
        self.usage = UsageRecord()
        self._lock = threading.Lock()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for gens in response.generations:
            for g in gens:
                msg = getattr(g, "message", None)
                if not isinstance(msg, AIMessage):
                    continue
                u = extract_usage(msg)
                if not u["total_tokens"]:
                    continue
                model = (msg.response_metadata or {}).get("model_name") or (msg.response_metadata or {}).get("model") or self.default_model
                self.add(model, u["prompt_tokens"], u["completion_tokens"])

    def add(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)
        with self._lock:
            u = self.usage
            u.prompt_tokens += prompt_tokens
            u.completion_tokens += completion_tokens
            u.total_tokens += prompt_tokens + completion_tokens
            u.cost_usd += cost
            u.calls += 1
            bm = u.by_model.setdefault(model, {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "calls": 0})
            bm["prompt_tokens"] += prompt_tokens
            bm["completion_tokens"] += completion_tokens
            bm["cost_usd"] = round(bm["cost_usd"] + cost, 8)
            bm["calls"] += 1


def llm_info() -> dict[str, Any]:
    p = settings.llm_provider
    try:
        m = model_name(p)
        pin, pout = price_for(m)
        fallbacks = gemini_fallback_models(m) if p == "gemini" else []
    except ValueError:
        m, pin, pout, fallbacks = None, 0.0, 0.0, []
    return {"provider": p, "model": m, "fallback_models": fallbacks, "configured": is_llm_configured(p),
            "price_usd_per_1m": {"input": pin, "output": pout},
            "available_providers": {k: bool(os.getenv(v["key_env"])) for k, v in PROVIDERS.items()}}
