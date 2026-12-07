"""Context Window Guard — token counting, history compression and evidence truncation.

Counting uses tiktoken cl100k_base (the GPT-4 family tokenizer) as a provider-neutral estimate;
billed counts come from the provider's usage metadata (see llm_factory.extract_usage).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from backend.config import settings

log = logging.getLogger("medguard.context")

MESSAGE_OVERHEAD_TOKENS = 4  # per-message framing tokens (role, separators), OpenAI chat format


@lru_cache(maxsize=1)
def _encoding():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text or "", disallowed_special=()))


def _content_text(m: BaseMessage) -> str:
    c = m.content
    if isinstance(c, str):
        return c
    return " ".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in c)


def count_message_tokens(messages: list[BaseMessage]) -> int:
    return sum(count_tokens(_content_text(m)) + MESSAGE_OVERHEAD_TOKENS for m in messages) + 2


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut text to at most `max_tokens` tokens, marking the cut."""
    enc = _encoding()
    ids = enc.encode(text or "", disallowed_special=())
    if len(ids) <= max_tokens:
        return text
    return enc.decode(ids[: max(1, max_tokens - 6)]) + " …[truncated]"


def extractive_summary(messages: list[BaseMessage], max_tokens: int = 300) -> str:
    """Deterministic summary used when no LLM is available: first sentence of each turn, role-tagged."""
    lines = []
    for m in messages:
        role = "User" if isinstance(m, HumanMessage) else "Assistant" if isinstance(m, AIMessage) else "System"
        text = re.sub(r"\s+", " ", _content_text(m)).strip()
        first = re.split(r"(?<=[.!?؟])\s", text, maxsplit=1)[0][:240]
        if first:
            lines.append(f"- {role}: {first}")
    return truncate_to_tokens("\n".join(lines), max_tokens)


@dataclass
class ContextStats:
    tokens_before: int
    tokens_after: int
    budget: int
    messages_before: int
    messages_after: int
    strategy: str  # none | llm_summary | extractive_summary | truncate

    def as_dict(self) -> dict[str, Any]:
        ratio = round(self.tokens_after / self.tokens_before, 3) if self.tokens_before else 1.0
        return {**self.__dict__, "compression_ratio": ratio,
                "utilisation": round(self.tokens_after / self.budget, 3) if self.budget else 0}


class ContextWindowGuard:
    """Keeps conversation history within a token budget.

    Keeps all system messages + the `keep_recent` most recent messages verbatim; older turns are replaced by
    one summary SystemMessage (LLM summary if an LLM is supplied, otherwise extractive). If still over budget,
    the oldest kept messages are truncated.
    """

    def __init__(self, budget_tokens: int | None = None, keep_recent: int | None = None):
        self.budget = budget_tokens or settings.context_history_budget_tokens
        self.keep_recent = keep_recent or settings.context_keep_recent_messages

    async def afit(self, messages: list[BaseMessage], llm: BaseChatModel | None = None) -> tuple[list[BaseMessage], ContextStats]:
        before = count_message_tokens(messages)
        if before <= self.budget:
            return messages, ContextStats(before, before, self.budget, len(messages), len(messages), "none")
        system = [m for m in messages if isinstance(m, SystemMessage)]
        convo = [m for m in messages if not isinstance(m, SystemMessage)]
        old, recent = convo[: -self.keep_recent] if len(convo) > self.keep_recent else [], convo[-self.keep_recent:]
        strategy = "truncate"
        summary_msgs: list[BaseMessage] = []
        if old:
            summary_text, strategy = None, "extractive_summary"
            if llm is not None:
                try:
                    transcript = "\n".join(f"{type(m).__name__}: {_content_text(m)}" for m in old)
                    resp = await llm.ainvoke([
                        SystemMessage(content="Summarise this clinical conversation in <=150 words. Keep patient IDs, drugs, doses, "
                                              "lab values, allergies and decisions. No new facts."),
                        HumanMessage(content=truncate_to_tokens(transcript, 6000)),
                    ])
                    summary_text, strategy = _content_text(resp), "llm_summary"
                except Exception as exc:  # noqa: BLE001
                    log.warning("LLM summarisation failed, using extractive summary: %s", exc)
            if summary_text is None:
                summary_text = extractive_summary(old)
            summary_msgs = [SystemMessage(content=f"Summary of earlier conversation ({len(old)} messages):\n{summary_text}")]
        fitted = system + summary_msgs + recent
        # Still too large -> truncate the longest non-final messages
        while count_message_tokens(fitted) > self.budget and len(fitted) > 1:
            idx = max(range(len(fitted) - 1), key=lambda i: count_tokens(_content_text(fitted[i])))
            m = fitted[idx]
            cur = count_tokens(_content_text(m))
            if cur <= 40:
                break
            fitted[idx] = type(m)(content=truncate_to_tokens(_content_text(m), cur // 2), id=getattr(m, "id", None))
            strategy = strategy if strategy != "none" else "truncate"
        after = count_message_tokens(fitted)
        stats = ContextStats(before, after, self.budget, len(messages), len(fitted), strategy)
        log.info("context compressed %s", stats.as_dict())
        return fitted, stats

    def fit(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], ContextStats]:
        """Synchronous variant (extractive summary only)."""
        import asyncio

        return asyncio.run(self.afit(messages, llm=None))

    @staticmethod
    def pack_evidence(blocks: list[str], budget_tokens: int | None = None) -> tuple[list[str], dict[str, int]]:
        """Fit evidence blocks into a token budget: equal share per block, unused share redistributed."""
        budget = budget_tokens or settings.evidence_budget_tokens
        if not blocks:
            return [], {"tokens_before": 0, "tokens_after": 0, "budget": budget}
        sizes = [count_tokens(b) for b in blocks]
        before = sum(sizes)
        if before <= budget:
            return blocks, {"tokens_before": before, "tokens_after": before, "budget": budget}
        remaining, out = budget, [""] * len(blocks)
        order = sorted(range(len(blocks)), key=lambda i: sizes[i])
        for n, i in enumerate(order):
            share = remaining // (len(blocks) - n)
            out[i] = blocks[i] if sizes[i] <= share else truncate_to_tokens(blocks[i], share)
            remaining -= min(sizes[i], share)
        after = sum(count_tokens(b) for b in out)
        return out, {"tokens_before": before, "tokens_after": after, "budget": budget}
