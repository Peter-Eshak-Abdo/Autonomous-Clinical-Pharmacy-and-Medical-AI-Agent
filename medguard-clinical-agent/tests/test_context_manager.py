from __future__ import annotations

import tiktoken
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from backend.context_manager import (
    ContextWindowGuard, count_message_tokens, count_tokens, extractive_summary, truncate_to_tokens,
)


def test_count_tokens_matches_tiktoken():
    text = "Warfarin + ibuprofen increases GI bleeding risk; هل يوجد تداخل؟"
    assert count_tokens(text) == len(tiktoken.get_encoding("cl100k_base").encode(text))
    assert count_tokens("") == 0


def test_message_token_count_includes_overhead():
    msgs = [HumanMessage(content="hello"), AIMessage(content="world")]
    assert count_message_tokens(msgs) == count_tokens("hello") + count_tokens("world") + 2 * 4 + 2


def _history(n: int) -> list:
    msgs = [SystemMessage(content="You are MedGuard.")]
    for i in range(n):
        msgs.append(HumanMessage(content=f"Turn {i}: is drug {i} safe with warfarin? " * 30, id=f"h{i}"))
        msgs.append(AIMessage(content=f"Answer {i}: monitor INR closely. " * 30, id=f"a{i}"))
    return msgs


def test_small_history_untouched():
    msgs = _history(1)
    out, stats = ContextWindowGuard(budget_tokens=5000).fit(msgs)
    assert out == msgs and stats.strategy == "none"


def test_oversized_history_compressed_under_budget():
    msgs = _history(25)
    guard = ContextWindowGuard(budget_tokens=2000, keep_recent=4)
    out, stats = guard.fit(msgs)
    d = stats.as_dict()
    assert d["tokens_before"] > 10_000
    assert d["tokens_after"] <= 2000 and count_message_tokens(out) == d["tokens_after"]
    assert d["strategy"] == "extractive_summary" and d["compression_ratio"] < 0.2
    assert isinstance(out[0], SystemMessage) and out[0].content == "You are MedGuard."
    assert "Summary of earlier conversation" in out[1].content
    assert [m.id for m in out[-4:]] == [m.id for m in msgs[-4:]]


def test_truncate_and_summary():
    long = "renal dosing " * 500
    t = truncate_to_tokens(long, 50)
    assert count_tokens(t) <= 50 and t.endswith("[truncated]")
    s = extractive_summary(_history(3), max_tokens=80)
    assert s.startswith("- System") and count_tokens(s) <= 80


def test_pack_evidence_respects_budget():
    blocks = ["A " * 3000, "short block", "B " * 1500]
    packed, stats = ContextWindowGuard.pack_evidence(blocks, budget_tokens=1000)
    assert stats["tokens_after"] <= 1000 + 10 and packed[1] == "short block"
