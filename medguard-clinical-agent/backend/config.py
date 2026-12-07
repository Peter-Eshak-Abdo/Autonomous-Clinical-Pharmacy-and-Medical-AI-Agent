"""Central configuration (environment-driven) for the MedGuard backend."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("MEDGUARD_DATA_DIR", ROOT / "data"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openai").strip().lower())
    llm_model: str | None = field(default_factory=lambda: os.getenv("LLM_MODEL") or None)
    llm_temperature: float = field(default_factory=lambda: _f("LLM_TEMPERATURE", 0.1))
    # Context window
    context_history_budget_tokens: int = field(default_factory=lambda: int(_f("CONTEXT_HISTORY_BUDGET_TOKENS", 6000)))
    context_keep_recent_messages: int = field(default_factory=lambda: int(_f("CONTEXT_KEEP_RECENT_MESSAGES", 6)))
    evidence_budget_tokens: int = field(default_factory=lambda: int(_f("EVIDENCE_BUDGET_TOKENS", 5000)))
    # RAG
    chroma_dir: Path = field(default_factory=lambda: Path(os.getenv("CHROMA_DIR", DATA_DIR / "chroma_db")))
    chroma_collection: str = field(default_factory=lambda: os.getenv("CHROMA_COLLECTION", "clinical_knowledge"))
    rag_top_k: int = field(default_factory=lambda: int(_f("RAG_TOP_K", 5)))
    rag_score_threshold: float = field(default_factory=lambda: _f("RAG_SCORE_THRESHOLD", 0.30))
    # Safety loop
    safety_threshold: float = field(default_factory=lambda: _f("SAFETY_THRESHOLD", 75))
    max_safety_loops: int = field(default_factory=lambda: int(_f("MAX_SAFETY_LOOPS", 2)))
    # Persistence
    checkpoint_db: Path = field(default_factory=lambda: Path(os.getenv("CHECKPOINT_DB", DATA_DIR / "checkpoints.db")))
    clinic_db: Path = field(default_factory=lambda: Path(os.getenv("MEDGUARD_CLINIC_DB", DATA_DIR / "clinic.db")))


settings = Settings()


def configure_tracing() -> bool:
    """Enable LangSmith tracing when LANGCHAIN_TRACING_V2=true and an API key is present."""
    enabled = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true" and bool(
        os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
    )
    if enabled:
        os.environ.setdefault("LANGCHAIN_PROJECT", "medguard-clinical-agent")
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return enabled
