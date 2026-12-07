"""Shared fixtures. Tests run against a temporary copy of the real seeded clinic database so that
audit/intervention writes never touch data/clinic.db. Nothing is mocked."""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="medguard-tests-"))
_REAL_DB = ROOT / "data" / "clinic.db"
if not _REAL_DB.exists():  # seed stage 1 if the developer has not run the seed script yet
    from scripts.seed_real_medical_data import seed_sqlite

    seed_sqlite(_REAL_DB)
shutil.copy(_REAL_DB, _TMP / "clinic.db")
os.environ["MEDGUARD_CLINIC_DB"] = str(_TMP / "clinic.db")
os.environ.setdefault("MEDGUARD_API_CACHE_DB", str(ROOT / "data" / "api_cache.db"))
os.environ["CHECKPOINT_DB"] = str(_TMP / "checkpoints.db")

import httpx  # noqa: E402
import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402


def host_reachable(url: str) -> tuple[bool, str]:
    try:
        r = httpx.get(url, timeout=8)
        return r.status_code < 500, f"HTTP {r.status_code}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


@pytest.fixture(scope="session")
def clinic_db() -> sqlite3.Connection:
    conn = sqlite3.connect(os.environ["MEDGUARD_CLINIC_DB"])
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


@pytest.fixture(scope="session")
def kb():
    from backend.rag_store import ClinicalKnowledgeBase

    kb = ClinicalKnowledgeBase()
    if kb.count() == 0:
        kb.build_index(ROOT / "data" / "clinical_docs")
    return kb


@pytest_asyncio.fixture(scope="session")
async def hub():
    from backend.mcp_client import MCPHub

    h = MCPHub()
    await h.start()
    yield h
    await h.stop()


@pytest.fixture(scope="session")
def fda_online() -> bool:
    ok, _ = host_reachable("https://api.fda.gov/drug/label.json?limit=1")
    return ok


def require_host(url: str):
    ok, why = host_reachable(url)
    if not ok:
        pytest.skip(f"live API not reachable from this network ({url}): {why}")
