"""Shared helpers for the MedGuard FastMCP servers.

Paths, SQLite access, drug-name normalisation and an HTTP client with a
persistent SQLite response cache (used for OpenFDA / RxNorm).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("MEDGUARD_DATA_DIR", ROOT / "data"))
CLINIC_DB = Path(os.getenv("MEDGUARD_CLINIC_DB", DATA_DIR / "clinic.db"))
API_CACHE_DB = Path(os.getenv("MEDGUARD_API_CACHE_DB", DATA_DIR / "api_cache.db"))
API_CACHE_TTL_SECONDS = int(os.getenv("API_CACHE_TTL_SECONDS", str(7 * 24 * 3600)))

SEVERITY_RANK = {"contraindicated": 4, "major": 3, "moderate": 2, "minor": 1}

_SALT_WORDS = {
    "hydrochloride", "hcl", "sodium", "potassium", "calcium", "magnesium", "sulfate", "sulphate",
    "succinate", "tartrate", "besylate", "maleate", "mesylate", "carbonate", "citrate", "acetate",
    "phosphate", "bromide", "fumarate", "dihydrate", "monohydrate", "anhydrous", "er", "xr", "sr", "dr",
}


def ok(**payload: Any) -> dict[str, Any]:
    return {"ok": True, **payload}


def err(message: str, **context: Any) -> dict[str, Any]:
    return {"ok": False, "error": message, **context}


def get_db(path: Path | str | None = None) -> sqlite3.Connection:
    """Open the clinic SQLite database with dict-like rows."""
    db_path = Path(path) if path else Path(os.getenv("MEDGUARD_CLINIC_DB", CLINIC_DB))
    if not db_path.exists():
        raise FileNotFoundError(
            f"Clinic database not found at {db_path}. Run: python scripts/seed_real_medical_data.py"
        )
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def basic_normalize(name: str) -> str:
    """Lower-case, trim, unify combination separators ("A and B", "A/B", "A + B" -> "a-b")."""
    s = (name or "").strip().lower()
    s = re.sub(r"\s*(/|\+| and )\s*", "-", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,-")


def strip_salts(name: str) -> str:
    words = [w for w in basic_normalize(name).split(" ") if w not in _SALT_WORDS]
    return " ".join(words).strip() or basic_normalize(name)


def resolve_drug_name(conn: sqlite3.Connection, name: str) -> str:
    """Map a user-supplied drug name (generic, brand, salt form) to the canonical lower-case generic.

    Order: exact canonical name -> salt-stripped -> formulary brand name -> unchanged normalised text.
    """
    raw = basic_normalize(name)
    if not raw:
        return raw
    known = _known_names(conn)
    if raw in known:
        return raw
    stripped = strip_salts(raw)
    if stripped in known:
        return stripped
    row = conn.execute(
        "SELECT drug_name FROM formulary WHERE ';' || lower(replace(brand_names, '; ', ';')) || ';' LIKE ?",
        (f"%;{raw};%",),
    ).fetchone()
    if row:
        return row["drug_name"]
    # Brand contained as first word, e.g. "lipitor 20mg"
    first = raw.split(" ")[0]
    row = conn.execute(
        "SELECT drug_name FROM formulary WHERE ';' || lower(replace(brand_names, '; ', ';')) || ';' LIKE ?",
        (f"%;{first};%",),
    ).fetchone()
    if row:
        return row["drug_name"]
    return stripped


_KNOWN_CACHE: dict[str, set[str]] = {}


def _known_names(conn: sqlite3.Connection) -> set[str]:
    key = str(conn.execute("PRAGMA database_list").fetchone()[2])
    if key not in _KNOWN_CACHE:
        names: set[str] = set()
        for (n,) in conn.execute("SELECT drug_name FROM formulary"):
            names.add(n)
        for (n,) in conn.execute("SELECT drug_name FROM drug_class_members"):
            names.add(n)
        for a, b in conn.execute("SELECT agent_a, agent_b FROM drug_interactions"):
            names.update((a, b))
        _KNOWN_CACHE[key] = names
    return _KNOWN_CACHE[key]


class UpstreamUnavailable(RuntimeError):
    """Raised when a live API cannot be reached and no cached response exists."""


class CachedHttpClient:
    """httpx client with retries and a persistent SQLite cache.

    get_json() returns (data, source) where source is "live", "cache" or "cache-stale".
    """

    def __init__(self, cache_path: Path | str | None = None, ttl_seconds: int | None = None, timeout: float = 15.0):
        self.cache_path = Path(cache_path) if cache_path else Path(os.getenv("MEDGUARD_API_CACHE_DB", API_CACHE_DB))
        self.ttl = API_CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.cache_path)) as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS http_cache (key TEXT PRIMARY KEY, url TEXT, params TEXT, "
                "status INTEGER, body TEXT, fetched_at REAL)"
            )
        self.client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "MedGuard-Clinical-Agent/1.0 (clinical decision support; educational)"},
        )

    @staticmethod
    def _key(url: str, params: dict[str, Any] | None) -> str:
        blob = url + "?" + json.dumps(sorted((params or {}).items()), default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _read_cache(self, key: str) -> tuple[dict | None, float | None]:
        with sqlite3.connect(str(self.cache_path)) as c:
            row = c.execute("SELECT body, fetched_at FROM http_cache WHERE key=?", (key,)).fetchone()
        if not row:
            return None, None
        return json.loads(row[0]), row[1]

    def _write_cache(self, key: str, url: str, params: dict | None, status: int, body: dict) -> None:
        with sqlite3.connect(str(self.cache_path)) as c:
            c.execute(
                "INSERT OR REPLACE INTO http_cache VALUES (?,?,?,?,?,?)",
                (key, url, json.dumps(params or {}, default=str), status, json.dumps(body), time.time()),
            )

    def get_json(self, url: str, params: dict[str, Any] | None = None, not_found_empty: bool = True) -> tuple[dict, str]:
        params = dict(params or {})
        key = self._key(url, params)
        cached, fetched_at = self._read_cache(key)
        if cached is not None and fetched_at is not None and time.time() - fetched_at < self.ttl:
            return cached, "cache"
        send_params = dict(params)
        if "api.fda.gov" in url and os.getenv("OPENFDA_API_KEY"):
            send_params["api_key"] = os.getenv("OPENFDA_API_KEY")
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.client.get(url, params=send_params)
                if resp.status_code == 404 and not_found_empty:
                    body = {"results": [], "meta": {"results": {"total": 0}}, "_not_found": True}
                    self._write_cache(key, url, params, 404, body)
                    return body, "live"
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
                resp.raise_for_status()
                body = resp.json()
                self._write_cache(key, url, params, resp.status_code, body)
                return body, "live"
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as exc:
                last_error = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None and 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                    break
                time.sleep(0.5 * (attempt + 1))
        if cached is not None:
            return cached, "cache-stale"
        raise UpstreamUnavailable(f"{url} unreachable and no cached response: {last_error}")
