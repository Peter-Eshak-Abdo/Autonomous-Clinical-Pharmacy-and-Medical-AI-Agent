"""MCP Server 1 — Live OpenFDA (label, FAERS, enforcement) + NIH RxNorm (FastMCP, stdio).

Every call goes through CachedHttpClient: live first, SQLite cache (data/api_cache.db) on failure.
No data is ever invented: when neither live nor cache is available the tool returns ok=false.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastmcp import FastMCP

from mcp_servers.common import CachedHttpClient, UpstreamUnavailable, err, ok

OPENFDA = "https://api.fda.gov/drug"
RXNAV = "https://rxnav.nlm.nih.gov/REST"
LABEL_SECTIONS = [
    "boxed_warning", "indications_and_usage", "dosage_and_administration", "contraindications",
    "warnings_and_cautions", "warnings", "drug_interactions", "adverse_reactions",
    "use_in_specific_populations", "overdosage",
]

mcp = FastMCP(
    "openfda_rxnorm",
    instructions="Live U.S. FDA (OpenFDA) drug labels, FAERS adverse-event statistics, drug recalls, and NIH RxNorm "
    "drug-name normalisation, with an offline SQLite cache.",
)
_http: CachedHttpClient | None = None


def http() -> CachedHttpClient:
    global _http
    if _http is None:
        _http = CachedHttpClient()
    return _http


def _clean(text: str, limit: int) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    return t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0] + " …[truncated]"


def _q(name: str) -> str:
    """Quote a drug name for an OpenFDA search expression."""
    return '"' + re.sub(r'["\\]', "", name.strip()) + '"'


def parse_label(result: dict[str, Any], max_chars: int = 1800) -> dict[str, Any]:
    """Convert one OpenFDA SPL label result into a compact, sectioned dict."""
    of = result.get("openfda", {}) or {}
    out: dict[str, Any] = {
        "set_id": result.get("set_id"),
        "effective_time": result.get("effective_time"),
        "brand_names": of.get("brand_name", []),
        "generic_names": of.get("generic_name", []),
        "manufacturer": (of.get("manufacturer_name") or [None])[0],
        "route": of.get("route", []),
        "rxcui": of.get("rxcui", [])[:10],
        "pharm_class_epc": of.get("pharm_class_epc", []),
    }
    for sec in LABEL_SECTIONS:
        val = result.get(sec)
        if val:
            out[sec] = _clean(val[0] if isinstance(val, list) else str(val), max_chars)
    if "warnings_and_cautions" not in out and "warnings" in out:
        out["warnings_and_cautions"] = out.pop("warnings")
    return out


def choose_label(results: list[dict[str, Any]], drug: str) -> dict[str, Any] | None:
    """Prefer single-ingredient products whose generic name contains the query."""
    d = drug.lower()

    def score(r: dict[str, Any]) -> tuple[int, int, int]:
        gens = [g.lower() for g in (r.get("openfda", {}) or {}).get("generic_name", [])]
        contains = any(d in g for g in gens)
        words = min((len(g.split()) for g in gens), default=99)
        sections = sum(1 for s in LABEL_SECTIONS if r.get(s))
        return (0 if contains else 1, words, -sections)

    return sorted(results, key=score)[0] if results else None


def fetch_label(drug_name: str, max_chars_per_section: int = 1800) -> dict[str, Any]:
    drug = drug_name.strip()
    search = f"openfda.generic_name:{_q(drug)} OR openfda.brand_name:{_q(drug)}"
    data, source = http().get_json(f"{OPENFDA}/label.json", {"search": search, "limit": 5})
    results = data.get("results", [])
    if not results:
        return err(f"No FDA label found for '{drug}'.", source=source, drug_name=drug)
    label = choose_label(results, drug)
    return ok(source=source, drug_name=drug.lower(), label=parse_label(label, max_chars_per_section),
              labels_found=(data.get("meta", {}).get("results", {}) or {}).get("total", len(results)),
              api="https://api.fda.gov/drug/label.json")


@mcp.tool()
def get_fda_drug_label(drug_name: str) -> dict:
    """Use to read the official FDA prescribing label of a drug: boxed warning, indications, dosage,
    contraindications, warnings, drug interactions, adverse reactions and use in specific populations.

    Args:
        drug_name: Generic or brand name, e.g. "warfarin" or "Eliquis".
    """
    try:
        if not drug_name or not drug_name.strip():
            return err("drug_name is required")
        return fetch_label(drug_name)
    except UpstreamUnavailable as exc:
        return err(f"OpenFDA unavailable: {exc}", drug_name=drug_name)
    except Exception as exc:  # noqa: BLE001
        return err(f"label lookup failed: {exc}", drug_name=drug_name)


@mcp.tool()
def get_fda_adverse_events(drug_name: str, limit: int = 10) -> dict:
    """Use for post-marketing safety signals: the most frequently reported adverse reactions for a drug in
    the FDA Adverse Event Reporting System (FAERS), with real report counts.

    Args:
        drug_name: Generic name, e.g. "atorvastatin".
        limit: Number of top reactions to return (1-50).
    """
    try:
        if not drug_name or not drug_name.strip():
            return err("drug_name is required")
        limit = max(1, min(int(limit), 50))
        search = f"patient.drug.openfda.generic_name:{_q(drug_name)}"
        counts, source = http().get_json(f"{OPENFDA}/event.json", {
            "search": search, "count": "patient.reaction.reactionmeddrapt.exact", "limit": limit})
        total_data, _ = http().get_json(f"{OPENFDA}/event.json", {"search": search, "limit": 1})
        reactions = [{"reaction": r["term"], "count": r["count"]} for r in counts.get("results", [])]
        if not reactions:
            return err(f"No FAERS reports found for '{drug_name}'.", source=source, drug_name=drug_name)
        return ok(source=source, drug_name=drug_name.lower(),
                  total_reports=(total_data.get("meta", {}).get("results", {}) or {}).get("total"),
                  top_reactions=reactions, api="https://api.fda.gov/drug/event.json",
                  disclaimer="FAERS reports are spontaneous, unverified, and do not establish causation or incidence.")
    except UpstreamUnavailable as exc:
        return err(f"OpenFDA unavailable: {exc}", drug_name=drug_name)
    except Exception as exc:  # noqa: BLE001
        return err(f"adverse-event lookup failed: {exc}", drug_name=drug_name)


@mcp.tool()
def get_fda_drug_recalls(drug_name: str, limit: int = 10) -> dict:
    """Use to check FDA drug recalls/enforcement reports (classification, reason, status, dates) for a drug.

    Args:
        drug_name: Generic or brand name, e.g. "valsartan".
        limit: Maximum number of most-recent recalls to return (1-50).
    """
    try:
        if not drug_name or not drug_name.strip():
            return err("drug_name is required")
        limit = max(1, min(int(limit), 50))
        search = f"openfda.generic_name:{_q(drug_name)} OR product_description:{_q(drug_name)}"
        data, source = http().get_json(f"{OPENFDA}/enforcement.json", {"search": search, "sort": "report_date:desc", "limit": limit})
        recalls = [{
            "recall_number": r.get("recall_number"), "classification": r.get("classification"),
            "status": r.get("status"), "recall_initiation_date": r.get("recall_initiation_date"),
            "report_date": r.get("report_date"), "recalling_firm": r.get("recalling_firm"),
            "reason_for_recall": _clean(r.get("reason_for_recall", ""), 400),
            "product_description": _clean(r.get("product_description", ""), 300),
            "distribution_pattern": _clean(r.get("distribution_pattern", ""), 200),
        } for r in data.get("results", [])]
        total = (data.get("meta", {}).get("results", {}) or {}).get("total", len(recalls))
        return ok(source=source, drug_name=drug_name.lower(), total_recalls=total, recalls=recalls,
                  api="https://api.fda.gov/drug/enforcement.json")
    except UpstreamUnavailable as exc:
        return err(f"OpenFDA unavailable: {exc}", drug_name=drug_name)
    except Exception as exc:  # noqa: BLE001
        return err(f"recall lookup failed: {exc}", drug_name=drug_name)


@mcp.tool()
def normalize_drug_rxnorm(drug_name: str) -> dict:
    """Use to normalise a brand/generic/misspelt drug name to its NIH RxNorm concept (RxCUI), active
    ingredient(s), brand names and clinical drug strengths.

    Args:
        drug_name: Any drug name, e.g. "Lipitor", "atorvastatin calcium".
    """
    try:
        if not drug_name or not drug_name.strip():
            return err("drug_name is required")
        ids, source = http().get_json(f"{RXNAV}/rxcui.json", {"name": drug_name.strip(), "search": 2})
        rxcuis = (ids.get("idGroup") or {}).get("rxnormId") or []
        if not rxcuis:
            approx, source = http().get_json(f"{RXNAV}/approximateTerm.json", {"term": drug_name.strip(), "maxEntries": 1})
            cands = (approx.get("approximateGroup") or {}).get("candidate") or []
            rxcuis = [cands[0]["rxcui"]] if cands else []
        if not rxcuis:
            return err(f"No RxNorm concept found for '{drug_name}'.", source=source)
        rxcui = rxcuis[0]
        props, _ = http().get_json(f"{RXNAV}/rxcui/{rxcui}/properties.json")
        rel, _ = http().get_json(f"{RXNAV}/rxcui/{rxcui}/related.json", {"tty": "IN BN SCD SBD"})
        groups = {g.get("tty"): g.get("conceptProperties", []) for g in (rel.get("relatedGroup") or {}).get("conceptGroup", [])}
        pick = lambda tty, n=15: [{"rxcui": c["rxcui"], "name": c["name"]} for c in groups.get(tty, [])[:n]]  # noqa: E731
        p = props.get("properties") or {}
        return ok(source=source, query=drug_name, rxcui=rxcui, name=p.get("name"), tty=p.get("tty"),
                  ingredients=pick("IN"), brand_names=pick("BN"), clinical_drugs=pick("SCD"), branded_drugs=pick("SBD"),
                  api="https://rxnav.nlm.nih.gov/REST")
    except UpstreamUnavailable as exc:
        return err(f"RxNorm unavailable: {exc}", drug_name=drug_name)
    except Exception as exc:  # noqa: BLE001
        return err(f"RxNorm lookup failed: {exc}", drug_name=drug_name)


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
