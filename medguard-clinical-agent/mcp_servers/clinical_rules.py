"""Deterministic clinical rule engine shared by the calculator and EHR MCP servers.

All clinical knowledge is read from data/clinic.db (seeded from data/seed/*.json).
"""
from __future__ import annotations

import itertools
import math
import sqlite3
from typing import Any

from mcp_servers.common import SEVERITY_RANK, resolve_drug_name

DUPLICATION_CLASSES = {
    "nsaid", "ssri", "snri", "ace_inhibitor", "arb", "statin", "ppi_cyp2c19", "benzodiazepine", "opioid",
    "doac", "sulfonylurea", "beta_blocker", "loop_diuretic", "thiazide_diuretic", "macrolide", "fluoroquinolone",
    "anticoagulant", "dhp_ccb", "non_dhp_ccb", "insulin", "sglt2_inhibitor", "potassium_sparing_diuretic",
}


# ----------------------------------------------------------------------------- formulas
def cockcroft_gault(age_years: float, weight_kg: float, serum_creatinine_mg_dl: float, sex: str) -> float:
    """Cockcroft-Gault creatinine clearance in mL/min (x0.85 for females)."""
    crcl = ((140 - age_years) * weight_kg) / (72 * serum_creatinine_mg_dl)
    if sex.lower().startswith("f"):
        crcl *= 0.85
    return round(crcl, 1)


def renal_category(crcl: float) -> str:
    if crcl >= 90:
        return "Normal"
    if crcl >= 60:
        return "Mild impairment"
    if crcl >= 30:
        return "Moderate impairment"
    if crcl >= 15:
        return "Severe impairment"
    return "Kidney failure (ESRD)"


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal weight"
    if bmi < 30:
        return "Overweight"
    if bmi < 35:
        return "Obesity class I"
    if bmi < 40:
        return "Obesity class II"
    return "Obesity class III"


def bmi_bsa(weight_kg: float, height_cm: float) -> dict[str, Any]:
    bmi = weight_kg / (height_cm / 100) ** 2
    bsa = math.sqrt(height_cm * weight_kg / 3600)
    return {"bmi": round(bmi, 1), "bmi_category": bmi_category(bmi), "bsa_m2": round(bsa, 2)}


def pediatric_dose(weight_kg: float, mg_per_kg_per_day: float, frequency_per_day: int, max_daily_dose_mg: float) -> dict[str, Any]:
    calculated = weight_kg * mg_per_kg_per_day
    capped = calculated > max_daily_dose_mg
    daily = min(calculated, max_daily_dose_mg)
    return {
        "calculated_daily_dose_mg": round(calculated, 1),
        "final_daily_dose_mg": round(daily, 1),
        "dose_per_administration_mg": round(daily / frequency_per_day, 1),
        "capped": capped,
    }


# ----------------------------------------------------------------------------- knowledge lookups
def classes_of(conn: sqlite3.Connection, drug: str) -> set[str]:
    return {r[0] for r in conn.execute("SELECT class_name FROM drug_class_members WHERE drug_name=?", (drug,))}


def terms_of(conn: sqlite3.Connection, drug: str) -> set[str]:
    """A drug's own name plus every pharmacological class it belongs to."""
    return {drug} | classes_of(conn, drug)


def _is_class(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM drug_class_members WHERE class_name=? LIMIT 1", (name,)).fetchone() is not None


def _specificity(conn: sqlite3.Connection, *agents: str) -> int:
    return sum(0 if _is_class(conn, a) else 1 for a in agents)


def find_interactions(conn: sqlite3.Connection, drugs: list[str], focus: str | None = None) -> list[dict[str, Any]]:
    """Return clinically significant interactions among `drugs` (drug- and class-level rules).

    If `focus` is given, only pairs involving that drug are returned. For each pair, a generic
    class rule is suppressed when a more specific rule of equal or higher severity exists.
    """
    canon = []
    for d in drugs:
        c = resolve_drug_name(conn, d)
        if c and c not in canon:
            canon.append(c)
    rules = conn.execute("SELECT * FROM drug_interactions").fetchall()
    terms = {d: terms_of(conn, d) for d in canon}
    results: list[dict[str, Any]] = []
    for a, b in itertools.combinations(canon, 2):
        if focus and focus not in (a, b):
            continue
        matches = []
        for r in rules:
            if (r["agent_a"] in terms[a] and r["agent_b"] in terms[b]) or (r["agent_a"] in terms[b] and r["agent_b"] in terms[a]):
                matches.append((r, _specificity(conn, r["agent_a"], r["agent_b"])))
        kept = [
            (r, s) for (r, s) in matches
            if not any(s2 > s and SEVERITY_RANK[r2["severity"]] >= SEVERITY_RANK[r["severity"]] for (r2, s2) in matches)
        ]
        for r, _ in kept:
            results.append({
                "drug_a": a, "drug_b": b, "rule": f"{r['agent_a']} × {r['agent_b']}", "severity": r["severity"],
                "mechanism": r["mechanism"], "clinical_effect": r["clinical_effect"],
                "management": r["management"], "evidence": r["evidence"],
            })
    results.sort(key=lambda x: -SEVERITY_RANK[x["severity"]])
    return results


def renal_findings(conn: sqlite3.Connection, drug: str, crcl: float | None, egfr: float | None) -> list[dict[str, Any]]:
    t = terms_of(conn, drug)
    out = []
    for r in conn.execute("SELECT * FROM renal_rules"):
        if r["agent"] not in t:
            continue
        value = crcl if r["metric"] == "crcl" else egfr
        if value is not None and value < r["threshold"]:
            out.append({
                "type": "renal", "severity": r["severity"], "rule": f"{r['agent']}: {r['metric']} < {r['threshold']:g}",
                "patient_value": value, "metric": r["metric"], "recommendation": r["recommendation"], "evidence": r["evidence"],
            })
    out.sort(key=lambda x: -SEVERITY_RANK[x["severity"]])
    return out


def renal_rules_below(conn: sqlite3.Connection, crcl: float) -> list[str]:
    """Human-readable renal rules triggered at a given CrCl (eGFR rules evaluated with CrCl as surrogate)."""
    lines = []
    for r in conn.execute("SELECT * FROM renal_rules ORDER BY agent, threshold"):
        if crcl < r["threshold"]:
            lines.append(f"{r['agent']} ({r['metric']} < {r['threshold']:g}, {r['severity']}): {r['recommendation']}")
    return lines


def allergy_findings(conn: sqlite3.Connection, drug: str, allergies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pterms = terms_of(conn, drug)
    cross = conn.execute("SELECT * FROM allergy_cross_reactivity").fetchall()
    out = []
    for al in allergies:
        allergen = resolve_drug_name(conn, al["allergen"])
        aterms = {allergen} | classes_of(conn, allergen)
        if allergen == drug or (allergen in pterms and _is_class(conn, allergen)):
            out.append({
                "type": "allergy", "severity": "contraindicated", "allergen": al["allergen"],
                "reaction": al.get("reaction"), "rule": f"documented allergy to {al['allergen']}",
                "recommendation": f"Do not give {drug}: patient has a documented {al.get('severity', '')} allergy "
                                  f"({al.get('reaction', 'reaction not recorded')}) to {al['allergen']}. Choose a non-cross-reactive alternative.",
            })
            continue
        matches = [(r, _specificity(conn, r["agent"])) for r in cross if r["allergen_class"] in aterms and r["agent"] in pterms]
        matches = [(r, s) for (r, s) in matches if not any(s2 > s for (_, s2) in matches)]
        for r, _ in matches:
            out.append({
                "type": "allergy_cross_reactivity", "severity": r["severity"], "allergen": al["allergen"],
                "reaction": al.get("reaction"), "rule": f"{r['allergen_class']} → {r['agent']}",
                "recommendation": r["note"],
            })
    out.sort(key=lambda x: -SEVERITY_RANK[x["severity"]])
    return out


def population_findings(conn: sqlite3.Connection, drug: str, age_years: float, pregnancy_status: str | None) -> list[dict[str, Any]]:
    t = terms_of(conn, drug)
    out = []
    if pregnancy_status and pregnancy_status.startswith("pregnant"):
        for r in conn.execute("SELECT * FROM pregnancy_rules"):
            if r["agent"] in t:
                out.append({"type": "pregnancy", "severity": r["severity"], "rule": f"pregnancy × {r['agent']}", "recommendation": r["note"]})
    for r in conn.execute("SELECT * FROM pediatric_rules"):
        if r["agent"] in t and age_years < r["max_age_years"]:
            out.append({"type": "pediatric", "severity": r["severity"], "rule": f"age < {r['max_age_years']} × {r['agent']}", "recommendation": r["note"]})
    if age_years >= 65:
        for r in conn.execute("SELECT * FROM geriatric_rules"):
            if r["agent"] in t:
                out.append({"type": "geriatric_beers", "severity": r["severity"], "rule": f"age ≥ 65 × {r['agent']}", "recommendation": r["note"]})
    return out


def duplicate_therapy(conn: sqlite3.Connection, drug: str, active: list[str]) -> list[dict[str, Any]]:
    out = []
    pcls = classes_of(conn, drug) & DUPLICATION_CLASSES
    for med in active:
        m = resolve_drug_name(conn, med)
        if m == drug:
            out.append({"type": "duplicate", "severity": "moderate", "rule": f"already taking {m}",
                        "recommendation": f"Patient is already on {m}; confirm whether this is a dose change rather than a new order."})
            continue
        shared = pcls & classes_of(conn, m)
        if shared:
            out.append({"type": "duplicate", "severity": "moderate", "rule": f"therapeutic duplication ({', '.join(sorted(shared))})",
                        "recommendation": f"{drug} and current {m} share class {', '.join(sorted(shared))}; avoid duplicate therapy unless intended."})
    return out
