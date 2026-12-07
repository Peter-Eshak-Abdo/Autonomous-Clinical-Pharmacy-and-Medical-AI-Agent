"""MCP Server 3 — Clinic EHR & pharmacy formulary (FastMCP, stdio, SQLite data/clinic.db).

Tools:
  get_patient_profile, check_pharmacy_inventory, audit_prescription_safety, log_clinical_intervention
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastmcp import FastMCP

from mcp_servers.clinical_rules import (
    allergy_findings,
    cockcroft_gault,
    duplicate_therapy,
    find_interactions,
    population_findings,
    renal_category,
    renal_findings,
)
from mcp_servers.common import SEVERITY_RANK, err, get_db, ok, resolve_drug_name

mcp = FastMCP(
    "clinic_ehr_pharmacy",
    instructions="Clinic electronic health record (synthetic anonymised patients) and pharmacy formulary: patient "
    "profiles, stock checks, prescription safety audits and pharmacist intervention logging.",
)


def _load_patient(conn, patient_id_or_name: str) -> dict | None:
    q = (patient_id_or_name or "").strip()
    row = conn.execute("SELECT * FROM patients WHERE upper(patient_id)=upper(?)", (q,)).fetchone()
    if row is None and q:
        row = conn.execute("SELECT * FROM patients WHERE display_name LIKE ? ORDER BY patient_id LIMIT 1", (f"%{q}%",)).fetchone()
    if row is None:
        return None
    p = dict(row)
    pid = p["patient_id"]
    p["allergies"] = [dict(r) for r in conn.execute(
        "SELECT allergen, reaction, severity FROM patient_allergies WHERE patient_id=?", (pid,))]
    p["medications"] = [dict(r) for r in conn.execute(
        "SELECT drug_name, dose, frequency, indication, start_date FROM patient_medications WHERE patient_id=?", (pid,))]
    p["diagnoses"] = [dict(r) for r in conn.execute(
        "SELECT diagnosis, icd10 FROM patient_diagnoses WHERE patient_id=?", (pid,))]
    if p["age_years"] >= 18 and p.get("serum_creatinine_mg_dl"):
        crcl = cockcroft_gault(p["age_years"], p["weight_kg"], p["serum_creatinine_mg_dl"], p["sex"])
        p["computed_crcl_ml_min"] = crcl
        p["renal_category"] = renal_category(crcl)
    else:
        p["computed_crcl_ml_min"] = None
        p["renal_category"] = "Paediatric — use Schwartz eGFR" if p["age_years"] < 18 else "unknown"
    return p


@mcp.tool()
def get_patient_profile(patient_id_or_name: str) -> dict:
    """Use FIRST whenever a question concerns a specific patient (e.g. "P003" or a name).

    Returns demographics, weight/height, labs (serum creatinine, eGFR, HbA1c, potassium, INR, ALT),
    allergies, active medications, diagnoses and a computed Cockcroft-Gault CrCl.

    Args:
        patient_id_or_name: Patient ID such as "P003" or part of the display name.
    """
    try:
        with get_db() as conn:
            p = _load_patient(conn, patient_id_or_name)
        if p is None:
            return err(f"No patient found for '{patient_id_or_name}'.")
        return ok(patient=p)
    except Exception as exc:  # noqa: BLE001
        return err(f"patient lookup failed: {exc}")


@mcp.tool()
def check_pharmacy_inventory(drug_name: str) -> dict:
    """Use to check whether a drug is on the clinic formulary and in stock, its strengths/forms, Rx status and same-class alternatives.

    Args:
        drug_name: Generic or brand name, e.g. "Lipitor" or "atorvastatin".
    """
    try:
        if not drug_name or not drug_name.strip():
            return err("drug_name is required")
        with get_db() as conn:
            canon = resolve_drug_name(conn, drug_name)
            row = conn.execute("SELECT * FROM formulary WHERE drug_name=?", (canon,)).fetchone()
            if row is None:
                return ok(drug_name=canon, on_formulary=False, in_stock=False,
                          message=f"{canon} is not on the clinic formulary; non-formulary request required.")
            item = dict(row)
            alts = [dict(r) for r in conn.execute(
                "SELECT drug_name, strengths, stock_quantity FROM formulary WHERE therapeutic_class=? AND drug_name<>? "
                "AND stock_quantity>0 ORDER BY drug_name", (item["therapeutic_class"], canon))]
        item.update(
            on_formulary=True,
            in_stock=item["stock_quantity"] > 0,
            low_stock=item["stock_quantity"] <= item["reorder_level"],
            generic_alternatives=alts,
        )
        return ok(drug_name=canon, item=item, on_formulary=True, in_stock=item["in_stock"])
    except Exception as exc:  # noqa: BLE001
        return err(f"inventory lookup failed: {exc}")


@mcp.tool()
def audit_prescription_safety(patient_id: str, proposed_drug: str, proposed_dose: str) -> dict:
    """Use before dispensing/prescribing a NEW drug for a specific patient to get a SAFE / CAUTION / UNSAFE verdict.

    Cross-checks allergies (incl. cross-reactivity), interactions with every active medication, renal
    function (CrCl/eGFR rules), pregnancy/paediatric/geriatric (Beers) rules, duplicate therapy and
    formulary stock. The audit is recorded in the database.

    Args:
        patient_id: Patient ID such as "P003".
        proposed_drug: Drug to be started, e.g. "ibuprofen".
        proposed_dose: Proposed dose and frequency, e.g. "400 mg three times daily".
    """
    try:
        with get_db() as conn:
            p = _load_patient(conn, patient_id)
            if p is None:
                return err(f"No patient found for '{patient_id}'.")
            drug = resolve_drug_name(conn, proposed_drug)
            if not drug:
                return err("proposed_drug is required")
            active = [m["drug_name"] for m in p["medications"]]
            findings: list[dict] = []
            findings += allergy_findings(conn, drug, p["allergies"])
            for i in find_interactions(conn, [drug] + active, focus=drug):
                other = i["drug_b"] if i["drug_a"] == drug else i["drug_a"]
                findings.append({"type": "interaction", "severity": i["severity"], "rule": i["rule"],
                                 "with_drug": other, "mechanism": i["mechanism"],
                                 "clinical_effect": i["clinical_effect"], "recommendation": i["management"],
                                 "evidence": i["evidence"]})
            findings += renal_findings(conn, drug, p["computed_crcl_ml_min"], p["egfr_ml_min_1_73m2"])
            findings += population_findings(conn, drug, p["age_years"], p.get("pregnancy_status"))
            findings += duplicate_therapy(conn, drug, active)
            form = conn.execute("SELECT stock_quantity, strengths FROM formulary WHERE drug_name=?", (drug,)).fetchone()
            if form is None:
                findings.append({"type": "formulary", "severity": "minor", "rule": "non-formulary",
                                 "recommendation": f"{drug} is not on the formulary; request non-formulary approval."})
            elif form["stock_quantity"] <= 0:
                findings.append({"type": "formulary", "severity": "minor", "rule": "out of stock",
                                 "recommendation": f"{drug} is out of stock; consider a same-class alternative."})
            findings.sort(key=lambda f: -SEVERITY_RANK.get(f["severity"], 0))
            n_major = sum(1 for f in findings if f["severity"] == "major")
            if any(f["severity"] == "contraindicated" for f in findings) or n_major >= 2:
                verdict = "UNSAFE"
            elif any(f["severity"] in ("major", "moderate") for f in findings):
                verdict = "CAUTION"
            else:
                verdict = "SAFE"
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO prescription_audits (patient_id, proposed_drug, proposed_dose, verdict, findings_json, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (p["patient_id"], drug, proposed_dose, verdict, json.dumps(findings), now),
            )
            conn.commit()
        return ok(
            patient_id=p["patient_id"], proposed_drug=drug, proposed_dose=proposed_dose, verdict=verdict,
            findings=findings,
            summary={k: sum(1 for f in findings if f["severity"] == k) for k in SEVERITY_RANK},
            patient_context={"age_years": p["age_years"], "sex": p["sex"], "weight_kg": p["weight_kg"],
                             "crcl_ml_min": p["computed_crcl_ml_min"], "egfr": p["egfr_ml_min_1_73m2"],
                             "allergies": [a["allergen"] for a in p["allergies"]], "active_medications": active,
                             "pregnancy_status": p.get("pregnancy_status")},
            audited_at=now,
            note="Dose magnitude is not validated against label maximums by this audit; verify with the FDA label.",
        )
    except Exception as exc:  # noqa: BLE001
        return err(f"prescription audit failed: {exc}")


@mcp.tool()
def log_clinical_intervention(patient_id: str, pharmacist_note: str, severity: str, recommendation: str) -> dict:
    """Use to permanently record a pharmacist's clinical intervention (audit trail) for a patient.

    Args:
        patient_id: Patient ID such as "P003".
        pharmacist_note: What was found, e.g. "Warfarin + ibuprofen requested".
        severity: One of "low", "moderate", "high", "critical".
        recommendation: Action recommended to the prescriber.
    """
    try:
        sev = (severity or "").strip().lower()
        if sev not in {"low", "moderate", "high", "critical"}:
            return err("severity must be one of low, moderate, high, critical")
        if not pharmacist_note or not recommendation:
            return err("pharmacist_note and recommendation are required")
        with get_db() as conn:
            row = conn.execute("SELECT patient_id FROM patients WHERE upper(patient_id)=upper(?)", (patient_id.strip(),)).fetchone()
            if row is None:
                return err(f"No patient found for '{patient_id}'.")
            now = datetime.now(timezone.utc).isoformat()
            cur = conn.execute(
                "INSERT INTO clinical_interventions (patient_id, pharmacist_note, severity, recommendation, created_at) VALUES (?,?,?,?,?)",
                (row["patient_id"], pharmacist_note.strip(), sev, recommendation.strip(), now),
            )
            conn.commit()
        return ok(intervention_id=cur.lastrowid, patient_id=row["patient_id"], severity=sev, created_at=now)
    except Exception as exc:  # noqa: BLE001
        return err(f"logging failed: {exc}")


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
