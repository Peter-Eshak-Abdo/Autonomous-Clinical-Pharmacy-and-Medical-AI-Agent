"""MCP Server 2 — Clinical calculators & drug-interaction database (FastMCP, stdio).

Tools:
  calculate_creatinine_clearance, calculate_pediatric_dose, calculate_bmi_and_bsa, check_drug_interactions
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python mcp_servers/clinical_calculators_server.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastmcp import FastMCP

from mcp_servers.clinical_rules import (
    bmi_bsa,
    cockcroft_gault,
    find_interactions,
    pediatric_dose,
    renal_category,
    renal_rules_below,
)
from mcp_servers.common import SEVERITY_RANK, err, get_db, ok, resolve_drug_name

mcp = FastMCP(
    "clinical_calculators",
    instructions="Evidence-based clinical pharmacology calculators (Cockcroft-Gault, paediatric mg/kg dosing, BMI/BSA) "
    "and a curated SQLite drug-drug interaction database with mechanisms and management.",
)


@mcp.tool()
def calculate_creatinine_clearance(age_years: int, weight_kg: float, serum_creatinine_mg_dl: float, sex: str) -> dict:
    """Use when renal function must be estimated for drug dosing in an ADULT (age >= 18).

    Computes Cockcroft-Gault creatinine clearance (mL/min), assigns a renal category
    (Normal / Mild / Moderate / Severe impairment / Kidney failure) and lists renal dosing rules triggered.

    Args:
        age_years: Patient age in years (18-120).
        weight_kg: Body weight in kilograms (20-350).
        serum_creatinine_mg_dl: Serum creatinine in mg/dL (0.1-20).
        sex: "male" or "female".
    """
    try:
        sx = (sex or "").strip().lower()
        if sx not in {"male", "female", "m", "f"}:
            return err("sex must be 'male' or 'female'")
        if age_years < 18:
            return err("Cockcroft-Gault is validated only in adults; for children use the bedside Schwartz equation "
                       "(eGFR = 0.413 x height_cm / SCr).", age_years=age_years)
        if not 18 <= age_years <= 120:
            return err("age_years out of range (18-120)")
        if not 20 <= weight_kg <= 350:
            return err("weight_kg out of range (20-350)")
        if not 0.1 <= serum_creatinine_mg_dl <= 20:
            return err("serum_creatinine_mg_dl out of range (0.1-20)")
        crcl = cockcroft_gault(age_years, weight_kg, serum_creatinine_mg_dl, sx)
        with get_db() as conn:
            guidance = renal_rules_below(conn, crcl)
        return ok(
            crcl_ml_min=crcl,
            category=renal_category(crcl),
            formula="CrCl = ((140 - age) x weight_kg) / (72 x SCr_mg_dL) x 0.85 if female",
            inputs={"age_years": age_years, "weight_kg": weight_kg, "serum_creatinine_mg_dl": serum_creatinine_mg_dl,
                    "sex": "female" if sx.startswith("f") else "male"},
            dosing_guidance=guidance,
        )
    except Exception as exc:  # noqa: BLE001 - tools never raise
        return err(f"calculation failed: {exc}")


@mcp.tool()
def calculate_pediatric_dose(drug_name: str, weight_kg: float, dose_mg_per_kg_per_day: float,
                             frequency_per_day: int, max_daily_dose_mg: float) -> dict:
    """Use for weight-based (mg/kg/day) paediatric dosing; always enforces the maximum daily dose cap.

    Args:
        drug_name: Drug being dosed (e.g. "amoxicillin").
        weight_kg: Child's current weight in kg (0.5-150).
        dose_mg_per_kg_per_day: Prescribed total daily dose per kg (e.g. 90 for high-dose amoxicillin).
        frequency_per_day: Number of administrations per day (1-12).
        max_daily_dose_mg: Maximum total daily dose in mg (adult maximum), e.g. 4000.
    """
    try:
        if not drug_name or not drug_name.strip():
            return err("drug_name is required")
        if not 0.5 <= weight_kg <= 150:
            return err("weight_kg out of range (0.5-150)")
        if not 0 < dose_mg_per_kg_per_day <= 500:
            return err("dose_mg_per_kg_per_day out of range (0-500)")
        if not 1 <= frequency_per_day <= 12:
            return err("frequency_per_day out of range (1-12)")
        if max_daily_dose_mg <= 0:
            return err("max_daily_dose_mg must be > 0")
        res = pediatric_dose(weight_kg, dose_mg_per_kg_per_day, frequency_per_day, max_daily_dose_mg)
        alerts = []
        if res["capped"]:
            alerts.append(
                f"Calculated daily dose {res['calculated_daily_dose_mg']} mg exceeds the maximum {max_daily_dose_mg:g} mg/day; "
                f"dose capped to {res['final_daily_dose_mg']} mg/day."
            )
        return ok(
            drug_name=drug_name.strip().lower(), weight_kg=weight_kg, dose_mg_per_kg_per_day=dose_mg_per_kg_per_day,
            frequency_per_day=frequency_per_day, max_daily_dose_mg=max_daily_dose_mg, **res,
            formula="daily = weight x mg/kg/day (capped at max); per dose = daily / frequency",
            alerts=alerts,
        )
    except Exception as exc:  # noqa: BLE001
        return err(f"calculation failed: {exc}")


@mcp.tool()
def calculate_bmi_and_bsa(weight_kg: float, height_cm: float) -> dict:
    """Use to compute Body Mass Index (WHO class) and Mosteller Body Surface Area (m^2), e.g. for chemotherapy or obesity dosing.

    Args:
        weight_kg: Body weight in kg (0.5-350).
        height_cm: Height in cm (30-250).
    """
    try:
        if not 0.5 <= weight_kg <= 350:
            return err("weight_kg out of range (0.5-350)")
        if not 30 <= height_cm <= 250:
            return err("height_cm out of range (30-250)")
        return ok(weight_kg=weight_kg, height_cm=height_cm, **bmi_bsa(weight_kg, height_cm),
                  formulas={"bmi": "kg / m^2", "bsa_mosteller": "sqrt(height_cm x weight_kg / 3600)"})
    except Exception as exc:  # noqa: BLE001
        return err(f"calculation failed: {exc}")


@mcp.tool()
def check_drug_interactions(drug_list: list[str]) -> dict:
    """Use whenever two or more drugs are taken together to find clinically significant drug-drug interactions.

    Checks every pair against a curated database of drug- and class-level rules (e.g. warfarin x NSAID,
    SSRI x MAOI) and returns severity (contraindicated/major/moderate/minor), mechanism, clinical effect,
    management and reference.

    Args:
        drug_list: Generic or brand drug names, e.g. ["warfarin", "ibuprofen", "omeprazole"].
    """
    try:
        cleaned = [d for d in (drug_list or []) if isinstance(d, str) and d.strip()]
        with get_db() as conn:
            canon = []
            for d in cleaned:
                c = resolve_drug_name(conn, d)
                if c not in canon:
                    canon.append(c)
            if len(canon) < 2:
                return err("Provide at least two distinct drugs.", drugs=canon)
            found = find_interactions(conn, canon)
        summary = {k: sum(1 for i in found if i["severity"] == k) for k in SEVERITY_RANK}
        highest = found[0]["severity"] if found else "none"
        return ok(drugs=canon, interactions=found, summary=summary, highest_severity=highest,
                  pairs_checked=len(canon) * (len(canon) - 1) // 2)
    except Exception as exc:  # noqa: BLE001
        return err(f"interaction check failed: {exc}")


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
