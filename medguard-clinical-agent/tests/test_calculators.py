"""Pure clinical formulas and the SQLite rule engine (real seeded database)."""
from __future__ import annotations

import pytest

from mcp_servers.clinical_rules import (
    allergy_findings, bmi_bsa, cockcroft_gault, find_interactions, pediatric_dose, population_findings,
    renal_category, renal_findings,
)


def test_cockcroft_gault_male_and_female():
    # ((140-72) * 68) / (72 * 2.9) = 22.15
    assert cockcroft_gault(72, 68, 2.9, "male") == pytest.approx(22.1, abs=0.05)
    assert cockcroft_gault(72, 68, 2.9, "female") == pytest.approx(22.15 * 0.85, abs=0.06)
    assert cockcroft_gault(40, 72, 1.0, "male") == pytest.approx(100.0, abs=0.05)


@pytest.mark.parametrize("crcl,cat", [(95, "Normal"), (75, "Mild impairment"), (45, "Moderate impairment"),
                                      (20, "Severe impairment"), (10, "Kidney failure (ESRD)")])
def test_renal_categories(crcl, cat):
    assert renal_category(crcl) == cat


def test_pediatric_dose_and_cap():
    r = pediatric_dose(21, 90, 2, 4000)
    assert r == {"calculated_daily_dose_mg": 1890.0, "final_daily_dose_mg": 1890.0, "dose_per_administration_mg": 945.0, "capped": False}
    capped = pediatric_dose(60, 90, 2, 4000)
    assert capped["capped"] and capped["final_daily_dose_mg"] == 4000 and capped["dose_per_administration_mg"] == 2000


def test_bmi_bsa():
    r = bmi_bsa(70, 175)
    assert r["bmi"] == 22.9 and r["bmi_category"] == "Normal weight"
    assert r["bsa_m2"] == pytest.approx(1.84, abs=0.01)
    assert bmi_bsa(102, 175)["bmi_category"] == "Obesity class I"


def test_seed_counts(clinic_db):
    count = lambda t: clinic_db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]  # noqa: E731
    assert count("patients") == 20
    assert count("formulary") >= 60
    assert count("drug_interactions") >= 80


@pytest.mark.parametrize("a,b,severity", [
    ("warfarin", "ibuprofen", "major"), ("warfarin", "amiodarone", "major"), ("metformin", "iodinated contrast media", "major"),
    ("lisinopril", "spironolactone", "major"), ("sertraline", "phenelzine", "contraindicated"),
    ("clopidogrel", "omeprazole", "major"), ("simvastatin", "clarithromycin", "contraindicated"),
    ("ciprofloxacin", "calcium carbonate", "major"), ("digoxin", "amiodarone", "major"), ("lithium", "ibuprofen", "major"),
    ("nitroglycerin", "sildenafil", "contraindicated"), ("oxycodone", "alprazolam", "major"),
])
def test_mandatory_interactions(clinic_db, a, b, severity):
    found = find_interactions(clinic_db, [a, b])
    assert found, f"{a}+{b} missing"
    assert found[0]["severity"] == severity
    assert found[0]["mechanism"] and found[0]["management"] and found[0]["evidence"]


def test_specific_rule_suppresses_generic_duplicate(clinic_db):
    found = find_interactions(clinic_db, ["simvastatin", "clarithromycin"])
    assert [f["rule"] for f in found] == ["simvastatin × clarithromycin"]


def test_class_level_qt_rule(clinic_db):
    found = find_interactions(clinic_db, ["amiodarone", "citalopram"])
    assert any(f["rule"] == "qt_prolonging × qt_prolonging" for f in found)


def test_brand_names_resolve(clinic_db):
    found = find_interactions(clinic_db, ["Coumadin", "Advil"])
    assert found and found[0]["drug_a"] == "warfarin" and found[0]["drug_b"] == "ibuprofen"


def test_no_false_positive(clinic_db):
    assert find_interactions(clinic_db, ["amoxicillin", "acetaminophen"]) == []


def test_allergy_direct_and_cross_reactivity(clinic_db):
    pen = [{"allergen": "penicillin", "reaction": "rash", "severity": "moderate"}]
    assert allergy_findings(clinic_db, "amoxicillin", pen)[0]["severity"] == "contraindicated"
    assert allergy_findings(clinic_db, "cephalexin", pen)[0]["severity"] == "moderate"
    assert allergy_findings(clinic_db, "azithromycin", pen) == []
    ace = [{"allergen": "lisinopril", "reaction": "angioedema", "severity": "severe"}]
    assert allergy_findings(clinic_db, "enalapril", ace)[0]["severity"] == "contraindicated"


def test_renal_rules(clinic_db):
    f = renal_findings(clinic_db, "metformin", crcl=25, egfr=22)
    assert f[0]["severity"] == "contraindicated"
    assert renal_findings(clinic_db, "metformin", crcl=90, egfr=95) == []
    assert renal_findings(clinic_db, "ibuprofen", crcl=22, egfr=22)[0]["severity"] == "major"


def test_population_rules(clinic_db):
    assert any(f["type"] == "pregnancy" and f["severity"] == "contraindicated"
               for f in population_findings(clinic_db, "lisinopril", 30, "pregnant_24_weeks"))
    assert any(f["type"] == "pediatric" for f in population_findings(clinic_db, "codeine", 6, None))
    assert any(f["type"] == "geriatric_beers" for f in population_findings(clinic_db, "lorazepam", 81, None))
