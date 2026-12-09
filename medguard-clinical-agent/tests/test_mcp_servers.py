"""Boot all 3 FastMCP servers over stdio via MultiServerMCPClient and call their tools."""
from __future__ import annotations

import sqlite3
import os

import pytest

from mcp_servers.common import CachedHttpClient, UpstreamUnavailable

EXPECTED = {
    "openfda_rxnorm": {"get_fda_drug_label", "get_fda_adverse_events", "get_fda_drug_recalls", "normalize_drug_rxnorm"},
    "clinical_calculators": {"calculate_creatinine_clearance", "calculate_pediatric_dose", "calculate_bmi_and_bsa", "check_drug_interactions"},
    "clinic_ehr_pharmacy": {"get_patient_profile", "check_pharmacy_inventory", "audit_prescription_safety", "log_clinical_intervention"},
}


async def test_servers_boot_and_expose_tools(hub):
    assert hub.status == {name: "connected" for name in EXPECTED}, hub.errors
    for server, tools in EXPECTED.items():
        assert {t.name for t in hub.tools[server]} == tools
    described = {s["name"]: s for s in hub.describe()}
    for s in described.values():
        for t in s["tools"]:
            assert t["description"].strip(), t["name"]
            assert t["input_schema"]["properties"], t["name"]
    req = described["clinical_calculators"]["tools"]
    crcl = next(t for t in req if t["name"] == "calculate_creatinine_clearance")
    assert set(crcl["input_schema"]["required"]) == {"age_years", "weight_kg", "serum_creatinine_mg_dl", "sex"}


async def test_creatinine_clearance_tool(hub):
    r = await hub.call("calculate_creatinine_clearance", {"age_years": 72, "weight_kg": 68, "serum_creatinine_mg_dl": 2.9, "sex": "male"})
    assert r["ok"] and r["server"] == "clinical_calculators"
    assert r["output"]["crcl_ml_min"] == pytest.approx(22.1, abs=0.1)
    assert r["output"]["category"] == "Severe impairment"
    assert any("metformin" in g for g in r["output"]["dosing_guidance"])


async def test_calculator_validation_errors(hub):
    r = await hub.call("calculate_creatinine_clearance", {"age_years": 8, "weight_kg": 25, "serum_creatinine_mg_dl": 0.4, "sex": "male"})
    assert not r["ok"] and "Schwartz" in r["output"]["error"]
    r = await hub.call("calculate_creatinine_clearance", {"age_years": 50, "weight_kg": 70, "serum_creatinine_mg_dl": 1, "sex": "x"})
    assert not r["ok"]


async def test_pediatric_and_bmi_tools(hub):
    r = await hub.call("calculate_pediatric_dose", {"drug_name": "amoxicillin", "weight_kg": 50, "dose_mg_per_kg_per_day": 90,
                                                    "frequency_per_day": 2, "max_daily_dose_mg": 4000})
    assert r["ok"] and r["output"]["capped"] and r["output"]["dose_per_administration_mg"] == 2000 and r["output"]["alerts"]
    r = await hub.call("calculate_bmi_and_bsa", {"weight_kg": 102, "height_cm": 175})
    assert r["output"]["bmi"] == 33.3 and r["output"]["bsa_m2"] == pytest.approx(2.23, abs=0.01)


async def test_interaction_tool(hub):
    r = await hub.call("check_drug_interactions", {"drug_list": ["warfarin", "ibuprofen", "Prilosec", "clopidogrel"]})
    o = r["output"]
    assert r["ok"] and o["highest_severity"] == "major"
    rules = {i["rule"] for i in o["interactions"]}
    assert {"warfarin × nsaid", "clopidogrel × ppi_cyp2c19", "warfarin × antiplatelet"} <= rules
    bad = await hub.call("check_drug_interactions", {"drug_list": ["warfarin"]})
    assert not bad["ok"]


async def test_patient_profile_tool(hub):
    r = await hub.call("get_patient_profile", {"patient_id_or_name": "p003"})
    p = r["output"]["patient"]
    assert r["ok"] and p["patient_id"] == "P003"
    assert {m["drug_name"] for m in p["medications"]} >= {"warfarin", "metoprolol"}
    assert p["computed_crcl_ml_min"] == pytest.approx(22.1, abs=0.1)
    missing = await hub.call("get_patient_profile", {"patient_id_or_name": "P999"})
    assert not missing["ok"]


async def test_inventory_tool(hub):
    r = await hub.call("check_pharmacy_inventory", {"drug_name": "Lipitor"})
    o = r["output"]
    assert r["ok"] and o["drug_name"] == "atorvastatin" and o["in_stock"]
    assert any(a["drug_name"] == "rosuvastatin" for a in o["item"]["generic_alternatives"])
    out = await hub.call("check_pharmacy_inventory", {"drug_name": "valsartan"})
    assert out["output"]["in_stock"] is False


async def test_audit_tool_verdicts(hub):
    unsafe = (await hub.call("audit_prescription_safety", {"patient_id": "P003", "proposed_drug": "ibuprofen", "proposed_dose": "400 mg TID"}))["output"]
    assert unsafe["verdict"] == "UNSAFE"
    types = {f["type"] for f in unsafe["findings"]}
    assert {"interaction", "renal"} <= types
    allergy = (await hub.call("audit_prescription_safety", {"patient_id": "P013", "proposed_drug": "amoxicillin", "proposed_dose": "45 mg/kg BID"}))["output"]
    assert allergy["verdict"] == "UNSAFE" and allergy["findings"][0]["type"] == "allergy"
    preg = (await hub.call("audit_prescription_safety", {"patient_id": "P009", "proposed_drug": "lisinopril", "proposed_dose": "10 mg daily"}))["output"]
    assert preg["verdict"] == "UNSAFE" and any(f["type"] == "pregnancy" for f in preg["findings"])
    safe = (await hub.call("audit_prescription_safety", {"patient_id": "P001", "proposed_drug": "acetaminophen", "proposed_dose": "500 mg PRN"}))["output"]
    assert safe["verdict"] == "SAFE"
    with sqlite3.connect(os.environ["MEDGUARD_CLINIC_DB"]) as c:
        assert c.execute("SELECT count(*) FROM prescription_audits").fetchone()[0] >= 4


async def test_log_intervention_persists(hub):
    r = await hub.call("log_clinical_intervention", {"patient_id": "P003", "pharmacist_note": "Ibuprofen requested with warfarin and CKD4",
                                                     "severity": "high", "recommendation": "Use acetaminophen instead"})
    assert r["ok"]
    iid = r["output"]["intervention_id"]
    with sqlite3.connect(os.environ["MEDGUARD_CLINIC_DB"]) as c:
        row = c.execute("SELECT patient_id, severity FROM clinical_interventions WHERE intervention_id=?", (iid,)).fetchone()
    assert row == ("P003", "high")
    bad = await hub.call("log_clinical_intervention", {"patient_id": "P003", "pharmacist_note": "x", "severity": "urgent", "recommendation": "y"})
    assert not bad["ok"]


async def test_unknown_tool_is_handled(hub):
    r = await hub.call("does_not_exist", {})
    assert r["ok"] is False and "unknown" in r["output"]["error"]


def test_http_cache_unreachable_without_cache(tmp_path):
    client = CachedHttpClient(cache_path=tmp_path / "c.db")
    with pytest.raises(UpstreamUnavailable):
        client.get_json("https://medguard-nonexistent-host.invalid/x.json")


def test_http_cache_roundtrip(tmp_path):
    from tests.conftest import require_host

    require_host("https://pypi.org/pypi/httpx/json")
    client = CachedHttpClient(cache_path=tmp_path / "c.db")
    data, src = client.get_json("https://pypi.org/pypi/httpx/json")
    assert src == "live" and data["info"]["name"].lower() == "httpx"
    data2, src2 = client.get_json("https://pypi.org/pypi/httpx/json")
    assert src2 == "cache" and data2["info"]["name"] == data["info"]["name"]


async def test_in_memory_mcp_hub(monkeypatch):
    from backend.mcp_client import MCPHub, mcp_transport_mode

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("MCP_TRANSPORT", raising=False)
    assert mcp_transport_mode() == "in_memory"

    async with MCPHub(transport="in_memory") as mem_hub:
        assert mem_hub.status == {name: "connected" for name in EXPECTED}, mem_hub.errors
        assert len(mem_hub.all_tools()) == 12
        bmi = await mem_hub.call("calculate_bmi_and_bsa", {"weight_kg": 70, "height_cm": 175})
        assert bmi["ok"] and bmi["output"]["bmi"] == 22.9
        pat = await mem_hub.call("get_patient_profile", {"patient_id_or_name": "P003"})
        assert pat["ok"] and pat["output"]["patient"]["patient_id"] == "P003"
