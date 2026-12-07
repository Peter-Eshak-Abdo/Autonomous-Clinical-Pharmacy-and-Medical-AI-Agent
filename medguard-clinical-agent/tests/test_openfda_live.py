"""Live OpenFDA / RxNorm calls through MCP Server 1 (skipped with a reason when the hosts are unreachable)."""
from __future__ import annotations

import pytest

from tests.conftest import require_host

pytestmark = pytest.mark.live_network


@pytest.fixture(autouse=True, scope="module")
def _fda():
    require_host("https://api.fda.gov/drug/label.json?limit=1")


async def test_fda_label_warfarin(hub):
    r = await hub.call("get_fda_drug_label", {"drug_name": "warfarin"})
    assert r["ok"], r["output"]
    lab = r["output"]["label"]
    assert any("WARFARIN" in g.upper() for g in lab["generic_names"])
    assert "bleeding" in lab.get("boxed_warning", "").lower()
    assert lab.get("drug_interactions")


async def test_fda_adverse_events(hub):
    r = await hub.call("get_fda_adverse_events", {"drug_name": "atorvastatin", "limit": 5})
    o = r["output"]
    assert r["ok"] and len(o["top_reactions"]) == 5 and o["total_reports"] > 1000
    assert all(x["count"] > 0 for x in o["top_reactions"])


async def test_fda_recalls(hub):
    r = await hub.call("get_fda_drug_recalls", {"drug_name": "valsartan", "limit": 3})
    o = r["output"]
    assert r["ok"] and o["total_recalls"] > 0 and o["recalls"][0]["classification"].startswith("Class")


async def test_rxnorm_brand_to_ingredient(hub):
    require_host("https://rxnav.nlm.nih.gov/REST/version.json")
    r = await hub.call("normalize_drug_rxnorm", {"drug_name": "Lipitor"})
    o = r["output"]
    assert r["ok"] and o["rxcui"]
    assert any(i["name"].lower() == "atorvastatin" for i in o["ingredients"])
