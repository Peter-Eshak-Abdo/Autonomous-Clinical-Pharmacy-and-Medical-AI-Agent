"""FastAPI endpoints through the real app lifespan (MCP servers, KB, checkpointer)."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").status_code == 200
    r = client.get("/api/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["mcp"]["tools"] == 12
    assert all(v == "connected" for v in d["mcp"]["servers"].values())
    assert d["db"]["patients"] == 20 and d["kb"]["chunks"] > 0


def test_mcp_tools(client):
    d = client.get("/api/mcp/tools").json()
    assert d["total_tools"] == 12 and len(d["servers"]) == 3


def test_patients_and_inventory(client):
    p = client.get("/api/patients").json()
    assert p["count"] == 20 and p["patients"][0]["patient_id"] == "P001"
    one = client.get("/api/patients/P015").json()["patient"]
    assert one["allergies"][0]["allergen"] == "lisinopril"
    assert client.get("/api/patients/P999").status_code == 404
    inv = client.get("/api/inventory", params={"q": "statin"}).json()
    assert inv["count"] >= 4 and all("statin" in (i["drug_name"] + i["therapeutic_class"]).lower() for i in inv["items"])


def test_kb_endpoints(client):
    s = client.get("/api/kb/stats").json()
    assert s["chunks"] > 0 and s["dimension"] == 384
    r = client.post("/api/kb/search", json={"query": "high blood sugar pill kidney risk", "k": 5, "threshold": 0.3})
    assert r.status_code == 200 and r.json()["count"] >= 1
    assert client.post("/api/kb/search", json={"query": "x", "threshold": 2}).status_code == 422


def test_chat(client):
    r = client.post("/api/chat", json={"message": "Is ibuprofen 400 mg TID safe?", "patient_id": "P003", "prompt_mode": "cot"})
    assert r.status_code == 200
    d = r.json()
    assert d["answer"] and d["safety_score"] >= 75 and d["tool_results"] and d["thread_id"]


def test_chat_stream_sse(client):
    with client.stream("POST", "/api/chat/stream", json={"message": "Interactions between lithium and hydrochlorothiazide?"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    events = [l.split(":", 1)[1].strip() for l in body.splitlines() if l.startswith("event:")]
    assert events[0] == "start" and "final" in events and events[-1] == "done"
    final_line = body.split("event: final", 1)[1].split("data:", 1)[1].split("\n", 1)[0]
    assert json.loads(final_line)["alerts"]


def test_prompt_lab(client):
    prev = client.post("/api/prompt-lab/preview", json={"question": "Is metformin safe at eGFR 25?", "patient_id": "P002"}).json()
    assert [p["technique"] for p in prev["previews"]] == ["zero_shot", "one_shot", "few_shot", "cot"]
    r = client.post("/api/prompt-lab/compare", json={"question": "Is metformin safe at eGFR 25?"})
    from backend.llm_factory import is_llm_configured

    assert r.status_code == (200 if is_llm_configured() else 503)
