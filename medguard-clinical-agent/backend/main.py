"""MedGuard FastAPI backend.

Run:  uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from backend.config import configure_tracing, settings
from backend.graph_agent import NODE_NAMES, ClinicalAgent, open_checkpointer
from backend.llm_factory import get_llm, is_llm_configured, llm_info
from backend.mcp_client import MCPHub
from backend.prompt_lab import TECHNIQUES, compare_techniques, patient_context_text, render_prompt_preview
from backend.rag_store import ClinicalKnowledgeBase

log = logging.getLogger("medguard.api")
PromptMode = Literal["zero_shot", "one_shot", "few_shot", "cot"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.tracing = configure_tracing()
    if not settings.clinic_db.exists():
        try:
            from scripts.seed_real_medical_data import seed_sqlite

            seed_sqlite(settings.clinic_db)
        except Exception as exc:  # noqa: BLE001
            log.error("Failed to seed clinic DB on startup: %s", exc)
    app.state.kb = ClinicalKnowledgeBase()
    try:
        _ = app.state.kb.embeddings  # load embedding client/model once at startup
        if app.state.kb.needs_reindex():
            log.info("Scheduling background ChromaDB reindex for %s", app.state.kb.embeddings.model_id)
            app.state.reindex_task = asyncio.create_task(asyncio.to_thread(app.state.kb.ensure_index))
    except Exception as exc:  # noqa: BLE001
        log.error("Knowledge base initialization/index check failed: %s", exc)
    hub = MCPHub()
    await hub.start()
    app.state.hub = hub
    async with open_checkpointer() as (checkpointer, kind):
        app.state.checkpointer_kind = kind
        try:
            app.state.agent = ClinicalAgent(hub, app.state.kb, checkpointer=checkpointer)
        except Exception as exc:  # noqa: BLE001 - e.g. invalid provider config: fall back to deterministic mode
            log.error("LLM initialisation failed (%s); running in deterministic evidence mode", exc)
            app.state.agent = ClinicalAgent(hub, app.state.kb, checkpointer=checkpointer, use_llm=False)
        try:
            yield
        finally:
            await hub.stop()


app = FastAPI(title="MedGuard Clinical Pharmacy Agent", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


# ------------------------------------------------------------------ models
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    thread_id: str | None = None
    patient_id: str | None = None
    prompt_mode: PromptMode = "cot"


class PromptLabRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    patient_id: str | None = None
    techniques: list[PromptMode] | None = None


class KBSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    drug_name: str | None = None
    category: str | None = None


def _db() -> sqlite3.Connection:
    if not settings.clinic_db.exists():
        raise HTTPException(503, "Clinic database missing. Run: python scripts/seed_real_medical_data.py")
    c = sqlite3.connect(str(settings.clinic_db))
    c.row_factory = sqlite3.Row
    return c


# ------------------------------------------------------------------ endpoints
@app.get("/health")
async def render_health() -> dict[str, str]:
    """Lightweight liveness check for Render (default /health path)."""
    return {"status": "ok"}


@app.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    st = request.app.state
    patients = 0
    try:
        with _db() as c:
            patients = c.execute("SELECT count(*) FROM patients").fetchone()[0]
    except HTTPException:
        pass
    return {
        "status": "ok", "llm": {**llm_info(), "mode": "llm" if st.agent.llm else "deterministic"},
        "mcp": {"transport": st.hub.transport, "servers": st.hub.status, "tools": len(st.hub.all_tools()), "errors": st.hub.errors},
        "kb": {"chunks": st.kb.count(), "embedding_backend": st.kb.embeddings.backend},
        "db": {"patients": patients}, "checkpointer": st.checkpointer_kind, "langsmith_tracing": st.tracing,
        "graph": {"nodes": NODE_NAMES, "safety_threshold": settings.safety_threshold, "max_safety_loops": settings.max_safety_loops},
    }


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request) -> dict[str, Any]:
    return await request.app.state.agent.run(req.message, req.thread_id, req.patient_id, req.prompt_mode)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> EventSourceResponse:
    agent: ClinicalAgent = request.app.state.agent

    async def gen():
        try:
            async for ev in agent.stream(req.message, req.thread_id, req.patient_id, req.prompt_mode):
                yield {"event": ev["event"], "data": json.dumps(ev["data"], ensure_ascii=False, default=str)}
        except Exception as exc:  # noqa: BLE001
            log.exception("stream failed")
            yield {"event": "error", "data": json.dumps({"detail": f"{type(exc).__name__}: {exc}"})}
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(gen())


@app.post("/api/prompt-lab/compare")
async def prompt_lab_compare(req: PromptLabRequest, request: Request) -> dict[str, Any]:
    if not is_llm_configured():
        raise HTTPException(503, f"No LLM configured: set LLM_PROVIDER and its API key in .env (current: {llm_info()['provider']}). "
                                 "Use /api/prompt-lab/preview to inspect the prompts without an LLM.")
    profile = await _profile(request, req.patient_id)
    results = await compare_techniques(req.question, patient_context_text(profile), req.techniques, get_llm(with_fallbacks=True))
    return {"question": req.question, "patient_id": req.patient_id, "llm": llm_info(), "results": results}


@app.post("/api/prompt-lab/preview")
async def prompt_lab_preview(req: PromptLabRequest, request: Request) -> dict[str, Any]:
    profile = await _profile(request, req.patient_id)
    return {"question": req.question, "techniques": TECHNIQUES,
            "previews": render_prompt_preview(req.question, patient_context_text(profile))}


async def _profile(request: Request, patient_id: str | None) -> dict | None:
    if not patient_id:
        return None
    r = await request.app.state.hub.call("get_patient_profile", {"patient_id_or_name": patient_id})
    if not r["ok"]:
        raise HTTPException(404, r["output"].get("error", "patient not found"))
    return r["output"]["patient"]


@app.get("/api/mcp/tools")
async def mcp_tools(request: Request) -> dict[str, Any]:
    servers = request.app.state.hub.describe()
    return {"servers": servers, "total_tools": sum(len(s["tools"]) for s in servers)}


@app.get("/api/patients")
async def patients() -> dict[str, Any]:
    with _db() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT patient_id, display_name, age_years, sex, weight_kg, serum_creatinine_mg_dl, egfr_ml_min_1_73m2, "
            "pregnancy_status, notes FROM patients ORDER BY patient_id")]
        for r in rows:
            r["medication_count"] = c.execute("SELECT count(*) FROM patient_medications WHERE patient_id=?", (r["patient_id"],)).fetchone()[0]
            r["allergies"] = [a[0] for a in c.execute("SELECT allergen FROM patient_allergies WHERE patient_id=?", (r["patient_id"],))]
    return {"patients": rows, "count": len(rows)}


@app.get("/api/patients/{patient_id}")
async def patient(patient_id: str, request: Request) -> dict[str, Any]:
    return {"patient": await _profile(request, patient_id)}


@app.get("/api/inventory")
async def inventory(q: str | None = None) -> dict[str, Any]:
    with _db() as c:
        if q:
            rows = c.execute("SELECT * FROM formulary WHERE drug_name LIKE ? OR brand_names LIKE ? OR therapeutic_class LIKE ? "
                             "ORDER BY drug_name", (f"%{q}%",) * 3)
        else:
            rows = c.execute("SELECT * FROM formulary ORDER BY drug_name")
        items = [dict(r) for r in rows]
    for i in items:
        i["low_stock"] = i["stock_quantity"] <= i["reorder_level"]
    return {"items": items, "count": len(items)}


@app.get("/api/kb/stats")
async def kb_stats(request: Request) -> dict[str, Any]:
    return request.app.state.kb.stats()


@app.post("/api/kb/search")
async def kb_search(req: KBSearchRequest, request: Request) -> dict[str, Any]:
    results = request.app.state.kb.search(req.query, k=req.k, threshold=req.threshold, drug_name=req.drug_name, category=req.category)
    return {"query": req.query, "threshold": req.threshold, "results": [r.model_dump() for r in results], "count": len(results)}


@app.get("/api/interventions")
async def interventions() -> dict[str, Any]:
    with _db() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM clinical_interventions ORDER BY intervention_id DESC LIMIT 100")]
    return {"interventions": rows}


# ------------------------------------------------------------------ built frontend (single-command startup)
from backend.config import ROOT as _ROOT

_DIST = _ROOT / "frontend" / "dist"
if _DIST.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="frontend")
else:
    @app.api_route("/", methods=["GET", "HEAD"])
    async def root_status() -> dict[str, str]:
        return {"status": "ok", "service": "medguard-clinical-agent", "health": "/api/health"}
