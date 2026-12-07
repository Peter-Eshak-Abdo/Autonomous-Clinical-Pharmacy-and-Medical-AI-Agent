# 06 — Implementation & Verification Plan

Atomic steps; each has a command and an acceptance test. Commands are shown for bash; Windows PowerShell equivalents are in the README.

## Step 0 — Environment
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip check                                               # must print "No broken requirements found."
cp .env.example .env                                    # fill an LLM key (optional for tests)
```
Accept: `python -c "import fastmcp, langgraph, langchain_mcp_adapters, chromadb"` exits 0.

## Step 1 — Seed data files (`data/seed/*.json`, `data/clinical_docs/guidelines/*.md`)
Accept: `python -c "import json;d=json.load(open('data/seed/interactions.json'));assert len(d['interactions'])>=80"`; 20 patients; ≥ 60 formulary entries; 12 guideline files.

## Step 2 — `mcp_servers/common.py`
Paths (`ROOT`, `DATA_DIR`, `CLINIC_DB`, `API_CACHE_DB`), `get_db()`, `normalize_name()`, `CachedHttpClient`.
Accept: `pytest tests/test_mcp_servers.py -k cache`.

## Step 3 — Server 2 (calculators) then Server 3 (EHR) then Server 1 (OpenFDA)
Accept:
```bash
pytest tests/test_calculators.py -q                     # pure formula tests
pytest tests/test_mcp_servers.py -q                     # boots servers over stdio, lists tools, calls them
pytest tests/test_openfda_live.py -q                    # live; auto-skips if api.fda.gov unreachable
```

## Step 4 — Seed script stage 1 (SQLite)
```bash
python scripts/seed_real_medical_data.py --skip-fda --skip-index
```
Accept: tables populated; `SELECT count(*) FROM drug_interactions` ≥ 80.

## Step 5 — `backend/rag_store.py` + seed stages 2–4
```bash
python scripts/seed_real_medical_data.py                # live FDA labels + index
```
Accept: `pytest tests/test_rag_store.py -q` (metformin query test, filter test, threshold test).

## Step 6 — `backend/context_manager.py`
Accept: `pytest tests/test_context_manager.py -q` (token counts equal tiktoken; oversize history trimmed below budget; system message preserved; metrics reported).

## Step 7 — `backend/llm_factory.py` and `backend/prompt_lab.py`
Accept: `pytest tests/test_llm_factory.py tests/test_prompt_lab.py -q` (provider switch builds the right class; cost maths; four templates render; few-shot has 3 examples; live LLM tests skip without a key).

## Step 8 — `backend/clinical_nlp.py`, `backend/mcp_client.py`, `backend/graph_state.py`, `backend/graph_agent.py`
Accept: `pytest tests/test_graph_agent.py -q` (graph compiles with the expected nodes/edges; routers return expected targets; an end-to-end run against the real MCP servers and KB produces tool results, sources, a safety score; the loop executes when evidence is missing and stops at the cap).

## Step 9 — `backend/main.py`
```bash
uvicorn backend.main:app --port 8000
curl localhost:8000/api/health
```
Accept: `pytest tests/test_api.py -q` (health, tools, patients, inventory, kb stats/search, chat, chat/stream all 200 with valid JSON/SSE).

## Step 10 — Frontend
```bash
cd frontend && npm install && npm run build
```
Accept: build succeeds with zero TypeScript errors; `pytest tests/test_frontend_build.py` passes.

## Step 11 — Full verification
```bash
pytest -q -rs            # -rs prints the reason for every skip
```
Accept: 0 failures; skips only for unreachable live hosts or a missing LLM key.

## Step 12 — Run
```bash
uvicorn backend.main:app --reload --port 8000     # terminal 1
cd frontend && npm run dev                         # terminal 2 → http://localhost:5173
```
