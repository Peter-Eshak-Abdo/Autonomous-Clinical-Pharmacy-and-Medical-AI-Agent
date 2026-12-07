# MedGuard — Autonomous Clinical Pharmacy & Medical Decision-Support Agent

MedGuard is a LangGraph agent that checks prescriptions the way a clinical pharmacist would. It reads the
patient's chart, calculates kidney function, checks interactions, allergies, renal, paediatric, pregnancy and
geriatric rules, searches clinical guidelines in ChromaDB, pulls live FDA safety data, scores its own
evidence, loops back for more when the evidence is weak, and answers in English or Arabic with every claim
cited.

> **Clinical disclaimer.** MedGuard is decision support for licensed professionals. It does not replace
> clinical judgment. The 20 patients in the clinic database are synthetic records; no real patient data is used.

## Quick start (one command)

Prerequisites: **Python 3.11–3.13** and **Node.js 20+**.

| OS | Command |
|----|---------|
| Windows (PowerShell) | `powershell -ExecutionPolicy Bypass -File .\start.ps1` |
| macOS / Linux | `./start.sh` |

The script creates `.venv`, installs the pinned requirements, copies `.env.example` to `.env`, seeds the
databases on first run (including live OpenFDA labels), builds the React UI and serves everything at
**http://localhost:8000**.

Add an LLM key to `.env` to get synthesized answers (see [LLM providers](#llm-providers)). Without a key,
MedGuard still runs end to end in **evidence mode**: every MCP tool, RAG search, safety score and alert is
real, and the answer is a deterministic evidence report instead of generated prose.

### Manual steps (same thing, one at a time)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # Windows: copy .env.example .env
python scripts/seed_real_medical_data.py   # SQLite clinic DB + FDA labels + ChromaDB index
cd frontend && npm install && npm run build && cd ..
uvicorn backend.main:app --port 8000       # open http://localhost:8000
```

Frontend dev mode with hot reload: keep uvicorn running and run `npm run dev` in `frontend/`
(http://localhost:5173, `/api` is proxied to port 8000).

## What is inside

```
backend/            FastAPI app, LangGraph agent, LLM factory, context manager, prompt lab, RAG store
mcp_servers/        3 FastMCP servers (stdio): openfda_rxnorm, clinical_calculators, clinic_ehr_pharmacy
scripts/            seed_real_medical_data.py
data/seed/          source JSON for patients, formulary, interactions, renal/allergy/pregnancy rules
data/clinical_docs/ guideline markdown (12 docs) + FDA labels fetched at seed time
frontend/           React 19 + Vite + Tailwind v4 dark UI (3 tabs)
tests/              pytest suite (unit, MCP stdio, RAG, agent end to end, API, frontend build)
docs/               01 PRD … 06 implementation plan, incl. the concepts & viva guide
```

### The agent graph

`context_guard → intent_router → (rag_retriever | mcp_tool_agent | hybrid_clinical_pipeline) →
clinical_safety_evaluator → (loop back if score < 75 and loops < 2) → final_synthesizer`

* **context_guard** detects language (EN/AR), normalizes Arabic drug names, extracts drugs, doses and patient
  ids, applies guardrails, and trims chat history to the token budget.
* **intent_router** picks a route with an LLM structured output, or rules when no LLM is set.
* **mcp_tool_agent** calls the 12 MCP tools through `MultiServerMCPClient` (LLM tool calling when a key is set,
  plus a deterministic clinical planner that guarantees the safety-critical checks always run).
* **clinical_safety_evaluator** scores evidence (0–100) and sends the graph back for missing evidence.
* **final_synthesizer** answers with the selected prompt technique (Zero/One/Few-shot or Chain-of-Thought),
  a Pydantic-parsed assessment, alerts, sources and the disclaimer.
* Multi-turn memory: `AsyncSqliteSaver` checkpointer (`data/checkpoints.db`), one thread id per conversation.

### MCP servers and tools

| Server | Tools |
|--------|-------|
| `openfda_rxnorm` | `get_fda_drug_label`, `get_fda_adverse_events`, `get_fda_drug_recalls`, `normalize_drug_rxnorm` |
| `clinical_calculators` | `calculate_creatinine_clearance`, `calculate_pediatric_dose`, `calculate_bmi_and_bsa`, `check_drug_interactions` |
| `clinic_ehr_pharmacy` | `get_patient_profile`, `check_pharmacy_inventory`, `audit_prescription_safety`, `log_clinical_intervention` |

Each server runs on its own: `python -m mcp_servers.clinical_calculators_server` (stdio).
Live OpenFDA/RxNorm responses are cached in `data/api_cache.db`, so the agent keeps working offline after a
first successful call.

### API

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/chat/stream` | SSE stream of node, tool, source, safety, usage and final events |
| POST | `/api/chat` | Same agent, single JSON response |
| POST | `/api/prompt-lab/compare` | Runs the 4 prompt techniques side by side (needs an LLM key) |
| POST | `/api/prompt-lab/preview` | Rendered prompts + token estimates (no key needed) |
| GET | `/api/mcp/tools` | Live `tools/list` from all 3 servers |
| GET | `/api/patients`, `/api/patients/{id}` | Clinic EHR |
| GET | `/api/inventory`, `/api/interventions` | Pharmacy formulary and logged interventions |
| GET / POST | `/api/kb/stats`, `/api/kb/search` | ChromaDB stats and semantic search with threshold/filters |
| GET | `/api/health` | LLM, MCP, KB and checkpointer status |

## LLM providers

Switch provider with one variable in `.env`:

| `LLM_PROVIDER` | Key variable | Default model | USD per 1M tokens (in / out) |
|----------------|--------------|---------------|------------------------------|
| `openai` | `OPENAI_API_KEY` | `gpt-4.1-mini` | 0.40 / 1.60 |
| `gemini` | `GOOGLE_API_KEY` | `gemini-2.5-flash-lite` | 0.10 / 0.40 |
| `groq` | `GROQ_API_KEY` | `openai/gpt-oss-120b` | 0.33 / 0.71 |
| `openrouter` | `OPENROUTER_API_KEY` | `openai/gpt-4.1-mini` | 0.40 / 1.60 |

Prices were taken from the providers' pricing pages in December 2026. Set `LLM_MODEL` to use another model,
and `LLM_PRICE_INPUT_PER_1M` / `LLM_PRICE_OUTPUT_PER_1M` if it is not in the price table. Token counts come
from the provider's `usage_metadata`, so cost is exact for the counted tokens. LangSmith tracing turns on with
`LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY`.

## Tests

```bash
pytest -q -rs
```

Tests that need the internet (`live_network`: OpenFDA, RxNorm) or an LLM key (`live_llm`) skip with a clear
reason when those are unavailable; nothing is mocked. Run only offline tests with `pytest -m "not live_network
and not live_llm"`.

## Troubleshooting

* **FDA labels: 0 fetched** — `api.fda.gov` was unreachable at seed time. Re-run
  `python scripts/seed_real_medical_data.py` on a connected machine; the guideline index works without them.
* **Embedding model download blocked** — `EMBEDDING_BACKEND=auto` falls back to Chroma's bundled ONNX build of
  the same all-MiniLM-L6-v2 model, so vectors are compatible either way.
* **Port 8000 busy** — run `uvicorn backend.main:app --port 8010` and open that port.
