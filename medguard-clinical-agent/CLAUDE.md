# MedGuard Clinical Agent — Execution Guardrails (CLAUDE.md / .antigravityrules)

These rules are binding for any AI coding agent (Claude Code CLI, Google Antigravity) working in this repository.

## 0. Source of truth
- `docs/01_PRD.md` … `docs/06_IMPLEMENTATION_PLAN.md` define behaviour, names, schemas and acceptance tests. Read the relevant doc before changing a module. If code and docs disagree, fix the code or update the doc in the same change — never leave them inconsistent.

## 1. Zero mock data
- Never add fake, stubbed, hard-coded or "example" answers to application code paths. Clinical facts come only from: live OpenFDA / RxNorm APIs (with the SQLite response cache), the curated seed files in `data/seed/` and `data/clinical_docs/guidelines/` (each fact referenced), or deterministic formulas.
- Never write placeholder FDA labels. If an upstream API is unreachable, return a structured error (`{"ok": false, "error": ...}`) or serve the cache and say so (`"source": "cache"`).
- Tests must exercise the real code paths (real SQLite, real MCP stdio servers, real ChromaDB). Do not mock MCP servers, the database, or the vector store. Live-network tests must `pytest.skip` with an explicit reason when the host is unreachable; live-LLM tests must skip when no API key is configured. Never fake LLM outputs.

## 2. Zero unhandled exceptions
- Every MCP tool catches exceptions and returns `{"ok": false, "error": "..."}`.
- Every FastAPI endpoint returns JSON; errors use `HTTPException` with a clear `detail`. SSE streams emit an `error` event instead of dying silently.
- Graph nodes never raise for tool failures; failures are recorded in `tool_results` with `ok: false` and lower the safety score.

## 3. Dependencies
- Use only the pinned versions in `requirements.txt` (`pip check` must be clean). Known constraint: `langchain-mcp-adapters 0.3.x` needs `mcp<2`, so `fastmcp` stays on `3.4.x`. Do not upgrade one of these without the others.
- Frontend: versions pinned in `frontend/package.json`; `npm run build` must stay at zero TypeScript errors.

## 4. Architecture invariants
- One env var `LLM_PROVIDER` selects the model provider; no provider-specific code outside `backend/llm_factory.py`.
- MCP servers are independent processes using `@mcp.tool()` with full type hints and routing docstrings; the backend talks to them only through `backend/mcp_client.py::MCPHub`.
- The safety loop threshold is 75 and the max extra loops is 2 (`backend/config.py`); never remove the cap.
- Every final answer includes sources (RAG + tools) and the decision-support disclaimer.

## 5. Clinical safety
- Never present output as a diagnosis or a final prescribing decision.
- Self-harm / overdose-intent queries must short-circuit to the crisis message.
- Contraindicated/major alerts are always surfaced first.

## 6. Mandatory verification before finishing any task
```bash
pip check
python scripts/seed_real_medical_data.py          # if data/ or seed files changed
pytest -q -rs                                      # 0 failures; read every skip reason
cd frontend && npm run build                       # if frontend changed
```
Report skipped tests and their reasons honestly. Do not declare completion with failing tests.

## 7. Style
- Python 3.11+, type hints everywhere, `from __future__ import annotations`, small pure functions, docstrings on public functions.
- No secrets in code or commits; configuration through `.env` (see `.env.example`).
