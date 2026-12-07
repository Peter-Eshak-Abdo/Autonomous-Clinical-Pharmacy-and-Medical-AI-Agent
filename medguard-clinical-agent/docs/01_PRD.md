# 01 — Product Requirements Document (PRD)

**Product:** MedGuard — Autonomous Clinical Pharmacy & Medication-Safety Copilot
**Repository:** `medguard-clinical-agent/`
**Status:** v1.0 specification (implementation-ready)
**Audience:** clinical pharmacists, prescribers, pharmacy students, and the academic evaluator of the AI-Agents course.

> **Safety notice.** MedGuard is a *decision-support* tool for qualified healthcare professionals and for education. It never replaces clinical judgment, never issues a final diagnosis, and every answer carries a disclaimer and source attribution.

---

## 1. Problem statement

Medication errors are among the most common preventable causes of patient harm. A pharmacist verifying a prescription must, within minutes, cross-check:

1. the patient's **allergies**, **renal function** (serum creatinine → creatinine clearance), weight/age, and **active medication list**;
2. **drug–drug interactions** (DDIs) between the proposed drug and current therapy;
3. the official **FDA label** (indications, dosing, contraindications, boxed warnings);
4. **post-marketing safety signals** (FDA FAERS adverse events) and **recalls**;
5. **clinical guidelines** (renal dose adjustment, anticoagulation monitoring, Beers Criteria, antibiotic stewardship, diabetes/hypertension management).

This information lives in disconnected systems. MedGuard unifies them behind one agent that plans, gathers evidence from real systems, scores its own evidence quality, loops back when evidence is insufficient, and only then answers — with citations.

## 2. Goals and non-goals

### Goals
| ID | Goal |
|----|------|
| G1 | Verify a proposed prescription against a real patient record (allergies, labs, current meds, renal function) and produce flagged alerts. |
| G2 | Detect clinically significant DDIs from a curated SQLite knowledge base (80+ real pairs incl. class-level rules) with mechanism + management. |
| G3 | Retrieve live **OpenFDA** label, FAERS adverse-event counts and enforcement (recall) data; normalize names with **NIH RxNorm**. |
| G4 | Run evidence-based calculators: Cockcroft-Gault CrCl, pediatric mg/kg dosing with max-dose cap, BMI + Mosteller BSA. |
| G5 | Semantic search over a local ChromaDB knowledge base of real FDA label text and clinical guideline documents with similarity scores and source attribution. |
| G6 | Demonstrate every course concept (tokens/cost, context window, prompt engineering, embeddings, RAG, LangChain, LangGraph, MCP, LangSmith) in a way that can be shown live. |
| G7 | Bilingual: accept questions in **English or Arabic**; answer in the language of the question. |
| G8 | Persist pharmacist interventions (audit trail) to SQLite. |

### Non-goals
- No real patient-identifiable data (all patients are synthetic, anonymized, clinically coherent).
- No e-prescribing / dispensing integration; no autonomous orders.
- No diagnosis or treatment decision without a clinician.

## 3. Personas

| Persona | Need | Example query |
|---------|------|---------------|
| Clinical pharmacist | Fast prescription verification | "Patient P003 is prescribed ibuprofen 400 mg TID. Is it safe?" |
| Prescriber (resident) | Renal dosing | "Calculate CrCl for P007 and tell me if metformin needs adjustment." |
| Pharmacy student | Learn & compare prompting | Prompt Lab: compare Zero-shot vs CoT on a DDI question. |
| Pharmacovigilance officer | Safety signals | "Top reported adverse reactions and recalls for atorvastatin." |
| Arabic-speaking clinician | Native-language support | "هل يوجد تداخل دوائي بين الوارفارين والأميودارون؟" |

## 4. Functional requirements

### FR-1 Prescription safety verification
- Input: patient id or name, proposed drug, proposed dose.
- The `audit_prescription_safety` MCP tool must check: (a) allergy match incl. **cross-sensitivity classes** (e.g., penicillin allergy → amoxicillin, cephalosporin caution); (b) DDIs between proposed drug and every active medication (drug- and class-level); (c) **renal rules**: compute CrCl (Cockcroft-Gault) from the record and apply drug-specific thresholds (e.g., metformin contraindicated eGFR < 30; nitrofurantoin avoid CrCl < 30; NSAIDs avoid in CKD stage 4–5); (d) duplicate therapy (same class already active); (e) formulary availability.
- Output: `verdict` ∈ {`SAFE`, `CAUTION`, `UNSAFE`}, list of alerts with severity ∈ {`contraindicated`, `major`, `moderate`, `minor`}, evidence and recommended action.

### FR-2 Drug–drug interaction analysis
- `check_drug_interactions(drug_list)` returns every pair that matches, at drug level or class level, with `severity`, `mechanism`, `clinical_effect`, `management`, and the matched rule (e.g., `warfarin × NSAID`).
- Minimum 80 interaction rules; minimum coverage: Warfarin+NSAIDs, Warfarin+Amiodarone, Metformin+IV iodinated contrast, ACEi/ARB+potassium-sparing diuretics, SSRIs+MAOIs, Clopidogrel+Omeprazole, Simvastatin+Clarithromycin, Ciprofloxacin+antacids, Digoxin+Amiodarone, Lithium+NSAIDs.

### FR-3 FDA label, adverse events, recalls, RxNorm
- Live calls to `api.fda.gov` (label, event, enforcement) and `rxnav.nlm.nih.gov` (RxCUI) with timeouts (15 s), retries (2), and a SQLite **response cache** (`data/api_cache.db`, TTL 7 days). On network failure the cache is used and the response says `"source": "cache"`; if neither is available a structured error is returned (never invented data).

### FR-4 Clinical calculators
- CrCl (Cockcroft-Gault): `CrCl = ((140 − age) × weight) / (72 × SCr)` × 0.85 if female. Category: ≥ 90 Normal; 60–89 Mild; 30–59 Moderate; 15–29 Severe; < 15 ESRD/Kidney failure.
- Pediatric dose: `daily = weight × mg/kg/day`, `per_dose = daily / frequency`; if `daily > max_daily_dose_mg` cap to max and raise alert.
- BMI = kg / m²; WHO classes (<18.5 underweight, 18.5–24.9 normal, 25–29.9 overweight, 30–34.9 obesity I, 35–39.9 obesity II, ≥ 40 obesity III). BSA Mosteller = √(height_cm × weight_kg / 3600).

### FR-5 Clinical guideline semantic search (RAG)
- ChromaDB persistent store, `all-MiniLM-L6-v2` embeddings (384-dim), cosine similarity, configurable threshold (default 0.30), metadata filters (`drug_name`, `drug_class`, `category`), top-k (default 5).
- Every retrieved chunk returns a **SourceAttribution**: `source`, `title`, `drug_name`, `category`, `section`, `chunk_id`, `similarity`, `snippet`.

### FR-6 Agentic workflow
- LangGraph state machine (see doc 02) with intent routing, tool/RAG/hybrid branches, a **safety evaluator** producing a 0–100 score and a list of evidence gaps, a **conditional loop** (score < 75 and loop_count < 2 → gather more evidence), and a final synthesizer.
- Multi-turn memory per `thread_id` with a SQLite checkpointer.

### FR-7 Prompt Engineering Lab
- Four reusable `ChatPromptTemplate`s: Zero-shot, One-shot, Few-shot (3 examples), Chain-of-Thought. All produce the same Pydantic schema `ClinicalAssessment` via `PydanticOutputParser` in an LCEL chain `prompt | llm | parser`.
- `/api/prompt-lab/compare` runs all four on the same question concurrently and returns answer, tokens, cost and latency per technique. `/api/prompt-lab/preview` renders the prompts and counts their tokens without calling an LLM.

### FR-8 Token, cost and context-window engineering
- Every LLM call records `prompt_tokens`, `completion_tokens`, `total_tokens` (from `usage_metadata`) and **USD cost** from a pricing table (overridable via env).
- Context Window Guard: budget (default 6 000 tokens for history); when exceeded, older turns are summarized (LLM) or, without an LLM, pruned with an extractive summary; metrics (`tokens_before`, `tokens_after`, `compression_ratio`, `strategy`) are logged and streamed to the UI.

### FR-9 Bilingual support (English/Arabic)
- Language detection by Unicode script ratio (Arabic block U+0600–U+06FF). Arabic drug names are mapped to English INN (e.g., `وارفارين → warfarin`, `ميتفورمين → metformin`) before tool calls; final answer is generated in Arabic when the question was Arabic. The UI renders RTL for Arabic messages.

### FR-10 Intervention logging
- `log_clinical_intervention` persists timestamped (UTC ISO-8601) records with patient id, note, severity and recommendation.

### FR-11 Web UI
- Tab 1 Copilot (chat, patient selector, prompt mode selector, live LangGraph node stepper, MCP tool cards, source badges, token/cost/context meter); Tab 2 MCP Explorer; Tab 3 Semantic Search + Prompt Lab.

## 5. Clinical safety guardrails (mandatory)

| ID | Guardrail | Implementation |
|----|-----------|----------------|
| SG-1 | Never fabricate clinical data | Tools return real data or structured errors; synthesizer is instructed to use only provided evidence; without an LLM the system returns a deterministic evidence report rather than generated prose. |
| SG-2 | Mandatory source attribution | Final answer lists every RAG source and every MCP tool used. |
| SG-3 | Self-evaluation | Safety evaluator score < 75 triggers more evidence gathering (max 2 loops). If still < 75, the answer is labelled **LOW EVIDENCE — verify with a clinician**. |
| SG-4 | Disclaimer | Every answer ends with a decision-support disclaimer (EN/AR). |
| SG-5 | Self-harm / overdose intent | Queries indicating intent to self-harm short-circuit to a crisis-support message; no dosing information is given. |
| SG-6 | Out-of-scope | Non-medical requests receive a polite scope message. |
| SG-7 | High-severity escalation | Any `contraindicated`/`major` alert is shown first, in bold, with "contact prescriber" recommendation. |
| SG-8 | Pediatric caps | Pediatric dose calculator always enforces the provided max daily dose. |
| SG-9 | No PHI | Only synthetic patients; no external transmission of patient records (only drug names go to public APIs). |

## 6. Non-functional requirements

| Area | Requirement |
|------|-------------|
| Reliability | No unhandled exceptions: every tool returns `{"ok": false, "error": ...}` on failure; API returns JSON errors. |
| Performance | MCP servers run as persistent stdio sessions (no per-call process spawn). P95 tool call < 2 s (cached), RAG search < 300 ms. |
| Portability | Windows, macOS, Linux; Python 3.11–3.13; Node 20+. |
| Observability | Optional LangSmith tracing via `LANGCHAIN_TRACING_V2=true`; structured logging. |
| Testability | `pytest` suite; live-network tests auto-skip with a reason when the API host is unreachable; live-LLM tests skip when no key is configured. |
| Configurability | One env var `LLM_PROVIDER` switches openai / gemini / groq / openrouter. |

## 7. Acceptance criteria (summary)
1. `python scripts/seed_real_medical_data.py` builds `data/clinic.db` (20 patients, ≥ 60 formulary items, ≥ 80 interaction rules) and `data/chroma_db/`.
2. `pytest` passes; skipped tests are only those requiring an unreachable network host or a missing LLM key, each with an explicit reason.
3. Query "high blood sugar pill kidney risk" retrieves metformin renal / lactic-acidosis content above threshold.
4. `npm run build` in `frontend/` succeeds with zero TypeScript errors.
5. `GET /api/mcp/tools` lists 12 tools from 3 servers.
