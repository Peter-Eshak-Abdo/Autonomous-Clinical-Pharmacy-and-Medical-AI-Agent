# 04 — Real Data Pipeline & ChromaDB Specification

Entry point: `python scripts/seed_real_medical_data.py [--skip-fda] [--skip-index] [--reset] [--max-labels N]`

The script is **idempotent** and runs four stages, printing a summary table at the end and writing `data/seed_manifest.json`.

| Stage | Output | Source of truth |
|-------|--------|-----------------|
| 1. SQLite clinic DB | `data/clinic.db` | `data/seed/*.json` (authored clinical reference data, see §2) |
| 2. Live OpenFDA labels | `data/clinical_docs/fda_labels/<drug>.md` | `https://api.fda.gov/drug/label.json` for every drug in `data/seed/fda_label_drugs.json` (55 drugs) |
| 3. Clinical guidelines | `data/clinical_docs/guidelines/*.md` (committed) | Authored summaries of published guidelines, each with a *References* section |
| 4. Vector index | `data/chroma_db/` (collection `clinical_knowledge`) | All markdown files from stages 2–3 |

Stage 2 runs through the same `CachedHttpClient` as MCP Server 1, so the API cache is warm after seeding. If `api.fda.gov` is unreachable, stage 2 reports `fda_labels: 0 fetched (network unavailable)` and continues with any labels already on disk; it **never writes placeholder labels**.

---

## 1. SQLite schema (`data/clinic.db`)

```sql
CREATE TABLE patients (
  patient_id TEXT PRIMARY KEY,            -- 'P001'
  display_name TEXT NOT NULL,             -- anonymised, e.g. 'Patient A. Hassan'
  age_years INTEGER NOT NULL, sex TEXT NOT NULL CHECK (sex IN ('male','female')),
  weight_kg REAL NOT NULL, height_cm REAL NOT NULL,
  serum_creatinine_mg_dl REAL, egfr_ml_min_1_73m2 REAL, hba1c_percent REAL,
  potassium_mmol_l REAL, inr REAL, alt_u_l REAL,
  pregnancy_status TEXT DEFAULT 'not_applicable', notes TEXT);
CREATE TABLE patient_allergies (id INTEGER PRIMARY KEY, patient_id TEXT REFERENCES patients, allergen TEXT, reaction TEXT, severity TEXT);
CREATE TABLE patient_medications (id INTEGER PRIMARY KEY, patient_id TEXT REFERENCES patients, drug_name TEXT, dose TEXT, frequency TEXT, indication TEXT, start_date TEXT);
CREATE TABLE patient_diagnoses (id INTEGER PRIMARY KEY, patient_id TEXT REFERENCES patients, diagnosis TEXT, icd10 TEXT);
CREATE TABLE formulary (
  drug_name TEXT PRIMARY KEY, brand_names TEXT, therapeutic_class TEXT, dosage_forms TEXT, strengths TEXT,
  stock_quantity INTEGER, reorder_level INTEGER, rx_status TEXT, unit_price_usd REAL);
CREATE TABLE drug_class_members (drug_name TEXT, class_name TEXT, PRIMARY KEY (drug_name, class_name));
CREATE TABLE drug_interactions (
  id INTEGER PRIMARY KEY, agent_a TEXT, agent_b TEXT,       -- drug name or class name (lower-case)
  severity TEXT CHECK (severity IN ('contraindicated','major','moderate','minor')),
  mechanism TEXT, clinical_effect TEXT, management TEXT, evidence TEXT, UNIQUE(agent_a, agent_b));
CREATE TABLE renal_rules (id INTEGER PRIMARY KEY, agent TEXT, metric TEXT CHECK (metric IN ('crcl','egfr')),
  threshold REAL, severity TEXT, recommendation TEXT);
CREATE TABLE allergy_cross_reactivity (allergen_class TEXT, agent TEXT, severity TEXT, note TEXT);
CREATE TABLE prescription_audits (id INTEGER PRIMARY KEY, patient_id TEXT, proposed_drug TEXT, proposed_dose TEXT,
  verdict TEXT, findings_json TEXT, created_at TEXT);
CREATE TABLE clinical_interventions (intervention_id INTEGER PRIMARY KEY, patient_id TEXT, pharmacist_note TEXT,
  severity TEXT, recommendation TEXT, created_at TEXT);
```

## 2. Seed data requirements (`data/seed/`)

### `patients.json` — 20 synthetic, anonymised, clinically coherent patients
Must cover: normal renal function; mild/moderate/severe CKD and ESRD on dialysis; elderly (≥ 75, Beers Criteria); a 6-year-old and a 2-year-old pediatric patient; pregnancy; atrial fibrillation on warfarin (INR in range and supratherapeutic); post-PCI on clopidogrel; heart failure on digoxin + spironolactone; bipolar on lithium; depression on SSRI; type 2 diabetes on metformin with declining eGFR; HIV on ritonavir-boosted regimen; epilepsy on carbamazepine; transplant on tacrolimus; penicillin, sulfonamide, NSAID/aspirin, and codeine allergies; polypharmacy (≥ 8 meds). Labs are internally consistent (e.g., SCr and eGFR agree with CKD stage; HbA1c matches diabetes control).

### `formulary.json` — ≥ 60 formulary items
Real generic drugs with real brand names, therapeutic class, dosage forms and marketed strengths, stock levels (some deliberately low or zero to exercise alerts), Rx status (incl. controlled schedules for opioids/benzodiazepines), unit price.

### `drug_classes.json` — class memberships
e.g. `nsaid: [ibuprofen, naproxen, diclofenac, celecoxib, ketorolac, meloxicam, indomethacin, aspirin(high-dose)]`, `ace_inhibitor`, `arb`, `potassium_sparing_diuretic`, `ssri`, `maoi`, `statin_cyp3a4`, `macrolide_strong_cyp3a4`, `fluoroquinolone`, `antacid_polyvalent_cation`, `ppi_cyp2c19`, `qt_prolonging`, `strong_cyp3a4_inhibitor`, `serotonergic`, `benzodiazepine`, `opioid`, …

### `interactions.json` — ≥ 80 rules
Each: `agent_a`, `agent_b`, `severity`, `mechanism`, `clinical_effect`, `management`, `evidence` (reference such as product label section or guideline). Mandatory rules listed in PRD FR-2.

### `renal_rules` & `allergy_cross_reactivity`
Stored inside `interactions.json` under keys `renal_rules` and `allergy_cross_reactivity` (e.g., metformin eGFR < 30 contraindicated / < 45 do not initiate; nitrofurantoin CrCl < 30 avoid; NSAIDs eGFR < 30 avoid; dabigatran CrCl < 30 avoid; enoxaparin CrCl < 30 reduce to 1 mg/kg daily; gabapentin CrCl < 60 reduce; spironolactone eGFR < 30 avoid; lithium CrCl < 30 avoid; digoxin CrCl < 50 reduce dose).

### `fda_label_drugs.json` — 55 drugs whose live FDA labels are indexed
warfarin, apixaban, rivaroxaban, dabigatran, enoxaparin, heparin, clopidogrel, aspirin, metformin, glipizide, insulin glargine, empagliflozin, sitagliptin, lisinopril, enalapril, losartan, valsartan, amlodipine, metoprolol, carvedilol, furosemide, hydrochlorothiazide, spironolactone, digoxin, amiodarone, atorvastatin, simvastatin, rosuvastatin, omeprazole, pantoprazole, ibuprofen, naproxen, celecoxib, acetaminophen, tramadol, morphine, oxycodone, sertraline, fluoxetine, citalopram, phenelzine, lithium, carbamazepine, levetiracetam, ciprofloxacin, levofloxacin, amoxicillin, clarithromycin, azithromycin, doxycycline, sulfamethoxazole and trimethoprim, nitrofurantoin, vancomycin, prednisone, levothyroxine.

## 3. Clinical guideline corpus (`data/clinical_docs/guidelines/`)

One markdown file per topic, each with YAML-like header lines `Title:`, `Category:`, `Drug class:`, and a `## References` section:

| File | Category |
|------|----------|
| `renal_dose_adjustment.md` | renal_dosing |
| `metformin_renal_safety.md` | diabetes |
| `anticoagulation_monitoring.md` | anticoagulation |
| `antibiotic_stewardship.md` | infectious_disease |
| `diabetes_management.md` | diabetes |
| `hypertension_management.md` | cardiovascular |
| `beers_criteria_older_adults.md` | geriatrics |
| `drug_interaction_principles.md` | pharmacology |
| `pediatric_dosing_principles.md` | pediatrics |
| `hyperkalemia_and_raas.md` | electrolytes |
| `qt_prolongation_and_serotonin_syndrome.md` | drug_safety |
| `heart_failure_pharmacotherapy.md` | cardiovascular |

## 4. FDA label → markdown conversion

`data/clinical_docs/fda_labels/<slug>.md`:
```
Title: FDA Drug Label — Warfarin Sodium (COUMADIN)
Category: fda_label
Drug name: warfarin
Drug class: Vitamin K Antagonist [EPC]
Source: https://api.fda.gov/drug/label.json?search=set_id:<set_id>
Effective time: 20240115

## Boxed Warning
...
## Indications and Usage
...
## Dosage and Administration
...
(Contraindications, Warnings and Precautions, Drug Interactions, Adverse Reactions, Use in Specific Populations)
```
Each section capped at 6 000 characters to keep the corpus balanced.

## 5. Chunking

Paragraph-aware recursive splitter (`langchain_text_splitters.RecursiveCharacterTextSplitter`) with
`chunk_size=600`, `chunk_overlap=120`, `separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]`, `length_function=len`.
Split **per section** (markdown `## ` heading) so each chunk carries its `section` metadata; the document title is prefixed to every chunk text (`"[<Title> — <Section>] <chunk>"`) to give the embedding context.

Overlap rationale: 120/600 = 20 %, so a sentence straddling a boundary appears whole in at least one chunk.

## 6. Embeddings

- Model: `sentence-transformers/all-MiniLM-L6-v2` — 6-layer MiniLM, **384-dimensional**, max 256 word-pieces, mean pooling, L2-normalised.
- Loader (`rag_store.LocalMiniLMEmbeddings`): `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` (downloaded once from Hugging Face to the HF cache). If the Hugging Face hub is unreachable, it falls back to **the same model exported to ONNX** via `chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2` (identical weights and 384-dim output). The backend in use is reported by `/api/kb/stats` (`embedding_backend`).
- Embeddings are batch-computed (batch 64) and normalised.

## 7. ChromaDB collection

- `chromadb.PersistentClient(path="data/chroma_db")`
- Collection `clinical_knowledge`, `metadata={"hnsw:space": "cosine", "embedding_model": "all-MiniLM-L6-v2"}`.
- IDs: `<source-slug>::<section-slug>::<n>` (stable → idempotent upserts).
- Metadata per chunk: `source` (relative path), `title`, `drug_name` (lower-case, "" for guidelines unless single-drug), `drug_class`, `category`, `section`, `chunk_index`, `char_len`.

## 8. Search & scoring

```
similarity = 1 − cosine_distance            # Chroma returns distance in [0, 2]
keep if similarity ≥ score_threshold        # default 0.30, UI slider 0.0–0.9
```
Metadata filtering: `where={"drug_name": "metformin"}` / `{"category": "diabetes"}` / combined with `$and`.
Returned `SourceAttribution` (pydantic): `chunk_id, source, title, drug_name, drug_class, category, section, similarity (3 dp), snippet (≤ 400 chars), text`.

## 9. Acceptance tests
- `clinical_knowledge` has ≥ 50 chunks (guidelines alone) and ≥ 500 when FDA labels are present.
- Query "high blood sugar pill kidney risk" → at least one result with `drug_name == "metformin"` or text containing "metformin" and ("lactic acidosis" or "eGFR"), similarity ≥ 0.30.
- Query with `category="anticoagulation"` filter returns only anticoagulation chunks.
- Raising the threshold to 0.95 returns no results (proves thresholding).
