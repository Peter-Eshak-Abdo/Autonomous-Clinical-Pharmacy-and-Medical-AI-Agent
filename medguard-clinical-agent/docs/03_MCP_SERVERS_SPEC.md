# 03 — MCP Servers Specification

All three servers are independent Python processes built with **FastMCP** (`fastmcp==3.4.13`, on top of the official `mcp==1.30.0` SDK), communicating over **stdio** JSON-RPC. They can be used by MedGuard, by Claude Desktop, or by any MCP client.

## Common rules (all tools)

1. Declared with `@mcp.tool()`; every parameter has a type annotation; the docstring's first sentence states *when* the LLM should call the tool (used for autonomous routing), followed by `Args:` documentation.
2. Every tool returns a JSON-serialisable `dict` with an `"ok": bool` key. On failure: `{"ok": false, "error": "<message>", ...context}`. Tools never raise to the client.
3. Inputs are validated (non-empty names, positive numbers, plausible physiological ranges); invalid input → `ok: false` with a clear message.
4. Drug names are normalised with `normalize_name()` (lower-case, trimmed, salts such as "hydrochloride", "sodium", "potassium" removed only for matching).
5. Servers are runnable both as modules (`python -m mcp_servers.<name>`) and directly (`python mcp_servers/<name>.py`).
6. Shared helpers live in `mcp_servers/common.py` (paths, SQLite connection factory with `row_factory=sqlite3.Row`, `CachedHttpClient`).

### `CachedHttpClient` (common.py)
- `httpx.Client(timeout=15, headers={"User-Agent": "MedGuard-Clinical-Agent/1.0"})`, `follow_redirects=True`.
- `get_json(url, params) -> (data: dict, source: "live"|"cache")`.
- Cache: table `http_cache(key TEXT PRIMARY KEY, url TEXT, params TEXT, status INTEGER, body TEXT, fetched_at REAL)` in `data/api_cache.db`. Key = SHA-256 of URL + sorted params. TTL = `API_CACHE_TTL_SECONDS` (default 604 800 = 7 days).
- Flow: fresh cache hit → return cache. Else live request (2 retries with 0.5 s/1 s back-off on network errors/5xx). On HTTP 404 from OpenFDA (meaning "no matches") → return `{"results": []}` and cache it. On network failure → stale cache if present (`source: "cache-stale"`), else raise `UpstreamUnavailable` which the tool converts to `ok: false`.
- Optional `OPENFDA_API_KEY` env var appended as `api_key` param (raises the rate limit from 1 000 to 120 000 requests/day).

---

## Server 1 — `mcp_servers/openfda_rxnorm_server.py`  (name: `openfda_rxnorm`)

| Tool | Signature | Upstream |
|------|-----------|----------|
| `get_fda_drug_label` | `(drug_name: str) -> dict` | `GET https://api.fda.gov/drug/label.json?search=openfda.generic_name:"<d>"+OR+openfda.brand_name:"<d>"&limit=3` |
| `get_fda_adverse_events` | `(drug_name: str, limit: int = 10) -> dict` | `GET https://api.fda.gov/drug/event.json?search=patient.drug.openfda.generic_name:"<d>"&count=patient.reaction.reactionmeddrapt.exact&limit=<limit>` plus total report count via `search=...&limit=1` (`meta.results.total`) |
| `get_fda_drug_recalls` | `(drug_name: str, limit: int = 10) -> dict` | `GET https://api.fda.gov/drug/enforcement.json?search=product_description:"<d>"+OR+openfda.generic_name:"<d>"&sort=report_date:desc&limit=<limit>` |
| `normalize_drug_rxnorm` | `(drug_name: str) -> dict` | `GET https://rxnav.nlm.nih.gov/REST/rxcui.json?name=<d>&search=2` (normalized/approximate) then `GET /REST/rxcui/<rxcui>/related.json?tty=IN+BN+SCD+SBD` and `GET /REST/rxcui/<rxcui>/properties.json` |

### Output shapes

`get_fda_drug_label`:
```json
{"ok": true, "source": "live|cache|cache-stale", "drug_name": "warfarin",
 "label": {"set_id": "...", "effective_time": "20240115", "brand_names": ["COUMADIN"], "generic_names": ["WARFARIN SODIUM"],
           "manufacturer": "...", "route": ["ORAL"], "rxcui": ["855332", "..."], "pharm_class_epc": ["Vitamin K Antagonist [EPC]"],
           "boxed_warning": "...", "indications_and_usage": "...", "dosage_and_administration": "...",
           "contraindications": "...", "warnings_and_cautions": "...", "drug_interactions": "...", "adverse_reactions": "...",
           "use_in_specific_populations": "...", "overdosage": "..."},
 "labels_found": 3}
```
Each section is the first element of the OpenFDA array field, whitespace-collapsed, truncated to `max_chars_per_section` (default 1 800) with `"…[truncated]"`. Label choice: first result whose `openfda.generic_name` contains the query (prefers single-ingredient products, i.e. fewest `generic_name` words), else first result.

`get_fda_adverse_events`:
```json
{"ok": true, "source": "live", "drug_name": "atorvastatin", "total_reports": 123456,
 "top_reactions": [{"reaction": "MYALGIA", "count": 12345}, ...],
 "disclaimer": "FAERS reports are spontaneous and do not establish causation."}
```

`get_fda_drug_recalls`:
```json
{"ok": true, "source": "live", "drug_name": "valsartan", "total_recalls": 42,
 "recalls": [{"recall_number": "D-1234-2019", "classification": "Class II", "status": "Terminated",
              "recall_initiation_date": "2019-01-02", "report_date": "...", "recalling_firm": "...",
              "reason_for_recall": "...", "product_description": "...", "distribution_pattern": "..."}]}
```

`normalize_drug_rxnorm`:
```json
{"ok": true, "source": "live", "query": "Lipitor", "rxcui": "153165", "name": "Lipitor", "tty": "BN",
 "ingredients": [{"rxcui": "83367", "name": "atorvastatin"}], "brand_names": [...],
 "clinical_drugs": [{"rxcui": "617312", "name": "atorvastatin 10 MG Oral Tablet"}, ...]}
```

---

## Server 2 — `mcp_servers/clinical_calculators_server.py`  (name: `clinical_calculators`)

Pure functions live in the module as plain Python functions (`cockcroft_gault()`, `pediatric_dose()`, `bmi_bsa()`, `find_interactions()`) so they are unit-testable without MCP, and are wrapped by `@mcp.tool()` functions.

### `calculate_creatinine_clearance(age_years: int, weight_kg: float, serum_creatinine_mg_dl: float, sex: str) -> dict`
- Validation: 18 ≤ age ≤ 120 (Cockcroft-Gault is validated in adults; for age < 18 return `ok:false` with advice to use the bedside Schwartz equation), 20 ≤ weight ≤ 350 kg, 0.1 ≤ SCr ≤ 20 mg/dL, sex ∈ {male, female, m, f}.
- Formula: `crcl = ((140 - age) * weight) / (72 * scr)`; `× 0.85` if female; rounded to 1 decimal.
- Category: ≥ 90 `Normal`; 60–89.9 `Mild impairment`; 30–59.9 `Moderate impairment`; 15–29.9 `Severe impairment`; < 15 `Kidney failure (ESRD)`.
- Returns `{"ok", "crcl_ml_min", "category", "formula", "inputs", "dosing_guidance": [..]}` where `dosing_guidance` lists renal rules from the interaction DB table `renal_rules` whose threshold is above the computed CrCl (e.g., "Metformin: contraindicated if eGFR < 30").

### `calculate_pediatric_dose(drug_name: str, weight_kg: float, dose_mg_per_kg_per_day: float, frequency_per_day: int, max_daily_dose_mg: float) -> dict`
- Validation: 0.5 ≤ weight ≤ 150, 0 < mg/kg/day ≤ 500, 1 ≤ frequency ≤ 12, max > 0.
- `calculated_daily = weight × mg/kg/day`; `capped = calculated_daily > max`; `daily = min(calculated_daily, max)`; `per_dose = daily / frequency` (rounded to 1 decimal).
- Returns `{"ok","drug_name","calculated_daily_dose_mg","final_daily_dose_mg","dose_per_administration_mg","frequency_per_day","max_daily_dose_mg","capped","alerts":[...]}`.

### `calculate_bmi_and_bsa(weight_kg: float, height_cm: float) -> dict`
- BMI = kg / (cm/100)²; WHO category; BSA (Mosteller) = √(cm × kg / 3600), 2 decimals.

### `check_drug_interactions(drug_list: list[str]) -> dict`
- Requires ≥ 2 distinct drugs.
- Each drug is expanded to its **class memberships** using `drug_class_members` (e.g., ibuprofen → `nsaid`; lisinopril → `ace_inhibitor`, `raas_agent`).
- For every unordered pair (a, b), a rule matches if `{rule.agent_a, rule.agent_b}` ⊆ (terms(a) ∪ terms(b)) with one agent from each side.
- Returns `{"ok","drugs","interactions":[{"drug_a","drug_b","rule":"warfarin × nsaid","severity","mechanism","clinical_effect","management","evidence"}],"summary":{"contraindicated":n,"major":n,"moderate":n,"minor":n},"highest_severity"}` sorted by severity.

---

## Server 3 — `mcp_servers/clinic_ehr_pharmacy_server.py`  (name: `clinic_ehr_pharmacy`)

Database: `data/clinic.db` (schema in doc 04).

### `get_patient_profile(patient_id_or_name: str) -> dict`
- Matches `patient_id` exactly (case-insensitive, e.g. `P003`) or `display_name LIKE %q%`.
- Returns demographics (age, sex, weight, height), labs (serum creatinine, eGFR, HbA1c, potassium, INR, ALT), allergies (`allergen`, `reaction`, `severity`), active medications (`drug_name`, `dose`, `frequency`, `indication`, `start_date`), diagnoses, and a **computed CrCl** (Cockcroft-Gault) for adults.

### `check_pharmacy_inventory(drug_name: str) -> dict`
- Looks up `formulary` by generic or brand name; returns strengths/forms, stock quantity, `in_stock`, `reorder_level`, `low_stock`, `rx_status` (`Rx`, `OTC`, `Controlled C-II…C-V`), `generic_alternatives` (same `therapeutic_class`), `unit_price_usd`.

### `audit_prescription_safety(patient_id: str, proposed_drug: str, proposed_dose: str) -> dict`
Checks in order:
1. **Allergy** — direct match or class cross-reactivity via `allergy_cross_reactivity` (e.g., `penicillin` → amoxicillin/ampicillin/piperacillin = contraindicated; cephalosporins = moderate caution; `sulfonamide antibiotics` → sulfamethoxazole).
2. **Interactions** — `find_interactions([proposed] + active meds)` limited to pairs involving the proposed drug.
3. **Renal** — CrCl from profile; rules in `renal_rules(drug_or_class, threshold_ml_min, metric, severity, recommendation)`.
4. **Duplicate therapy** — proposed drug shares a `therapeutic_class` with an active med.
5. **Formulary** — availability.
6. **Special populations** — pregnancy rules (`pregnancy_rules`), paediatric age limits and geriatric (AGS Beers 2023) cautions.

Verdict: `UNSAFE` if any finding is `contraindicated` or there are two or more `major` findings; `CAUTION` if any `major`/`moderate` finding; else `SAFE`. Each audit is stored in table `prescription_audits`.

### `log_clinical_intervention(patient_id: str, pharmacist_note: str, severity: str, recommendation: str) -> dict`
- Severity ∈ {low, moderate, high, critical}; patient must exist; inserts into `clinical_interventions` with `created_at = datetime.now(timezone.utc).isoformat()`; returns the new `intervention_id`.

---

## Running a server standalone

```bash
python -m mcp_servers.clinical_calculators_server          # stdio (for MCP clients)
fastmcp dev mcp_servers/clinical_calculators_server.py      # MCP Inspector (optional)
```

Claude Desktop config example:
```json
{"mcpServers": {"medguard-calculators": {"command": "python", "args": ["-m", "mcp_servers.clinical_calculators_server"], "cwd": "/path/to/medguard-clinical-agent"}}}
```
