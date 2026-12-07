"""Seed MedGuard's real data stores.

Stage 1  data/clinic.db           <- data/seed/*.json (patients, formulary, classes, interactions, rules)
Stage 2  data/clinical_docs/fda_labels/*.md  <- live OpenFDA drug labels (data/seed/fda_label_drugs.json)
Stage 3  data/clinical_docs/guidelines/*.md  (committed, verified present)
Stage 4  data/chroma_db/          <- ChromaDB index of stages 2 + 3

Usage:
  python scripts/seed_real_medical_data.py [--skip-fda] [--skip-index] [--reset] [--max-labels N]
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp_servers.common import CLINIC_DB, DATA_DIR, CachedHttpClient, UpstreamUnavailable  # noqa: E402
from mcp_servers.openfda_rxnorm_server import LABEL_SECTIONS, choose_label  # noqa: E402

SEED = ROOT / "data" / "seed"
DOCS = ROOT / "data" / "clinical_docs"
SCHEMA = """
DROP TABLE IF EXISTS patient_allergies; DROP TABLE IF EXISTS patient_medications; DROP TABLE IF EXISTS patient_diagnoses;
DROP TABLE IF EXISTS patients; DROP TABLE IF EXISTS formulary; DROP TABLE IF EXISTS drug_class_members;
DROP TABLE IF EXISTS drug_interactions; DROP TABLE IF EXISTS renal_rules; DROP TABLE IF EXISTS allergy_cross_reactivity;
DROP TABLE IF EXISTS pregnancy_rules; DROP TABLE IF EXISTS pediatric_rules; DROP TABLE IF EXISTS geriatric_rules;
CREATE TABLE patients (
  patient_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, age_years INTEGER NOT NULL,
  sex TEXT NOT NULL CHECK (sex IN ('male','female')), weight_kg REAL NOT NULL, height_cm REAL NOT NULL,
  serum_creatinine_mg_dl REAL, egfr_ml_min_1_73m2 REAL, egfr_equation TEXT, hba1c_percent REAL,
  potassium_mmol_l REAL, inr REAL, alt_u_l REAL, pregnancy_status TEXT DEFAULT 'not_applicable', notes TEXT);
CREATE TABLE patient_allergies (id INTEGER PRIMARY KEY, patient_id TEXT REFERENCES patients(patient_id), allergen TEXT, reaction TEXT, severity TEXT);
CREATE TABLE patient_medications (id INTEGER PRIMARY KEY, patient_id TEXT REFERENCES patients(patient_id), drug_name TEXT, dose TEXT, frequency TEXT, indication TEXT, start_date TEXT);
CREATE TABLE patient_diagnoses (id INTEGER PRIMARY KEY, patient_id TEXT REFERENCES patients(patient_id), diagnosis TEXT, icd10 TEXT);
CREATE TABLE formulary (drug_name TEXT PRIMARY KEY, brand_names TEXT, therapeutic_class TEXT, dosage_forms TEXT, strengths TEXT,
  stock_quantity INTEGER, reorder_level INTEGER, rx_status TEXT, unit_price_usd REAL);
CREATE TABLE drug_class_members (drug_name TEXT, class_name TEXT, PRIMARY KEY (drug_name, class_name));
CREATE TABLE drug_interactions (id INTEGER PRIMARY KEY, agent_a TEXT, agent_b TEXT,
  severity TEXT CHECK (severity IN ('contraindicated','major','moderate','minor')),
  mechanism TEXT, clinical_effect TEXT, management TEXT, evidence TEXT, UNIQUE(agent_a, agent_b));
CREATE TABLE renal_rules (id INTEGER PRIMARY KEY, agent TEXT, metric TEXT CHECK (metric IN ('crcl','egfr')), threshold REAL,
  severity TEXT, recommendation TEXT, evidence TEXT);
CREATE TABLE allergy_cross_reactivity (allergen_class TEXT, agent TEXT, severity TEXT, note TEXT);
CREATE TABLE pregnancy_rules (agent TEXT, severity TEXT, note TEXT);
CREATE TABLE pediatric_rules (agent TEXT, max_age_years REAL, severity TEXT, note TEXT);
CREATE TABLE geriatric_rules (agent TEXT, severity TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS prescription_audits (id INTEGER PRIMARY KEY, patient_id TEXT, proposed_drug TEXT, proposed_dose TEXT,
  verdict TEXT, findings_json TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS clinical_interventions (intervention_id INTEGER PRIMARY KEY, patient_id TEXT, pharmacist_note TEXT,
  severity TEXT, recommendation TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS idx_meds_patient ON patient_medications(patient_id);
CREATE INDEX IF NOT EXISTS idx_classes_class ON drug_class_members(class_name);
"""


def load(name: str) -> dict:
    return json.loads((SEED / name).read_text(encoding="utf-8"))


def seed_sqlite(db_path: Path = CLINIC_DB) -> dict[str, int]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    patients = load("patients.json")["patients"]
    formulary = load("formulary.json")["formulary"]
    classes = load("drug_classes.json")["classes"]
    rules = load("interactions.json")
    with sqlite3.connect(str(db_path)) as c:
        c.executescript(SCHEMA)
        for p in patients:
            c.execute(
                "INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (p["patient_id"], p["display_name"], p["age_years"], p["sex"], p["weight_kg"], p["height_cm"],
                 p["serum_creatinine_mg_dl"], p["egfr_ml_min_1_73m2"], p["egfr_equation"], p["hba1c_percent"],
                 p["potassium_mmol_l"], p["inr"], p["alt_u_l"], p["pregnancy_status"], p["notes"]),
            )
            c.executemany("INSERT INTO patient_allergies (patient_id, allergen, reaction, severity) VALUES (?,?,?,?)",
                          [(p["patient_id"], a["allergen"], a["reaction"], a["severity"]) for a in p["allergies"]])
            c.executemany("INSERT INTO patient_medications (patient_id, drug_name, dose, frequency, indication, start_date) VALUES (?,?,?,?,?,?)",
                          [(p["patient_id"], m["drug_name"], m["dose"], m["frequency"], m["indication"], m["start_date"]) for m in p["medications"]])
            c.executemany("INSERT INTO patient_diagnoses (patient_id, diagnosis, icd10) VALUES (?,?,?)",
                          [(p["patient_id"], d["diagnosis"], d["icd10"]) for d in p["diagnoses"]])
        c.executemany("INSERT INTO formulary VALUES (?,?,?,?,?,?,?,?,?)",
                      [(f["drug_name"], f["brand_names"], f["therapeutic_class"], f["dosage_forms"], f["strengths"],
                        f["stock_quantity"], f["reorder_level"], f["rx_status"], f["unit_price_usd"]) for f in formulary])
        c.executemany("INSERT OR IGNORE INTO drug_class_members VALUES (?,?)",
                      [(d, cls) for cls, members in classes.items() for d in members])
        c.executemany(
            "INSERT INTO drug_interactions (agent_a, agent_b, severity, mechanism, clinical_effect, management, evidence) VALUES (?,?,?,?,?,?,?)",
            [(i["agent_a"], i["agent_b"], i["severity"], i["mechanism"], i["clinical_effect"], i["management"], i["evidence"]) for i in rules["interactions"]])
        c.executemany("INSERT INTO renal_rules (agent, metric, threshold, severity, recommendation, evidence) VALUES (?,?,?,?,?,?)",
                      [(r["agent"], r["metric"], r["threshold"], r["severity"], r["recommendation"], r["evidence"]) for r in rules["renal_rules"]])
        c.executemany("INSERT INTO allergy_cross_reactivity VALUES (?,?,?,?)",
                      [(r["allergen_class"], r["agent"], r["severity"], r["note"]) for r in rules["allergy_cross_reactivity"]])
        c.executemany("INSERT INTO pregnancy_rules VALUES (?,?,?)", [(r["agent"], r["severity"], r["note"]) for r in rules["pregnancy_rules"]])
        c.executemany("INSERT INTO pediatric_rules VALUES (?,?,?,?)", [(r["agent"], r["max_age_years"], r["severity"], r["note"]) for r in rules["pediatric_rules"]])
        c.executemany("INSERT INTO geriatric_rules VALUES (?,?,?)", [(r["agent"], r["severity"], r["note"]) for r in rules["geriatric_rules"]])
        counts = {t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in (
            "patients", "patient_medications", "patient_allergies", "formulary", "drug_class_members",
            "drug_interactions", "renal_rules", "allergy_cross_reactivity", "pregnancy_rules")}
    return counts


SECTION_TITLES = {
    "boxed_warning": "Boxed Warning", "indications_and_usage": "Indications and Usage",
    "dosage_and_administration": "Dosage and Administration", "contraindications": "Contraindications",
    "warnings_and_cautions": "Warnings and Precautions", "warnings": "Warnings", "drug_interactions": "Drug Interactions",
    "adverse_reactions": "Adverse Reactions", "use_in_specific_populations": "Use in Specific Populations",
    "overdosage": "Overdosage",
}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _para(text: str, limit: int = 6000) -> str:
    t = re.sub(r"[ \t]+", " ", text).strip()
    # Re-introduce paragraph breaks at numbered sub-section markers (e.g. "5.1 Bleeding") for better chunking.
    t = re.sub(r"\s(?=\d{1,2}\.\d{1,2}\s+[A-Z])", "\n\n", t)
    return t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0] + " …"


def fetch_fda_labels(drugs: list[str], out_dir: Path, client: CachedHttpClient) -> dict[str, list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched, failed, missing = [], [], []
    for drug in drugs:
        q = '"' + drug + '"'
        try:
            data, source = client.get_json("https://api.fda.gov/drug/label.json",
                                           {"search": f"openfda.generic_name:{q} OR openfda.brand_name:{q}", "limit": 5})
        except UpstreamUnavailable as exc:
            failed.append(f"{drug}: {exc}")
            if len(failed) >= 3 and not fetched:
                failed.append("…aborting: api.fda.gov appears unreachable from this network")
                break
            continue
        results = data.get("results", [])
        if not results:
            missing.append(drug)
            continue
        r = choose_label(results, drug)
        of = r.get("openfda", {}) or {}
        generic = (of.get("generic_name") or [drug])[0]
        brand = ", ".join((of.get("brand_name") or [])[:2])
        classes = "; ".join(of.get("pharm_class_epc", [])[:3])
        lines = [
            f"Title: FDA Drug Label — {generic.title()}" + (f" ({brand})" if brand else ""),
            "Category: fda_label",
            f"Drug name: {drug.lower().replace(' and ', '-')}",
            f"Drug class: {classes}",
            f"Source: https://api.fda.gov/drug/label.json?search=set_id:{r.get('set_id', '')}",
            f"Effective time: {r.get('effective_time', '')}",
            f"Retrieved: {datetime.now(timezone.utc).date().isoformat()} ({source})",
            "",
        ]
        n_sections = 0
        for sec in LABEL_SECTIONS:
            val = r.get(sec)
            if val:
                text = val[0] if isinstance(val, list) else str(val)
                lines += [f"## {SECTION_TITLES[sec]}", _para(text), ""]
                n_sections += 1
        if n_sections == 0:
            missing.append(drug)
            continue
        (out_dir / f"{_slug(drug)}.md").write_text("\n".join(lines), encoding="utf-8")
        fetched.append(drug)
        time.sleep(0.25)  # stay well below the OpenFDA rate limit (240 requests/min without key)
    return {"fetched": fetched, "failed": failed, "no_label": missing}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-fda", action="store_true", help="do not call OpenFDA (use labels already on disk)")
    ap.add_argument("--skip-index", action="store_true", help="do not (re)build the ChromaDB index")
    ap.add_argument("--reset", action="store_true", help="drop and rebuild the ChromaDB collection")
    ap.add_argument("--max-labels", type=int, default=0, help="limit the number of FDA labels fetched (0 = all)")
    args = ap.parse_args()
    manifest: dict = {"started_at": datetime.now(timezone.utc).isoformat()}

    print("[1/4] Seeding SQLite clinic database …")
    counts = seed_sqlite()
    manifest["sqlite"] = counts
    for k, v in counts.items():
        print(f"      {k:<28} {v}")

    print("[2/4] Fetching live OpenFDA drug labels …")
    drugs = load("fda_label_drugs.json")["drugs"]
    if args.max_labels:
        drugs = drugs[: args.max_labels]
    if args.skip_fda:
        res = {"fetched": [], "failed": ["skipped by --skip-fda"], "no_label": []}
    else:
        res = fetch_fda_labels(drugs, DOCS / "fda_labels", CachedHttpClient())
    on_disk = sorted(p.stem for p in (DOCS / "fda_labels").glob("*.md"))
    manifest["fda_labels"] = {**res, "on_disk": len(on_disk)}
    print(f"      fetched now: {len(res['fetched'])}/{len(drugs)}   on disk: {len(on_disk)}")
    for f in res["failed"][:5]:
        print(f"      ! {f}")
    if res["no_label"]:
        print(f"      no label found: {', '.join(res['no_label'])}")

    print("[3/4] Checking clinical guideline corpus …")
    guidelines = sorted((DOCS / "guidelines").glob("*.md"))
    manifest["guidelines"] = [g.name for g in guidelines]
    print(f"      {len(guidelines)} guideline documents")

    if args.skip_index:
        print("[4/4] Skipping ChromaDB index (--skip-index)")
    else:
        print("[4/4] Building ChromaDB index (all-MiniLM-L6-v2, chunk 600 / overlap 120) …")
        from backend.rag_store import ClinicalKnowledgeBase

        kb = ClinicalKnowledgeBase()
        stats = kb.build_index(DOCS, reset=args.reset or True)
        manifest["chroma"] = {**stats, "collection_count": kb.count()}
        print(f"      documents: {stats['documents']}  chunks: {stats['chunks']}  backend: {stats['embedding_backend']}")

    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    (DATA_DIR / "seed_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Done. Manifest written to data/seed_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
