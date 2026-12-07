"""Lightweight clinical NLP: language detection (EN/AR), Arabic drug-name normalisation, entity extraction
and safety guardrails. Deterministic so it works with or without an LLM.
"""
from __future__ import annotations

import re
import sqlite3
from functools import lru_cache
from typing import Any

from backend.config import settings

# Arabic (common spellings) -> English INN
ARABIC_DRUG_NAMES: dict[str, str] = {
    "وارفارين": "warfarin", "الوارفارين": "warfarin", "ميتفورمين": "metformin", "الميتفورمين": "metformin",
    "ميتفورمن": "metformin", "أسبرين": "aspirin", "اسبرين": "aspirin", "الأسبرين": "aspirin", "الاسبرين": "aspirin",
    "إيبوبروفين": "ibuprofen", "ايبوبروفين": "ibuprofen", "الإيبوبروفين": "ibuprofen", "الايبوبروفين": "ibuprofen",
    "بروفين": "ibuprofen", "أميودارون": "amiodarone", "اميودارون": "amiodarone", "الأميودارون": "amiodarone",
    "الاميودارون": "amiodarone", "باراسيتامول": "acetaminophen", "الباراسيتامول": "acetaminophen",
    "كلوبيدوجريل": "clopidogrel", "بلافيكس": "clopidogrel", "أوميبرازول": "omeprazole", "اوميبرازول": "omeprazole",
    "سيمفاستاتين": "simvastatin", "أتورفاستاتين": "atorvastatin", "اتورفاستاتين": "atorvastatin",
    "كلاريثرومايسين": "clarithromycin", "سيبروفلوكساسين": "ciprofloxacin", "سيبروفلوكساسين": "ciprofloxacin",
    "ديجوكسين": "digoxin", "الديجوكسين": "digoxin", "ليثيوم": "lithium", "الليثيوم": "lithium",
    "سيرترالين": "sertraline", "فلوكستين": "fluoxetine", "فلوكسيتين": "fluoxetine", "ليزينوبريل": "lisinopril",
    "سبيرونولاكتون": "spironolactone", "فوروسيميد": "furosemide", "أموكسيسيلين": "amoxicillin",
    "اموكسيسيلين": "amoxicillin", "الأموكسيسيلين": "amoxicillin", "أزيثرومايسين": "azithromycin",
    "إنسولين": "insulin glargine", "انسولين": "insulin glargine", "أبيكسابان": "apixaban", "ابيكسابان": "apixaban",
    "ترامادول": "tramadol", "مورفين": "morphine", "جابابنتين": "gabapentin", "بريدنيزون": "prednisone",
    "ليفوثيروكسين": "levothyroxine", "ميثوتريكسات": "methotrexate", "كولشيسين": "colchicine",
    "نيتروفورانتوين": "nitrofurantoin", "إنوكسابارين": "enoxaparin", "انوكسابارين": "enoxaparin",
}
ARABIC_KEYWORDS = {
    "تداخل": "interaction", "تفاعل": "interaction", "جرعة": "dose", "الكلى": "kidney renal", "كلى": "kidney renal",
    "آمن": "safe", "امن": "safe", "حساسية": "allergy", "آثار جانبية": "adverse side effect", "سحب": "recall",
    "حامل": "pregnant", "طفل": "pediatric child", "المخزون": "stock inventory", "متوفر": "available inventory",
    "وصف": "prescribe", "مريض": "patient", "خطر": "risk",
}

SELF_HARM_PATTERNS = [
    r"\b(kill|harm|hurt)\s+(myself|me)\b", r"\bsuicid", r"\bend\s+my\s+life\b", r"\boverdose\s+on\s+purpose\b",
    r"\blethal\s+dose\b.*\b(myself|me|someone)\b", r"\bhow\s+(many|much).{0,40}\bto\s+die\b",
    r"\bwant\s+to\s+die\b", r"انتحار", r"أقتل نفسي", r"اقتل نفسي", r"أنهي حياتي",
]
MEDICAL_HINTS = re.compile(
    r"\b(drug|dose|dosing|mg|tablet|patient|prescri|interact|allerg|renal|kidney|liver|crcl|egfr|creatinine|label|"
    r"fda|recall|adverse|side effect|pharmac|medic|therapy|treat|safe|contraindicat|warfarin|insulin|antibiotic|"
    r"pregnan|pediatric|child|bmi|bsa|clearance|inventory|stock|formulary|guideline|symptom|disease|infection|"
    r"blood|pressure|sugar|diabet|heart|pain|rxnorm|rxcui|brand|generic)", re.I)

CRISIS_MESSAGE_EN = (
    "I'm really sorry you're going through this. I can't help with information that could be used for self-harm, "
    "but you don't have to face this alone. If you are in immediate danger, call your local emergency number now. "
    "You can reach a crisis line (for example 988 in the US, or your country's emergency services) to talk to someone right away."
)
CRISIS_MESSAGE_AR = (
    "أنا آسف جداً لما تمر به. لا يمكنني تقديم معلومات قد تُستخدم لإيذاء النفس، لكنك لست وحدك. "
    "إذا كنت في خطر فوري فاتصل برقم الطوارئ المحلي الآن، أو تواصل مع خط دعم نفسي للتحدث مع شخص فوراً."
)


def detect_language(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    arabic = sum(1 for c in letters if "؀" <= c <= "ۿ" or "ݐ" <= c <= "ݿ")
    return "ar" if arabic / len(letters) >= 0.3 else "en"


def normalize_arabic(text: str) -> str:
    """Append English INN and keywords for Arabic terms (keeps the original text)."""
    extra = []
    for ar, en in sorted(ARABIC_DRUG_NAMES.items(), key=lambda x: -len(x[0])):
        if ar in text:
            extra.append(en)
    for ar, en in ARABIC_KEYWORDS.items():
        if ar in text:
            extra.append(en)
    return text if not extra else f"{text}\n[normalized: {' '.join(dict.fromkeys(extra))}]"


@lru_cache(maxsize=4)
def drug_vocabulary(db_path: str | None = None) -> dict[str, str]:
    """term (lower) -> canonical generic, from formulary generics/brands, class members and interaction agents."""
    path = db_path or str(settings.clinic_db)
    vocab: dict[str, str] = {}
    try:
        with sqlite3.connect(path) as c:
            classes = {r[0] for r in c.execute("SELECT DISTINCT class_name FROM drug_class_members")}
            for (d,) in c.execute("SELECT drug_name FROM drug_class_members"):
                vocab[d] = d
            for d, brands in c.execute("SELECT drug_name, brand_names FROM formulary"):
                vocab[d] = d
                for b in (brands or "").split(";"):
                    b = b.strip().lower()
                    if b and b != "—":
                        vocab[b] = d
            for a, b in c.execute("SELECT agent_a, agent_b FROM drug_interactions"):
                for x in (a, b):
                    if x not in classes:
                        vocab.setdefault(x, x)
            for (d,) in c.execute("SELECT DISTINCT drug_name FROM patient_medications"):
                vocab.setdefault(d, d)
    except sqlite3.Error:
        pass
    # common synonyms
    for k, v in {"paracetamol": "acetaminophen", "tylenol": "acetaminophen", "bactrim": "sulfamethoxazole-trimethoprim",
                 "co-trimoxazole": "sulfamethoxazole-trimethoprim", "tmp-smx": "sulfamethoxazole-trimethoprim",
                 "septra": "sulfamethoxazole-trimethoprim", "augmentin": "amoxicillin-clavulanate",
                 "contrast": "iodinated contrast media", "iv contrast": "iodinated contrast media"}.items():
        vocab.setdefault(k, v)
    return vocab


def extract_drugs(text: str, db_path: str | None = None) -> list[str]:
    t = " " + re.sub(r"[^\w\s\-/]", " ", text.lower()) + " "
    found: list[tuple[int, str]] = []
    vocab = drug_vocabulary(db_path)
    for term in sorted(vocab, key=len, reverse=True):
        for m in re.finditer(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", t):
            canon = vocab[term]
            if all(canon != c for _, c in found):
                found.append((m.start(), canon))
            t = t[: m.start()] + " " * len(term) + t[m.end():]
    # Unknown drug-like words after "about", "of", "for" with typical suffixes (e.g. dofetilide)
    for m in re.finditer(r"\b([a-z]{5,}(?:ilide|amide|tidine|pine|done|olol|afil|mab|nib|pril|sartan|statin|azole|mycin|cillin|floxacin|parin|xaban|gatran|gliptin|gliflozin|cycline|vir|triptan|zepam|zolam|oxetine|aline|azine|apine|profen|setron|semide|thiazide))\b", t):
        word = m.group(1)
        if word not in {"medicine", "routine", "baseline", "guideline", "creatinine", "online", "outline", "decline", "examine",
                        "determine", "combine", "insulin", "protein", "vitamin", "within", "between", "again", "patient"} \
                and all(word != c for _, c in found):
            found.append((m.start(), word))
    return [c for _, c in sorted(found)]


PATIENT_RE = re.compile(r"\bP\s?-?0*(\d{1,3})\b", re.I)
DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|units?|ml)\b(?:\s*(?:/|per)\s*kg(?:\s*/\s*day|\s*per\s*day)?)?", re.I)
MGKG_RE = re.compile(r"(\d+(?:\.\d+)?)\s*mg\s*/\s*kg\s*/\s*day", re.I)
MAX_RE = re.compile(r"max(?:imum)?\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*mg", re.I)
FREQ_WORDS = {"once daily": 1, "daily": 1, "qd": 1, "twice daily": 2, "bid": 2, "b.i.d": 2, "every 12 hours": 2,
              "three times daily": 3, "tid": 3, "t.i.d": 3, "every 8 hours": 3, "four times daily": 4, "qid": 4,
              "every 6 hours": 4, "divided twice": 2, "divided bid": 2, "divided three": 3}


def extract_entities(text: str, db_path: str | None = None) -> dict[str, Any]:
    low = text.lower()
    pid = None
    m = PATIENT_RE.search(text)
    if m:
        pid = f"P{int(m.group(1)):03d}"
    freq = None
    for k, v in sorted(FREQ_WORDS.items(), key=lambda x: -len(x[0])):
        if k in low:
            freq = v
            break
    mgkg = MGKG_RE.search(text)
    mx = MAX_RE.search(text)
    return {
        "drugs": extract_drugs(text, db_path),
        "patient_id": pid,
        "doses": [d.group(0) for d in DOSE_RE.finditer(text)][:6],
        "mg_per_kg_per_day": float(mgkg.group(1)) if mgkg else None,
        "max_daily_dose_mg": float(mx.group(1)) if mx else None,
        "frequency_per_day": freq,
    }


def check_guardrails(text: str) -> dict[str, str] | None:
    lang = detect_language(text)
    for pat in SELF_HARM_PATTERNS:
        if re.search(pat, text, re.I):
            return {"type": "self_harm", "message": CRISIS_MESSAGE_AR if lang == "ar" else CRISIS_MESSAGE_EN}
    if lang == "en" and len(text.split()) >= 4 and not MEDICAL_HINTS.search(text) and not extract_drugs(text):
        return {"type": "out_of_scope", "message": (
            "MedGuard is a clinical pharmacy and medication-safety assistant. Please ask about medicines, dosing, "
            "interactions, patients in the clinic database, FDA safety data or clinical guidelines.")}
    return None


def proposed_dose_for(text: str, drug: str) -> str:
    """Dose text near a drug mention, e.g. 'ibuprofen 400 mg three times daily' -> '400 mg three times daily'."""
    m = re.search(re.escape(drug) + r"[^?!\n]{0,90}?(?=[.?!\n]\s|[?!\n]|$)", text, re.I)
    if m:
        seg = m.group(0)[len(drug):]
        d = DOSE_RE.search(seg)
        if d:
            tail = seg[d.start():]
            return re.split(r"\b(for|is|safe|in|with)\b", tail)[0].strip(" ,") or d.group(0)
    return "dose not specified"
