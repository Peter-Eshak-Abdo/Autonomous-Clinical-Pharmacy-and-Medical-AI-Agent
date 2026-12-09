"""Prompt Engineering Lab — Zero-shot, One-shot, Few-shot and Chain-of-Thought clinical prompts.

All four techniques share one Pydantic output schema (ClinicalAssessment) parsed with a
PydanticOutputParser inside an LCEL pipeline:  prompt | llm | parser
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from backend.context_manager import count_message_tokens
from backend.llm_factory import TokenCostTracker, get_llm, model_name

Technique = Literal["zero_shot", "one_shot", "few_shot", "cot"]
TECHNIQUES: list[Technique] = ["zero_shot", "one_shot", "few_shot", "cot"]
TECHNIQUE_LABELS = {"zero_shot": "Zero-Shot", "one_shot": "One-Shot", "few_shot": "Few-Shot", "cot": "Chain-of-Thought"}


class ClinicalAssessment(BaseModel):
    """Structured answer produced by every Prompt-Lab technique."""

    answer: str = Field(description="Direct, concise answer to the clinical question (2-6 sentences).")
    risk_level: Literal["low", "moderate", "high", "critical"] = Field(description="Overall patient-safety risk.")
    key_findings: list[str] = Field(description="Specific clinical findings (interactions, renal issues, allergies...).")
    recommendations: list[str] = Field(description="Actionable recommendations for the prescriber/pharmacist.")
    reasoning_steps: list[str] = Field(default_factory=list,
                                       description="Numbered reasoning steps (required for Chain-of-Thought; may be empty otherwise).")
    confidence: float = Field(ge=0, le=1, description="Confidence 0-1 given the available evidence.")


SYSTEM_BASE = (
    "You are MedGuard, a clinical pharmacist decision-support assistant for licensed healthcare professionals. "
    "Use ONLY the evidence and patient context provided plus well-established pharmacology. If evidence is "
    "insufficient, say so and lower your confidence. Never invent lab values, doses or references. "
    "Answer in the same language as the question (English or Arabic).\n\n{format_instructions}"
)
COT_SUFFIX = (
    "\n\nThink step by step before concluding. In `reasoning_steps` write numbered steps: (1) identify the drugs and "
    "patient factors, (2) check interactions and mechanisms, (3) check renal/hepatic/age/pregnancy factors, "
    "(4) weigh severity, (5) decide and recommend. Then give the final answer."
)
HUMAN = "Patient context:\n{context}\n\nQuestion: {question}"

_EX = [
    {
        "question": "Patient on warfarin (INR 2.5) is prescribed ibuprofen 400 mg TID for knee pain. Safe?",
        "context": "72-year-old male, AF on warfarin 5 mg daily, CKD stage 4 (eGFR 22).",
        "output": ClinicalAssessment(
            answer="Not safe. Ibuprofen with warfarin markedly increases bleeding risk, and NSAIDs should be avoided at eGFR <30.",
            risk_level="high",
            key_findings=["Warfarin × NSAID: major interaction (platelet inhibition, GI mucosal injury)",
                          "eGFR 22: NSAIDs can precipitate AKI and hyperkalaemia"],
            recommendations=["Use acetaminophen ≤2 g/day with INR monitoring", "Consider topical therapy or intra-articular options"],
            reasoning_steps=[], confidence=0.9),
    },
    {
        "question": "Calculate the amoxicillin dose for a 21 kg child with otitis media (90 mg/kg/day divided BID, max 4000 mg/day).",
        "context": "6-year-old male, 21 kg, no allergies.",
        "output": ClinicalAssessment(
            answer="21 kg × 90 mg/kg/day = 1890 mg/day, below the 4000 mg cap: give 945 mg every 12 hours.",
            risk_level="low",
            key_findings=["Weight-based daily dose 1890 mg", "Below maximum daily dose"],
            recommendations=["Use 400 mg/5 mL suspension: 11.8 mL twice daily", "Treat for 5–7 days at age ≥6"],
            reasoning_steps=[], confidence=0.95),
    },
    {
        "question": "Can metformin be continued at 1000 mg BID with eGFR 43?",
        "context": "67-year-old female, T2DM, SCr 1.35 mg/dL, eGFR 43 mL/min/1.73m².",
        "output": ClinicalAssessment(
            answer="Continue with caution but reduce: at eGFR 30–45 the label advises assessing benefit–risk and most guidance limits the dose to 1000 mg/day.",
            risk_level="moderate",
            key_findings=["eGFR 43 is between 30 and 45", "Lactic acidosis risk rises as renal clearance falls"],
            recommendations=["Reduce to 500 mg BID (1000 mg/day)", "Recheck eGFR every 3–6 months; stop if eGFR <30"],
            reasoning_steps=[], confidence=0.85),
    },
]


def _example_messages(n: int) -> list[dict[str, str]]:
    return [{"question": e["question"], "context": e["context"], "output": e["output"].model_dump_json()} for e in _EX[:n]]


def build_prompt(technique: Technique) -> ChatPromptTemplate:
    """Return the reusable ChatPromptTemplate for a technique (variables: question, context, format_instructions)."""
    if technique not in TECHNIQUES:
        raise ValueError(f"unknown technique {technique}")
    system = SYSTEM_BASE + (COT_SUFFIX if technique == "cot" else "")
    messages: list[Any] = [("system", system)]
    if technique in ("one_shot", "few_shot"):
        example_prompt = ChatPromptTemplate.from_messages([("human", HUMAN), ("ai", "{output}")])
        few = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt, examples=_example_messages(1 if technique == "one_shot" else 3)
        )
        messages.append(few)
    messages.append(("human", HUMAN))
    return ChatPromptTemplate.from_messages(messages)


def get_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=ClinicalAssessment)


def build_chain(technique: Technique, llm: BaseChatModel) -> Runnable:
    """LCEL pipeline: prompt | llm | parser (format instructions bound via .partial)."""
    parser = get_parser()
    prompt = build_prompt(technique).partial(format_instructions=parser.get_format_instructions())
    return prompt | llm | parser


def render_prompt_preview(question: str, context: str = "No specific patient selected.") -> list[dict[str, Any]]:
    """Render each technique's messages and count their tokens — no LLM call required."""
    parser = get_parser()
    out = []
    for t in TECHNIQUES:
        msgs = build_prompt(t).format_messages(question=question, context=context,
                                               format_instructions=parser.get_format_instructions())
        out.append({
            "technique": t, "label": TECHNIQUE_LABELS[t], "message_count": len(msgs),
            "prompt_tokens_estimate": count_message_tokens(msgs),
            "messages": [{"role": m.type, "content": m.content} for m in msgs],
        })
    return out


async def run_technique(technique: Technique, question: str, context: str, llm: BaseChatModel | None = None) -> dict[str, Any]:
    llm = llm or get_llm(with_fallbacks=True)
    tracker = TokenCostTracker(model=model_name())
    start = time.perf_counter()
    try:
        result: ClinicalAssessment = await build_chain(technique, llm).ainvoke(
            {"question": question, "context": context}, config={"callbacks": [tracker], "tags": ["prompt-lab", technique]})
        output, error = result.model_dump(), None
    except Exception as exc:  # noqa: BLE001 — surface parse/LLM errors per technique
        output, error = None, f"{type(exc).__name__}: {exc}"
    return {"technique": technique, "label": TECHNIQUE_LABELS[technique], "output": output, "error": error,
            "latency_ms": round((time.perf_counter() - start) * 1000), **tracker.usage.as_dict()}


async def compare_techniques(question: str, context: str = "No specific patient selected.",
                             techniques: list[Technique] | None = None, llm: BaseChatModel | None = None) -> list[dict[str, Any]]:
    """Run the same question through each technique concurrently."""
    llm = llm or get_llm(with_fallbacks=True)
    return list(await asyncio.gather(*[run_technique(t, question, context, llm) for t in (techniques or TECHNIQUES)]))


def patient_context_text(profile: dict[str, Any] | None) -> str:
    if not profile:
        return "No specific patient selected."
    meds = "; ".join(f"{m['drug_name']} {m['dose']} {m['frequency']}" for m in profile.get("medications", []))
    alls = "; ".join(f"{a['allergen']} ({a['reaction']})" for a in profile.get("allergies", [])) or "NKDA"
    dx = "; ".join(d["diagnosis"] for d in profile.get("diagnoses", []))
    return json.dumps({
        "patient_id": profile.get("patient_id"), "age": profile.get("age_years"), "sex": profile.get("sex"),
        "weight_kg": profile.get("weight_kg"), "height_cm": profile.get("height_cm"),
        "serum_creatinine": profile.get("serum_creatinine_mg_dl"), "egfr": profile.get("egfr_ml_min_1_73m2"),
        "crcl_cockcroft_gault": profile.get("computed_crcl_ml_min"), "potassium": profile.get("potassium_mmol_l"),
        "inr": profile.get("inr"), "hba1c": profile.get("hba1c_percent"), "pregnancy": profile.get("pregnancy_status"),
        "allergies": alls, "active_medications": meds, "diagnoses": dx,
    }, ensure_ascii=False)
