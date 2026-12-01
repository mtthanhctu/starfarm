"""PRAI extraction (Problem · Practice · Actor · Impact), shared by Spaces and the pipeline.

* ``prai_gliner`` — GLiNER2 with PRAI labels (blocking; needs the ``ner`` extra).
* ``prai_llm``    — DSPy chain-of-thought against the configured LLM (needs ``llm``).
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger("starfarm.prai")

PRAI_SCHEMA = {
    "Problem": "Agricultural problems, crop diseases, pest infestations, physiological disorders, climate stresses, or weeds",
    "Practice": "Agricultural practices, farming techniques, treatments, application of pesticides/fertilizers, irrigation, or management actions",
    "Actor": "Farmers, agricultural experts, traders, scientists, or human actors",
    "Impact": "Impacts, outcomes, yield losses, environmental consequences, or growth benefits",
}
CATEGORIES = ("Problem", "Practice", "Actor", "Impact")


def _format_entities(items) -> list[dict]:
    out = []
    for item in items or []:
        if isinstance(item, dict):
            text_val = item.get("text", "")
            conf = item.get("confidence")
            if text_val:
                out.append({"text": text_val, "confidence": round(conf, 2) if conf is not None else None})
        elif isinstance(item, str) and item.strip():
            out.append({"text": item.strip(), "confidence": None})
    return out


def prai_gliner(text: str, model_id: str = "gliner2-multi-v1") -> dict:
    """Blocking GLiNER2 PRAI extraction. Raises NERUnavailable without the ner extra."""
    from src.services.ner import extract_entities
    entities_map = extract_entities(text, PRAI_SCHEMA, model_id).get("entities", {})
    return {c: _format_entities(entities_map.get(c, [])) for c in CATEGORIES}


def _parse_items(raw) -> list[str]:
    from src.services.llm import clean_dspy_output
    if not raw:
        return []
    cleaned_raw = clean_dspy_output(str(raw))
    if "|" in cleaned_raw:
        parts = re.split(r"[\|\n]", cleaned_raw)
    elif ";" in cleaned_raw:
        parts = re.split(r"[;\n]", cleaned_raw)
    else:
        parts = re.split(r"\n|(?<!\d),(?!\d)", cleaned_raw)
    items: list[str] = []
    for p in parts:
        cleaned = clean_dspy_output(re.sub(r"^\d+[\.\)\-\s]+", "", p).strip())
        if cleaned and cleaned.lower() not in ("empty", "none", "n/a", "k/a", "implicit", "completed", "none."):
            if cleaned not in items:
                items.append(cleaned)
    return items


async def prai_llm(text: str) -> dict:
    """LLM PRAI extraction. Raises LLMConnectionError when the LLM is unreachable."""
    import dspy
    from src.services.llm import get_dspy_lm, log_dspy_prompt, run_predictor

    class ExtractPRAIFramework(dspy.Signature):
        """
        Extract structured agricultural knowledge units according to the {P, R, A, I} framework based ONLY on facts in the document text:
        - P (Problem): Root cause crop diseases, pests, weeds, climate stresses, physiological disorders (e.g. rice blast disease, leaf yellowing, pest infestation).
        - R (Practice): Actionable agricultural practices, treatments, pesticide/fertilizer applications, techniques (e.g. pesticide spraying, pruning, using resistant varieties).
        - A (Actor): Explicit or implicit human actors, farmers, experts, institutions, government departments (e.g. farmers, agricultural scientist, Department of Agriculture).
        - I (Impact): Outcomes, yield loss, crop damage, economic/environmental impacts, scale/affected land area (e.g. 15,000 hectares affected, 30% yield loss, severe crop damage).

        IMPORTANT CLASSIFICATION RULE:
        - Put land area, affected scale, or damage stats (e.g. "15,000 hectares affected", "10 ha damaged", "crop yield loss") strictly under Impact (I), NOT under Problem (P). Problem is strictly the biological/environmental cause or disease itself.

        STRICT ANTI-HALLUCINATION RULE: Rely ONLY on the document text. Never invent or hallucinate outside province names, locations, or actors not present in the text!
        Format output items separated by pipes (|). Do NOT use commas as item separators because commas appear in names, numbers (e.g. 15,000), or list descriptions.
        """
        text = dspy.InputField(desc="The document text to analyze")
        problems = dspy.OutputField(desc="List of extracted Problems (P): specific crop diseases, pests, weeds, climate stresses. Separated ONLY by pipes (|)")
        practices = dspy.OutputField(desc="List of extracted Practices (R): actionable practices, treatments, chemicals, techniques. Separated ONLY by pipes (|)")
        actors = dspy.OutputField(desc="List of extracted Actors (A): explicit or implicit human actors, experts, institutions. Separated ONLY by pipes (|)")
        impacts = dspy.OutputField(desc="List of extracted Impacts (I): outcomes, yield loss, crop damage, affected areas/hectares, economic impacts. Separated ONLY by pipes (|)")

    lm = await get_dspy_lm()
    predictor = dspy.ChainOfThought(ExtractPRAIFramework)
    log_dspy_prompt(ExtractPRAIFramework, {"text": text}, "Extract PRAI Framework")
    res = await run_predictor(lm, predictor, text=text)
    logger.info("LLM PRAI extraction done with model %s", getattr(lm, "model", "?"))
    return {"Problem": _parse_items(res.problems), "Practice": _parse_items(res.practices),
            "Actor": _parse_items(res.actors), "Impact": _parse_items(res.impacts)}
