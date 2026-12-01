"""Bridge between Starfarm (STAR-FRAM) and the AgriSignal engine.

Three integration points, each a research claim that can be evaluated:

1. **NER → lexicon.** GLiNER2 entities saved with a Space document (variety,
   fertilizer, disease, organization, location, ...) extend AgriSignal's
   lexicon for that document, so the rule engine recognises the document's
   own names (``ST25``, ``Trichoderma``) instead of only its starter list.
2. **PRAI-A (PRAI + Adoption).** Every Practice extracted by GLiNER2 or the LLM
   is *grounded*: is it present verbatim in the text (hallucination check), and
   was it implemented, piloted, only planned/recommended, or negated? Plus the
   evidence tier of the outcome. PRAI alone cannot tell "farmers adopted X"
   from "experts recommend X"; this axis can.
3. **Corpus signals + Gold evaluation.** All Space documents form a corpus for
   VERIFY / DISCOVER / emergence, with a Gold template and strict
   document-level precision/recall/F1 (Wilson 95% CI) from ``agrisignal.evaluation``.

Everything here is synchronous and CPU-bound; routes call it via a threadpool.
"""
from __future__ import annotations

import html
import json
import os
import re
import unicodedata
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
from pathlib import Path

from agrisignal import LEXICON_DIR
from src.core.utils import detect_text_language
from agrisignal.agri_signal_engine import SIGNAL_LEVELS, Settings, mine, parse_dates
from agrisignal.evaluation import evaluate_document_gold, gold_template
from agrisignal.international_export import (CLASSES, MODALITY, SOURCES, STAGES, english_table,
                                             workbook)

ENGINE_VERSION = "agrisignal-3.5"

# STAR-FRAM NER label -> AgriSignal template slot. Crops are deliberately not
# mapped to "practice": growing rice is not an innovation, a new variety is.
DEFAULT_SLOT_MAP: dict[str, str] = {
    "variety": "practice",
    "fertilizer": "practice",
    "pesticide": "practice",
    "disease": "problem",
    "pest": "problem",
    "pathogen": "problem",
    "symptom": "problem",
    "person": "actor",
    "organization": "actor",
    "location": "place",
}
# PRAI category -> AgriSignal slot
PRAI_SLOT_MAP: dict[str, str] = {
    "Problem": "problem",
    "Practice": "practice",
    "Actor": "actor",
    "Impact": "result_word",
}
SLOTS = ("practice", "actor", "problem", "result_word", "place")

STAGE_STYLE = {   # adoption level -> UI badge colour family
    -1: "red", 0: "slate", 1: "amber", 2: "sky", 3: "emerald", 4: "teal",
}


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s or ""))).strip()


def _clean_term(t: str) -> str | None:
    t = _norm(t).strip(" ,.;:()[]\"'")
    if len(t) < 2 or len(t) > 80 or re.fullmatch(r"[\d\s.,%/-]+", t):
        return None
    return t


_custom_lexicons: dict[str, dict[str, list[str]]] = {}   # admin-uploaded (db.lexicons), refreshed per request


def available_lexicons() -> dict[str, str]:
    """Lexicon extensions: bundled JSON files plus admin-uploaded ones (name -> origin)."""
    out = {p.stem: str(p) for p in sorted(LEXICON_DIR.glob("*.json"))}
    for name in sorted(_custom_lexicons):
        out.setdefault(name, "uploaded")
    return out


def validate_lexicon(data) -> dict[str, list[str]]:
    """Same contract as the AgriSignal 3.5 dashboard's lexicon upload: known slots, lists of strings."""
    if not isinstance(data, dict) or not data:
        raise ValueError("The lexicon must be a JSON object such as {\"practice\": [\"...\"], \"problem\": [...]}.")
    out: dict[str, list[str]] = {}
    for k, v in data.items():
        if k not in SLOTS:
            raise ValueError(f"Unknown key {k!r}. Allowed: {', '.join(SLOTS)}.")
        if not isinstance(v, list) or not all(isinstance(t, str) for t in v):
            raise ValueError(f"{k!r} must be a list of strings.")
        terms = [c for c in (_clean_term(t) for t in v) if c]
        if len(terms) > 10_000:
            raise ValueError(f"{k!r} has more than 10,000 terms.")
        if terms:
            out[k] = list(dict.fromkeys(terms))
    if not out:
        raise ValueError("The lexicon contains no usable terms.")
    return out


async def refresh_custom_lexicons(db) -> None:
    try:
        docs = await db.lexicons.find({}).to_list(length=200)
    except Exception:
        return
    _custom_lexicons.clear()
    for d in docs:
        _custom_lexicons[d["name"]] = d.get("terms", {})


def load_named_lexicon(name: str | None) -> dict[str, list[str]]:
    if not name:
        return {}
    if name in _custom_lexicons and not (LEXICON_DIR / f"{name}.json").exists():
        return {k: list(v) for k, v in _custom_lexicons[name].items() if k in SLOTS}
    path = {p.stem: p for p in LEXICON_DIR.glob("*.json")}.get(name)
    if not path:
        raise ValueError(f"Unknown lexicon {name!r}.")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: [t for t in v if isinstance(t, str)] for k, v in data.items() if k in SLOTS}


def merge_lexicons(*parts: dict[str, list[str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for part in parts:
        for slot, terms in (part or {}).items():
            if slot not in SLOTS:
                continue
            bucket = out.setdefault(slot, [])
            seen = {t.lower() for t in bucket}
            for t in terms:
                c = _clean_term(t)
                if c and c.lower() not in seen:
                    bucket.append(c)
                    seen.add(c.lower())
    return {k: v for k, v in out.items() if v}


def lexicon_from_entities(entities: dict[str, Iterable[Any]] | None,
                          slot_map: dict[str, str] | None = None) -> dict[str, list[str]]:
    """Turn ``{label: [entity, ...]}`` (GLiNER2 output or saved Space entities) into lexicon terms."""
    slot_map = DEFAULT_SLOT_MAP if slot_map is None else slot_map
    lex: dict[str, list[str]] = {}
    for label, items in (entities or {}).items():
        slot = slot_map.get(str(label).lower()) or slot_map.get(str(label))
        if not slot:
            continue
        for it in items or []:
            text = it.get("text") if isinstance(it, dict) else it
            if text:
                lex.setdefault(slot, []).append(str(text))
    return merge_lexicons(lex)


def lexicon_from_prai(prai: dict | None) -> dict[str, list[str]]:
    """Use both GLiNER2 and LLM PRAI items stored on a Space document."""
    lex: dict[str, list[str]] = {}
    for source in ("gliner", "ai"):
        block = (prai or {}).get(source) or {}
        for cat, items in block.items():
            slot = PRAI_SLOT_MAP.get(cat)
            if not slot:
                continue
            for it in items or []:
                text = it.get("text") if isinstance(it, dict) else it
                if text:
                    lex.setdefault(slot, []).append(str(text))
    return merge_lexicons(lex)


# --------------------------------------------------------------------------- 3.5 dashboard options (1.9.2)
MODELS_DIR = Path(__file__).resolve().parents[2] / "research" / "models"
RECENT_MONTHS_CHOICES = (3, 4, 6, 9, 12)
BUDGET_CHOICES = (0.01, 0.02, 0.05)


def available_backends() -> list[dict]:
    """Text representations for candidate discovery, as in the 3.5 dashboard.

    TF-IDF always works. A downloaded local transformer (research/models/<name>, see
    research/download_models.py) runs torch-free. Rule-based VERIFY never depends on it.
    """
    out = [{"id": "tfidf", "label": "TF-IDF (fast, no download)"}]
    try:
        from agrisignal.transformer_backend import is_local_model
        for p in sorted(MODELS_DIR.glob("*")):
            if p.is_dir() and is_local_model(str(p)):
                out.append({"id": p.name, "label": f"Local transformer: {p.name} (downloaded, no PyTorch)"})
    except Exception:  # noqa: BLE001 - backend listing must never break the page
        pass
    return out


# Starfarm 1.9.3: English open-vocabulary practices (engine Settings.open_vocab). On by default in the
# app: on news it raised VERIFY F1 from 0.156 to 0.457 (VAAS held-out articles) at no measurable cost
# on Battambang (-0.010 [-0.034, +0.015]); see research/docs/CROSS_CORPUS_EVALUATION.md.
# STARFARM_OPEN_VOCAB=false restores the lexicon-only 3.5 behaviour.
OPEN_VOCAB_DEFAULT = os.getenv("STARFARM_OPEN_VOCAB", "true").strip().lower() not in ("0", "false", "no", "off")


def _settings(min_adoption: int = 2, semantic: bool = False, recent_months: int = 6,
              semantic_budget: float = 0.02, allow_next_sentence: bool = True,
              backend: str = "tfidf", open_vocab: Optional[bool] = None) -> Settings:
    """Engine settings. Defaults = the 3.5 recommended values (TF-IDF: deterministic, no download)."""
    if recent_months not in RECENT_MONTHS_CHOICES:
        raise ValueError(f"Recent window must be one of {RECENT_MONTHS_CHOICES} months.")
    if semantic and semantic_budget not in BUDGET_CHOICES:
        raise ValueError(f"Semantic candidate budget must be one of {BUDGET_CHOICES}.")
    st = Settings(min_adoption=min_adoption, use_st=False, semantic_budget=semantic_budget if semantic else 0.0,
                  recent_months=recent_months, allow_next_sentence=allow_next_sentence,
                  open_vocab=OPEN_VOCAB_DEFAULT if open_vocab is None else bool(open_vocab))
    if backend and backend != "tfidf":
        if backend not in {b["id"] for b in available_backends()}:
            raise ValueError(f"Unknown text representation {backend!r}: download it first "
                             "(uv run python research/download_models.py).")
        st.use_st, st.embed_model = True, str(MODELS_DIR / backend)
    return st


_SPAN_EN = ((" + đối chứng", " + control"), (" + mốc so sánh", " + comparison baseline"),
            ("chỉ định tính", "qualitative only"))


def _en_span(span: Any) -> str:
    out = str(span or "")
    for vi, en in _SPAN_EN:
        out = out.replace(vi, en)
    return out


def marked_html(marked: str) -> str:
    """Engine marks practice and cue as ⟦…⟧; escape first, then highlight (XSS-safe)."""
    esc = html.escape(marked or "")
    # mention-only rows mark the practice twice (⟦⟦x⟧⟧): collapse nesting first
    while "⟦⟦" in esc or "⟧⟧" in esc:
        esc = esc.replace("⟦⟦", "⟦").replace("⟧⟧", "⟧")
    esc = re.sub(r"⟦([^⟦⟧]*)⟧", r'<mark class="sig-mark">\1</mark>', esc)
    return esc.replace("⟦", "").replace("⟧", "")


def _candidate_record(r: pd.Series) -> dict:
    a = int(r.get("adoption", 0))
    lvl = int(r.get("signal_level", 0))
    return {
        "doc": int(r.get("doc", 0)),
        "sentence_index": int(r.get("sent_i", 0)),
        "practice": str(r.get("practice", "")),
        "practice_source": SOURCES.get(r.get("practice_src"), r.get("practice_src")),
        "adoption_level": a,
        "adoption_stage": STAGES.get(a, str(a)),
        "stage_style": STAGE_STYLE.get(a, "slate"),
        "modality": MODALITY.get(r.get("modality"), r.get("modality")),
        "cue": str(r.get("implemented_cue", "") or ""),
        "evidence_tier": int(r.get("evidence", 0)),
        "evidence_span": _en_span(r.get("evidence_span")),
        "magnitude": float(r.get("magnitude", 0.0) or 0.0),
        "signal_level": lvl,
        "signal_level_name": SIGNAL_LEVELS.get(lvl, ""),
        "template_score": float(r.get("template_score", 0.0) or 0.0),
        "verify": bool(int(r.get("verify_eligible", 0))),
        "actor": str(r.get("actor_span", "") or ""),
        "place": str(r.get("place_span", "") or ""),
        "problem": str(r.get("problem_span", "") or ""),
        "result": str(r.get("result_span", "") or ""),
        "sentence": str(r.get("sentence", "")),
        "marked_html": marked_html(str(r.get("marked", ""))),
    }


def analyze_text(text: str, lexicon_extra: dict[str, list[str]] | None = None,
                 min_adoption: int = 2) -> dict:
    """Adoption & evidence signals for ONE document (no corpus statistics)."""
    text = _norm(text) if "\n" not in (text or "") else unicodedata.normalize("NFC", text)
    if not text.strip():
        return {"candidates": [], "summary": _summary([]), "engine": ENGINE_VERSION}
    df = pd.DataFrame({"Content": [text]})
    _, _, _, _, info = mine(df, "Content", _settings(min_adoption), log=lambda *a: None,
                            lexicon_extra=lexicon_extra or None)
    feats = info.get("_feats")
    cands = [] if feats is None or feats.empty else [
        _candidate_record(r) for _, r in feats.sort_values(
            ["adoption", "evidence", "sent_i"], ascending=[False, False, True]).iterrows()]
    return {"candidates": cands, "summary": _summary(cands), "engine": ENGINE_VERSION,
            "min_adoption": min_adoption,
            "lexicon_extra": {k: len(v) for k, v in (lexicon_extra or {}).items()}}


def _summary(cands: list[dict]) -> dict:
    verified = [c for c in cands if c["verify"]]
    return {
        "candidates": len(cands),
        "verified": len(verified),
        "document_verify": bool(verified),
        "by_stage": {s: sum(1 for c in cands if c["adoption_stage"] == s) for s in STAGES.values()
                     if any(c["adoption_stage"] == s for c in cands)},
        "max_signal_level": max((c["signal_level"] for c in cands), default=0),
    }


def analyze_space_document(doc: dict, use_ner: bool = True, use_prai: bool = True,
                           extra_lexicon: str | None = None, min_adoption: int = 2) -> dict:
    lex = merge_lexicons(
        lexicon_from_entities(doc.get("entities")) if use_ner else {},
        lexicon_from_prai(doc.get("prai")) if use_prai else {},
        load_named_lexicon(extra_lexicon),
    )
    out = analyze_text(doc.get("text", ""), lex, min_adoption=min_adoption)
    out["sources"] = {"ner_lexicon": use_ner, "prai_lexicon": use_prai,
                      "extra_lexicon": extra_lexicon or ""}
    return out


# --------------------------------------------------------------------------- PRAI-A
def _present(term: str, text_norm_lower: str) -> bool:
    """Whole-word occurrence (same matcher as the engine): "rice" is NOT in "price"."""
    from agrisignal.agri_signal_engine import pat
    t = _norm(term).lower()
    if not t:
        return False
    try:
        return bool(pat(t).search(text_norm_lower))
    except re.error:
        return t in text_norm_lower


def ground_prai(text: str, prai: dict | None, min_adoption: int = 2) -> dict:
    """PRAI-A: attach adoption stage, modality and evidence to every PRAI Practice.

    status values:
      * ``not_in_text``  — the practice string does not occur in the document
                           (paraphrase or hallucination; needs human review)
      * ``grounded``     — found and bound to an adoption cue (stage below)
      * ``mention_only`` — found, but no adoption cue binds to it
    """
    text = unicodedata.normalize("NFC", text or "")
    low = _norm(text).lower()
    context = lexicon_from_prai(prai)
    practices: list[tuple[str, str]] = []
    for source in ("gliner", "ai"):
        for it in ((prai or {}).get(source) or {}).get("Practice", []) or []:
            t = it.get("text") if isinstance(it, dict) else it
            c = _clean_term(t or "")
            if not c:
                continue
            known = {p.lower(): i for i, (p, _) in enumerate(practices)}
            if c.lower() not in known:
                practices.append((c, source))
            elif practices[known[c.lower()]][1] != source:
                practices[known[c.lower()]] = (practices[known[c.lower()]][0], "both")

    rows = []
    for term, source in practices:
        base = {"practice": term, "extracted_by": {"gliner": "GLiNER2", "ai": "LLM",
                                                   "both": "GLiNER2 + LLM"}[source]}
        if not _present(term, low):
            rows.append({**base, "status": "not_in_text", "adoption_stage": "Not found in text",
                         "adoption_level": None, "verify": False, "stage_style": "rose",
                         "evidence_tier": 0, "marked_html": "",
                         "note": "Not a verbatim span of the document: paraphrase or hallucination."})
            continue
        lex = merge_lexicons(context, {"practice": [term]})
        res = analyze_text(text, lex, min_adoption=min_adoption)
        mine_rows = [c for c in res["candidates"] if c["practice"].lower() == term.lower()]
        if not mine_rows:
            rows.append({**base, "status": "mention_only", "adoption_stage": STAGES[0],
                         "adoption_level": 0, "verify": False, "stage_style": "slate",
                         "evidence_tier": 0, "marked_html": "",
                         "note": "Present in the text, but no adoption cue refers to it."})
            continue
        best = max(mine_rows, key=lambda c: (c["adoption_level"], c["evidence_tier"]))
        status = "grounded" if best["cue"] else "mention_only"
        rows.append({**base, "status": status, **{k: best[k] for k in (
            "adoption_level", "adoption_stage", "stage_style", "modality", "cue", "evidence_tier",
            "evidence_span", "signal_level", "signal_level_name", "verify", "marked_html")},
            "note": ""})
    summary = {
        "practices": len(rows),
        "not_in_text": sum(r["status"] == "not_in_text" for r in rows),
        "verified": sum(bool(r.get("verify")) for r in rows),
        "planned_or_recommended": sum(r.get("adoption_level") == 1 for r in rows),
        "negated": sum(r.get("adoption_level") == -1 for r in rows),
    }
    return {"practices": rows, "summary": summary, "engine": ENGINE_VERSION,
            "min_adoption": min_adoption}


# --------------------------------------------------------------------------- corpus
def corpus_frame(docs: list[dict]) -> pd.DataFrame:
    """Corpus for AgriSignal, in a stable order (saved time, id) so Gold templates stay valid.

    Following the AgriSignal 3.5 guidance, ``date`` is the PUBLICATION date and ``source``
    the independent PUBLISHER, and both stay empty when unknown. The time a document was
    saved, or the user who saved it, must not stand in for them: that would invent a
    "recent burst" and wrong corroboration counts in the emergence ranking.
    """
    rows = [{"space_id": str(d.get("_id")), "title": d.get("title", ""), "Content": d.get("text", ""),
             "date": d.get("published_at"), "source": d.get("source") or "",
             "_saved": d.get("created_at")} for d in docs]
    df = pd.DataFrame(rows, columns=["space_id", "title", "Content", "date", "source", "_saved"])
    if df.empty:
        return df.drop(columns="_saved")
    df["_sort"] = pd.to_datetime(df["_saved"], errors="coerce", utc=True)
    return df.sort_values(["_sort", "space_id"], na_position="last").drop(
        columns=["_sort", "_saved"]).reset_index(drop=True)


def metadata_coverage(df: pd.DataFrame) -> dict:
    """Share of documents with a publication date / publisher, and the 3.5-style caveats."""
    n = max(len(df), 1)
    dated = int(parse_dates(df.get("date")).notna().sum()) if "date" in df else 0
    sourced = int(df["source"].astype(str).str.strip().ne("").sum()) if "source" in df else 0
    warnings = []
    if dated < len(df):
        warnings.append(f"{len(df) - dated} of {len(df)} documents have no publication date: growth and "
                        "recency in the emergence ranking are weaker (AgriSignal 3.5 guidance).")
    if sourced < len(df):
        warnings.append(f"{len(df) - sourced} of {len(df)} documents have no publisher: independent-source "
                        "corroboration falls back to counting stories.")
    return {"documents": len(df), "dated": dated, "with_source": sourced,
            "dated_share": round(dated / n, 3), "source_share": round(sourced / n, 3), "warnings": warnings}


def corpus_lexicon(docs: list[dict], use_ner: bool, use_prai: bool,
                   extra_lexicon: str | None) -> dict[str, list[str]]:
    parts = [load_named_lexicon(extra_lexicon)]
    for d in docs:
        if use_ner:
            parts.append(lexicon_from_entities(d.get("entities")))
        if use_prai:
            parts.append(lexicon_from_prai(d.get("prai")))
    return merge_lexicons(*parts)


def run_corpus(df: pd.DataFrame, lexicon: dict[str, list[str]], min_adoption: int = 2,
               semantic: bool = True, text_col: str = "Content",
               date_col: str | None = "date", src_col: str | None = "source",
               options: dict | None = None):
    """``options``: recent_months, semantic_budget, allow_next_sentence, backend (3.5 dashboard)."""
    if df.empty:
        raise ValueError("The corpus is empty.")
    st = _settings(min_adoption, semantic=semantic, **(options or {}))
    st.top_n = 500
    return mine(df, text_col, st, date_col=date_col if date_col in df else None,
                src_col=src_col if src_col in df else None, log=lambda *a: None,
                lexicon_extra=lexicon or None)


def table_records(df: pd.DataFrame, limit: int = 200) -> list[dict]:
    if df is None or df.empty:
        return []
    out = []
    for _, r in df.head(limit).iterrows():
        rec = _candidate_record(r)
        rec["emergence_percentile"] = float(r.get("emergence_pct", 0.5) or 0.5)
        rec["signal_class"] = CLASSES.get(r.get("signal_class", ""), r.get("signal_class", ""))
        rec["duplicates"] = int(r.get("n_ban_sao", 1) or 1)
        out.append(rec)
    return out


def corpus_report(result, df: pd.DataFrame) -> dict:
    verify, discover, emerge, sample, info = result
    feats = info.get("_feats", pd.DataFrame())
    stage_counts = (feats["adoption"].map(STAGES).value_counts().to_dict()
                    if feats is not None and not feats.empty else {})
    emergence = []
    if emerge is not None and not emerge.empty:
        for _, r in english_table(emerge).head(50).iterrows():
            emergence.append({k: (v if not isinstance(v, float) else round(v, 3)) for k, v in r.items()
                              if k in ("practice", "emergence_percentile", "emergence_class",
                                       "independent_stories", "sources", "growth_z", "first_seen",
                                       "caution")})
    return {
        "metadata": metadata_coverage(df),
        "documents": int(info.get("so_dong", len(df))),
        "independent_stories": int(info.get("so_cau_chuyen_doc_lap", 0)),
        "candidates": int(info.get("so_ung_vien", 0)),
        "stage_counts": stage_counts,
        "verify": table_records(verify),
        "discover": table_records(discover),
        "emergence": emergence,
        "titles": df["title"].tolist() if "title" in df else [],
        "engine": ENGINE_VERSION,
    }


def corpus_workbook(result, settings_summary: dict) -> bytes:
    return workbook(result, settings_summary)


ANNOTATOR_COLS = ("annotator_1", "annotator_2")


def corpus_gold_template(df: pd.DataFrame) -> pd.DataFrame:
    """Gold template with room for two independent annotators + the adjudicated label.

    AgriSignal 3.5 recommends two readers labelling blind, measuring their agreement,
    then evaluating against the adjudicated label (``gold_verify``).
    """
    g = gold_template(df, "Content")
    if "space_id" in df:
        g.insert(1, "space_id", df["space_id"].values)
        g.insert(2, "title", df["title"].values)
    pos = list(g.columns).index("gold_verify")
    g.insert(pos, "annotator_2", "")
    g.insert(pos, "annotator_1", "")
    return g


def annotator_agreement(gold: pd.DataFrame) -> dict | None:
    """Cohen's kappa between annotator_1 and annotator_2 when both are fully filled in."""
    if not all(c in gold for c in ANNOTATOR_COLS):
        return None
    a = pd.to_numeric(gold["annotator_1"], errors="coerce")
    b = pd.to_numeric(gold["annotator_2"], errors="coerce")
    filled = a.isin([0, 1]) & b.isin([0, 1])
    if not filled.any():
        return None
    if not filled.all():
        return {"complete": False, "labelled_by_both": int(filled.sum()), "n": int(len(gold)),
                "note": "Both annotators must label every document before agreement is reported."}
    from sklearn.metrics import cohen_kappa_score
    a, b = a.astype(int), b.astype(int)
    kappa = float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else 1.0
    disagree = gold.loc[a != b]
    return {"complete": True, "n": int(len(gold)), "raw_agreement": round(float((a == b).mean()), 4),
            "cohen_kappa": round(kappa, 4), "disagreements": int(len(disagree)),
            "disagreement_docs": [int(x) for x in pd.to_numeric(disagree["doc"], errors="coerce").dropna()][:200]}


def evaluate_corpus_gold(gold: pd.DataFrame, df: pd.DataFrame, result, min_adoption: int,
                         predictions: str = "rules", learned: dict | None = None) -> dict:
    """P/R/F1 of the rule VERIFY decision, the learned screen, or both (3.5 dashboard modes)."""
    feats = result[4].get("_feats", pd.DataFrame())
    pred = None
    if predictions != "rules":
        if not learned or not learned.get("available"):
            raise ValueError("The learned screen is not available on this server: "
                             + ((learned or {}).get("reason") or "no classifier."))
        lp = (np.asarray(learned["prob"]) >= learned["threshold"]).astype(int)
        if predictions == "learned":
            pred = lp
        else:  # rules_or_learned
            rule = np.zeros(len(df), dtype=int)
            if feats is not None and not feats.empty:
                ok = (feats["adoption"].astype(int) >= min_adoption) & feats["practice_src"].ne("sem")
                rule[feats.loc[ok, "doc"].astype(int).unique()] = 1
            pred = np.maximum(lp, rule)
    ev = evaluate_document_gold(gold, df, "Content", feats, min_adoption, pred=pred)
    errors = ev.details[ev.details["outcome"].isin(["FP", "FN"])]
    out = {
        "predictions": predictions,
        "tp": ev.tp, "fp": ev.fp, "fn": ev.fn, "tn": ev.tn,
        "precision": round(ev.precision, 4), "recall": round(ev.recall, 4), "f1": round(ev.f1, 4),
        "precision_ci": [round(x, 4) for x in ev.precision_ci],
        "recall_ci": [round(x, 4) for x in ev.recall_ci],
        "n": int(len(ev.details)),
        "errors": [{"doc": int(r["doc"]), "outcome": r["outcome"],
                    "title": str(df["title"].iloc[int(r["doc"])]) if "title" in df else "",
                    "space_id": str(df["space_id"].iloc[int(r["doc"])]) if "space_id" in df else ""}
                   for _, r in errors.iterrows()][:200],
        "agreement": annotator_agreement(gold),
        "note": ("Document-level VERIFY detection over every document, before Top-N truncation. "
                 "It does not measure span extraction or innovation effectiveness. Before reporting "
                 "an F1, have two annotators label blind and report their agreement (kappa)."),
    }
    if learned and learned.get("available") and predictions != "rules":
        trained = int(np.sum(learned.get("in_training", [])))
        if trained:
            out["warning"] = (f"{trained} document(s) were in the classifier's training data; "
                              "learned-screen metrics on them are optimistic.")
    return out


# --------------------------------------------------------------------------- learned screen (H1)
CLASSIFIER_PATH = Path(__file__).resolve().parents[2] / "research" / "models" / "verify_classifier.joblib"
_learned_cache: dict = {}


def learned_screen_status() -> dict:
    """Whether the 3.5 hybrid classifier (BGE + rule features, H1) can run here, and why not."""
    import importlib.util
    if not CLASSIFIER_PATH.exists():
        return {"available": False, "reason": "classifier file research/models/verify_classifier.joblib is missing"}
    if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("tokenizers") is None:
        return {"available": False, "reason": "needs the embeddings extra: uv sync --inexact --extra embeddings"}
    clf = _load_classifier()
    model_dir = CLASSIFIER_PATH.parent.parent / clf.embedding_model     # research/models/bge-small-en-v1.5
    from agrisignal.transformer_backend import is_local_model
    if not is_local_model(str(model_dir)):
        return {"available": False,
                "reason": f"transformer {Path(clf.embedding_model).name} not downloaded: "
                          "uv run python research/download_models.py"}
    return {"available": True, "model_dir": str(model_dir), "model": Path(clf.embedding_model).name,
            "cv": (clf.training_summary or {}).get("grouped_cv", {})}


def _load_classifier():
    if "clf" not in _learned_cache:
        import warnings
        from agrisignal.semantic_classifier import load
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # sklearn minor-version pickle warning
            _learned_cache["clf"] = load(CLASSIFIER_PATH)
    return _learned_cache["clf"]


def run_learned_screen(df: pd.DataFrame, feats: pd.DataFrame) -> dict:
    """Second, learned screen for recall (AgriSignal 3.5 recommendation H1).

    The rules stay the explainable VERIFY decision; this lists documents the classifier
    scores positive although no rule VERIFY fired, for human review.
    """
    st = learned_screen_status()
    if not st["available"]:
        return st
    from agrisignal.agri_signal_engine import Embedder
    from agrisignal.evaluation import _hash
    from agrisignal.semantic_classifier import score
    clf = _load_classifier()
    emb = _learned_cache.get(("emb", st["model_dir"]))
    if emb is None:
        emb = Embedder(True, log=lambda *a: None, model_name=st["model_dir"])
        if not emb.is_dense:
            return {"available": False, "reason": f"could not load the transformer: {emb.error}"}
        _learned_cache[("emb", st["model_dir"])] = emb
    texts = df["Content"].fillna("").astype(str).tolist()
    prob = score(clf, texts, emb, feats)
    seen = set(clf.training_hashes)
    in_training = [_hash(t) in seen for t in texts]
    rule = np.zeros(len(df), dtype=int)
    if feats is not None and not feats.empty:
        ok = feats["verify_eligible"].astype(int) == 1
        rule[feats.loc[ok, "doc"].astype(int).unique()] = 1
    lp = (prob >= clf.threshold).astype(int)
    review = [{"doc": int(i), "probability": round(float(prob[i]), 3), "in_training": bool(in_training[i]),
               "title": str(df["title"].iloc[i]) if "title" in df else "",
               "space_id": str(df["space_id"].iloc[i]) if "space_id" in df else "",
               "excerpt": texts[i][:240]}
              for i in np.argsort(-prob) if lp[i] == 1 and rule[i] == 0]
    langs = pd.Series([detect_text_language(t) for t in texts]).value_counts().to_dict()
    return {"available": True, "model": st["model"], "threshold": clf.threshold, "cv": st["cv"],
            "prob": [round(float(p), 4) for p in prob], "in_training": in_training,
            "learned_positive": int(lp.sum()), "rule_verify": int(rule.sum()),
            "both": int((lp & rule).sum()), "learned_only": int(((lp == 1) & (rule == 0)).sum()),
            "rule_only": int(((lp == 0) & (rule == 1)).sum()), "review": review[:100],
            "languages": langs,
            "note": ("Trained on 996 English Battambang interview units (grouped-CV F1 "
                     f"{(st['cv'] or {}).get('f1', '?')}). Scores on other languages or genres are not "
                     "validated: use it to find candidates for review, never as the decision.")}
# --------------------------------------------------------------------------- 3.5 views (1.9.2)
def landscape(result, limit: int = 1500) -> dict:
    """Adoption x emergence landscape (3.5 dashboard): one point per candidate + a crosstab."""
    feats = result[4].get("_feats", pd.DataFrame())
    if feats is None or feats.empty:
        return {"points": [], "crosstab": {}, "classes": [], "stages": []}
    e = english_table(feats)
    pts = []
    for _, r in e.head(limit).iterrows():
        pts.append({"practice": str(r.get("practice", "")), "adoption": int(r.get("adoption_level", 0)),
                    "stage": str(r.get("adoption_stage", "")),
                    "emergence": round(float(r.get("emergence_percentile", 0.5) or 0.5), 3),
                    "emergence_class": str(r.get("emergence_class", "")),
                    "evidence": int(r.get("evidence_tier", 0) or 0),
                    "score": round(float(r.get("signal_score", 0) or 0), 1),
                    "verify": int(r.get("verify_eligible", 0) or 0), "doc": int(r.get("doc_id", 0) or 0)})
    ct = pd.crosstab(e["adoption_stage"], e["emergence_class"])
    return {"points": pts, "crosstab": {str(k): {str(c): int(v) for c, v in row.items()} for k, row in ct.iterrows()},
            "stages": [str(x) for x in ct.index], "classes": [str(x) for x in ct.columns], "n": int(len(e))}


def sensitivity_check(df: pd.DataFrame, lexicon: dict, min_adoption: int, semantic: bool, result,
                      options: dict | None = None, date_col: str | None = "date",
                      src_col: str | None = "source", k: int = 20, n_draws: int = 100, seed: int = 42) -> dict:
    """3.5 robustness checks, reported in plain English.

    1. Weights: the emergence ranking uses no hand-tuned weights; 100 random weightings
       (Dirichlet) of the 8 ranking features are compared with equal weights (Jaccard@k).
    2. Recent window: the run is repeated with 4 and 9 months; the top-k emerging
       practices are compared with the chosen window (3.5: "run --sensitivity to show the
       conclusion does not change with 4 or 9 months").
    """
    opts = dict(options or {})
    feats = result[4].get("_feats", pd.DataFrame())
    out: dict = {"k": k}
    keys = ["adoption", "evidence", "magnitude", "completeness", "pct_novelty", "pct_growth", "pct_corrob",
            "pct_recency"]
    if feats is None or len(feats) < 8:
        out["weights"] = {"note": f"Too few candidates ({0 if feats is None else len(feats)}; need 8 or more)."}
    else:
        d = feats.copy()
        d["completeness"] = d["who_where"] + d["has_problem"]
        Z = d[[c if c in d else "adoption" for c in keys]].astype(float).values
        Z = (Z - Z.min(axis=0)) / np.maximum(Z.max(axis=0) - Z.min(axis=0), 1e-9)
        kk = max(3, min(k, len(d) // 2))
        uid = d["practice"].astype(str).str.lower().values
        ref = set(uid[np.argsort(-(Z @ np.full(len(keys), 1 / len(keys))))[:kk]])
        rng = np.random.default_rng(seed)
        jac = []
        for _ in range(n_draws):
            top = set(uid[np.argsort(-(Z @ rng.dirichlet(np.ones(len(keys)))))[:kk]])
            jac.append(len(top & ref) / max(1, len(top | ref)))
        jac = np.array(jac)
        m = float(jac.mean())
        out["weights"] = {"k": kk, "draws": n_draws, "jaccard_mean": round(m, 3), "jaccard_min": round(float(jac.min()), 3),
                          "verdict": ("robust: the top practices do not depend on the weights" if m >= 0.8 else
                                      "moderate: report this range as a limitation" if m >= 0.6 else
                                      "weight-dependent: label documents and learn the weights before ranking")}

    def top_practices(res) -> list[str]:
        disc = res[1]
        if disc is None or disc.empty:
            return []
        return list(dict.fromkeys(disc["practice"].astype(str).str.lower()))[:k]

    base_months = int(opts.get("recent_months", 6))
    base = top_practices(result)
    windows = []
    has_date = bool(date_col and date_col in df and parse_dates(df[date_col]).notna().any())
    for months in (4, 9):
        if months == base_months or not has_date:
            continue
        o = {**opts, "recent_months": months}
        other = top_practices(run_corpus(df, lexicon, min_adoption, semantic, "Content", date_col, src_col, o))
        inter = len(set(base) & set(other))
        windows.append({"months": months, "jaccard": round(inter / max(1, len(set(base) | set(other))), 3),
                        "shared_top": inter, "only_here": [p for p in other if p not in base][:5]})
    out["recent_window"] = {"base_months": base_months, "compared": windows,
                            "note": "" if has_date else "No publication dates: the recent window has no effect."}
    return out


def benchmark_table() -> list[dict]:
    """The 3.5 benchmark on the 996 Battambang units (research/benchmark_output)."""
    p = Path(__file__).resolve().parents[2] / "research" / "benchmark_output" / "benchmark_results.csv"
    if not p.exists():
        return []
    b = pd.read_csv(p)
    cols = [c for c in ("id", "solution", "f1", "f1_ci", "precision", "recall", "auc", "ms_per_unit") if c in b]
    return [{c: (round(v, 3) if isinstance(v, float) and v == v else ("" if isinstance(v, float) else v))
             for c, v in r.items()} for r in b[cols].to_dict("records")]


def upload_frame(raw: bytes, filename: str, text_col: str = "", date_col: str = "",
                 source_col: str = "") -> tuple[pd.DataFrame, dict]:
    """Uploaded table -> engine frame (Content/date/source/title) + the columns used."""
    from agrisignal.agri_signal_engine import DATE_COLS, SRC_COLS, TEXT_COLS, pick_col
    df = read_table(raw, filename)
    df.columns = [str(c) for c in df.columns]
    tcol = text_col or pick_col(df, TEXT_COLS)
    if not tcol or tcol not in df:
        raise ValueError(f"No text column found. Columns: {list(df.columns)}")
    dcol = date_col or pick_col(df, DATE_COLS) or ""
    scol = source_col or pick_col(df, SRC_COLS) or ""
    for name, c in (("date", dcol), ("source", scol)):
        if c and c not in df:
            raise ValueError(f"Column {c!r} is not in the file.")
    if dcol and dcol == tcol or scol and scol == tcol:
        raise ValueError("The text column cannot also be the date or source column.")
    keep = {tcol: "Content"}
    if dcol:
        keep[dcol] = "date"
    if scol:
        keep[scol] = "source"
    out = df[list(keep)].rename(columns=keep).copy()
    if "title" in df and "title" not in keep.values():
        out["title"] = df["title"].astype(str)
    else:
        out["title"] = out["Content"].astype(str).str.slice(0, 80)
    out["Content"] = out["Content"].fillna("").astype(str)
    if out["Content"].str.strip().eq("").all():
        raise ValueError(f"The text column {tcol!r} is empty.")
    return out.reset_index(drop=True), {"text": tcol, "date": dcol, "source": scol}


def read_table(upload_bytes: bytes, filename: str) -> pd.DataFrame:
    """CSV (UTF-8, BOM tolerated) or XLSX upload -> DataFrame (strings kept as text)."""
    import io
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xlsm")):
        return pd.read_excel(io.BytesIO(upload_bytes))
    if name.endswith((".csv", ".tsv")) or not name:
        sep = "\t" if name.endswith(".tsv") else ","
        try:
            return pd.read_csv(io.BytesIO(upload_bytes), encoding="utf-8-sig", sep=sep)
        except UnicodeDecodeError:
            return pd.read_csv(io.BytesIO(upload_bytes), encoding="latin-1", sep=sep)
    raise ValueError("Upload a .csv, .tsv or .xlsx file.")
