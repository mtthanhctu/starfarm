"""AgriSignal routes: adoption & evidence signals, PRAI-A grounding, corpus evaluation.

All endpoints are stateless: a corpus run is recomputed from the stored Space
documents (the engine is deterministic), so exports and Gold evaluation always
refer to exactly the same frozen configuration and work with several workers.
"""
from __future__ import annotations

import datetime
import io
import logging

from fastapi import APIRouter, Cookie, Depends, File, Form, Request, UploadFile, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from agrisignal.agri_signal_engine import DATE_COLS, SIGNAL_LEVEL_RULE, SRC_COLS, TEXT_COLS, pick_col
from src.core.database import get_db
from src.core.deps import can_edit, load_space_doc, page_session, require_admin, require_user
from src.core.templates import templates
from src.services import explain as XP
from src.services import signals as S

logger = logging.getLogger("starfarm.routes.signals")
router = APIRouter()

MAX_TEXT_CHARS = 200_000
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_ROWS = 50_000
MAX_CORPUS_DOCS = 20_000


class AnalyzeIn(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_CHARS)
    lexicon: str | None = None
    min_adoption: int = Field(2, ge=0, le=4)


class ExplainIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5_000)
    model: str = Field("tfidf", pattern=r"^(rules|tfidf|hybrid)$")
    methods: list[str] = Field(default_factory=lambda: ["lime", "shap"], max_length=2)
    n_samples: int = Field(600, ge=100, le=2000)
    lexicon: str | None = None
    min_adoption: int = Field(2, ge=0, le=4)
    seed: int = Field(0, ge=0, le=10_000)


class SpaceAnalyzeIn(BaseModel):
    use_ner: bool = True
    use_prai: bool = True
    lexicon: str | None = None
    min_adoption: int = Field(2, ge=0, le=4)


class CorpusIn(BaseModel):
    use_ner: bool = True
    use_prai: bool = True
    lexicon: str | None = None
    min_adoption: int = Field(2, ge=0, le=4)
    semantic: bool = True
    mine_only: bool = False


def _settings_summary(p: CorpusIn | SpaceAnalyzeIn) -> dict:
    return {"engine": S.ENGINE_VERSION, "backend": "TF-IDF (deterministic)",
            "min_adoption": p.min_adoption, "ner_lexicon": p.use_ner, "prai_lexicon": p.use_prai,
            "extra_lexicon": p.lexicon or "", "signal_level_rule": SIGNAL_LEVEL_RULE,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}


# ------------------------------------------------------------------ page
@router.get("/signals", response_class=HTMLResponse)
async def signals_page(request: Request, session_id: str | None = Cookie(default=None)):
    session = await page_session(session_id)
    if not session:
        response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        response.delete_cookie(key="session_id")
        return response
    await S.refresh_custom_lexicons(get_db())
    n_docs = await get_db().spaces_documents.count_documents({})
    return templates.TemplateResponse(request=request, name="signals.html", context={
        "username": session["username"], "is_admin": session["is_admin"],
        "active_page": "signals", "lexicons": list(S.available_lexicons()),
        "n_space_docs": n_docs, "signal_level_rule": SIGNAL_LEVEL_RULE,
        "slot_map": S.DEFAULT_SLOT_MAP, "learned_status": S.learned_screen_status(),
        "custom_lexicons": sorted(S._custom_lexicons),
        "explain_models": XP.model_status(), "explain_global": XP.tfidf_global(25),
        "backends": S.available_backends(), "recent_choices": S.RECENT_MONTHS_CHOICES,
        "budget_choices": S.BUDGET_CHOICES, "benchmark": S.benchmark_table(),
        "open_vocab_default": S.OPEN_VOCAB_DEFAULT,
    })


# ------------------------------------------------------------------ single text
@router.post("/api/signals/analyze")
async def api_analyze(body: AnalyzeIn, session: dict = Depends(require_user)):
    await S.refresh_custom_lexicons(get_db())
    try:
        lex = S.load_named_lexicon(body.lexicon)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    res = await run_in_threadpool(S.analyze_text, body.text, lex, body.min_adoption)
    return {"success": True, **res}


# ------------------------------------------------------------------ explanations (LIME / SHAP)
@router.get("/api/signals/explain/models")
async def api_explain_models(session: dict = Depends(require_user)):
    return {"success": True, "models": XP.model_status()}


@router.post("/api/signals/explain")
async def api_explain(body: ExplainIn, session: dict = Depends(require_user)):
    """Word-level LIME and Kernel SHAP explanation of one passage for one VERIFY model."""
    await S.refresh_custom_lexicons(get_db())
    try:
        lex = XP.lexicon_for(body.lexicon)
        res = await run_in_threadpool(XP.explain_text, body.text, body.model, body.methods,
                                      body.n_samples, lex, body.min_adoption, body.seed)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    logger.info("Explanation (%s, %s) by %s: %d words", body.model, ",".join(body.methods),
                session["username"], res["n_words"])
    return {"success": True, **res}


# ------------------------------------------------------------------ Space document
@router.post("/spaces/{doc_id}/signals/analyze")
async def space_analyze(doc_id: str, body: SpaceAnalyzeIn | None = None,
                        session: dict = Depends(require_user)):
    body = body or SpaceAnalyzeIn()
    await S.refresh_custom_lexicons(get_db())
    doc = await load_space_doc(doc_id, session, for_edit=False)
    try:
        res = await run_in_threadpool(S.analyze_space_document, doc, body.use_ner, body.use_prai,
                                      body.lexicon, body.min_adoption)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    res["settings"] = _settings_summary(body)
    saved = False
    if can_edit(doc, session):
        await get_db().spaces_documents.update_one({"_id": doc["_id"]}, {"$set": {"signals": res}})
        saved = True
    logger.info("AgriSignal analysis of doc %s by %s: %s", doc_id, session["username"], res["summary"])
    return {"success": True, "saved": saved, **res}


@router.post("/spaces/{doc_id}/prai/ground")
async def space_ground_prai(doc_id: str, session: dict = Depends(require_user)):
    doc = await load_space_doc(doc_id, session, for_edit=False)
    prai = doc.get("prai") or {}
    if not any((prai.get(k) or {}).get("Practice") for k in ("gliner", "ai")):
        return {"success": False,
                "error": "No PRAI practices yet. Run 'Extract with GLiNER2' or 'AI Extract' first."}
    res = await run_in_threadpool(S.ground_prai, doc.get("text", ""), prai)
    saved = False
    if can_edit(doc, session):
        await get_db().spaces_documents.update_one({"_id": doc["_id"]},
                                                   {"$set": {"prai.grounding": res}})
        saved = True
    return {"success": True, "saved": saved, **res}


# ------------------------------------------------------------------ corpus of Spaces
async def _corpus(p: CorpusIn, session: dict):
    await S.refresh_custom_lexicons(get_db())
    query = {"author": session["username"]} if p.mine_only else {}
    docs = await get_db().spaces_documents.find(query).to_list(length=MAX_CORPUS_DOCS)
    if not docs:
        raise ValueError("No Space documents yet. Save NER results to Spaces first.")
    df = S.corpus_frame(docs)
    lex = S.corpus_lexicon(docs, p.use_ner, p.use_prai, p.lexicon)
    result = await run_in_threadpool(S.run_corpus, df, lex, p.min_adoption, p.semantic)
    return df, result


@router.post("/api/signals/corpus")
async def api_corpus(body: CorpusIn, session: dict = Depends(require_user)):
    try:
        df, result = await _corpus(body, session)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    report = S.corpus_report(result, df)
    learned = await run_in_threadpool(S.run_learned_screen, df, result[4].get("_feats"))
    learned.pop("prob", None)
    learned.pop("in_training", None)
    return {"success": True, **report, "learned": learned, "settings": _settings_summary(body)}


def _corpus_params(use_ner: bool, use_prai: bool, lexicon: str | None, min_adoption: int,
                   semantic: bool, mine_only: bool) -> CorpusIn:
    return CorpusIn(use_ner=use_ner, use_prai=use_prai, lexicon=lexicon or None,
                    min_adoption=min_adoption, semantic=semantic, mine_only=mine_only)


@router.get("/api/signals/corpus.xlsx")
async def corpus_xlsx(use_ner: bool = True, use_prai: bool = True, lexicon: str | None = None,
                      min_adoption: int = 2, semantic: bool = True, mine_only: bool = False,
                      session: dict = Depends(require_user)):
    p = _corpus_params(use_ner, use_prai, lexicon, min_adoption, semantic, mine_only)
    try:
        _, result = await _corpus(p, session)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    data = await run_in_threadpool(S.corpus_workbook, result, _settings_summary(p))
    return Response(data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": 'attachment; filename="starfarm_signals.xlsx"'})


@router.get("/api/signals/corpus-gold-template.csv")
async def corpus_gold_template(mine_only: bool = False, session: dict = Depends(require_user)):
    query = {"author": session["username"]} if mine_only else {}
    docs = await get_db().spaces_documents.find(query).to_list(length=MAX_CORPUS_DOCS)
    if not docs:
        return {"success": False, "error": "No Space documents yet."}
    gold = S.corpus_gold_template(S.corpus_frame(docs))
    buf = io.StringIO()
    gold.to_csv(buf, index=False)
    return Response(("﻿" + buf.getvalue()).encode("utf-8"), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="starfarm_gold_template.csv"'})


@router.post("/api/signals/corpus/evaluate")
async def corpus_evaluate(gold_file: UploadFile = File(...), use_ner: bool = Form(True),
                          use_prai: bool = Form(True), lexicon: str = Form(""),
                          min_adoption: int = Form(2), semantic: bool = Form(True),
                          mine_only: bool = Form(False), predictions: str = Form("rules"),
                          session: dict = Depends(require_user)):
    if predictions not in ("rules", "learned", "rules_or_learned"):
        return {"success": False, "error": "predictions must be rules, learned or rules_or_learned."}
    p = _corpus_params(use_ner, use_prai, lexicon, min_adoption, semantic, mine_only)
    raw = await gold_file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        return {"success": False, "error": "File too large (max 25 MB)."}
    try:
        gold = S.read_table(raw, gold_file.filename or "")
        df, result = await _corpus(p, session)
        learned = None
        if predictions != "rules":
            learned = await run_in_threadpool(S.run_learned_screen, df, result[4].get("_feats"))
        metrics = await run_in_threadpool(S.evaluate_corpus_gold, gold, df, result, p.min_adoption,
                                          predictions, learned)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    logger.info("Gold evaluation by %s: P=%.3f R=%.3f F1=%.3f (n=%d)", session["username"],
                metrics["precision"], metrics["recall"], metrics["f1"], metrics["n"])
    return {"success": True, **metrics, "settings": _settings_summary(p)}


# ------------------------------------------------------------------ arbitrary uploaded corpus (3.5 dashboard)
async def _read_upload(file: UploadFile) -> bytes:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("File too large (max 25 MB).")
    return raw


def _upload_options(recent_months: int, semantic_budget: float, allow_next: bool, backend: str,
                    open_vocab: bool = S.OPEN_VOCAB_DEFAULT) -> dict:
    return {"recent_months": int(recent_months), "semantic_budget": float(semantic_budget),
            "allow_next_sentence": bool(allow_next), "backend": backend or "tfidf",
            "open_vocab": bool(open_vocab)}


async def _upload_run(raw: bytes, filename: str, text_col: str, date_col: str, source_col: str, lexicon: str,
                      min_adoption: int, semantic: bool, options: dict):
    try:
        df, cols = S.upload_frame(raw, filename, text_col, date_col, source_col)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not read the file: {e}") from e
    if len(df) > MAX_UPLOAD_ROWS:
        raise ValueError(f"Too many rows ({len(df)}); the limit is {MAX_UPLOAD_ROWS}.")
    if min_adoption not in (2, 3):
        raise ValueError("Minimum verified adoption must be 2 (Pilot) or 3 (Implemented).")
    await S.refresh_custom_lexicons(get_db())
    lex = S.load_named_lexicon(lexicon or None)
    result = await run_in_threadpool(S.run_corpus, df, lex, min_adoption, semantic, "Content",
                                     "date" if cols["date"] else None, "source" if cols["source"] else None,
                                     options)
    return df, cols, lex, result


def _upload_summary(filename, cols, lexicon, min_adoption, semantic, options, result) -> dict:
    backends = {b["id"]: b["label"] for b in S.available_backends()}
    return {"engine": S.ENGINE_VERSION, "file": filename, "text_column": cols["text"],
            "date_column": cols["date"], "source_column": cols["source"], "min_adoption": min_adoption,
            "minimum_stage": "Pilot" if min_adoption == 2 else "Implemented",
            "recent_months": options["recent_months"], "semantic_discovery": semantic,
            "semantic_budget": options["semantic_budget"] if semantic else 0,
            "next_sentence": options["allow_next_sentence"],
            "open_vocabulary": options.get("open_vocab", S.OPEN_VOCAB_DEFAULT),
            "text_representation": backends.get(options["backend"], options["backend"]),
            "embedder_used": str(result[4].get("embedder", "")),
            "extra_lexicon": lexicon, "signal_level_rule": SIGNAL_LEVEL_RULE}


@router.post("/api/signals/upload/columns")
async def upload_columns(file: UploadFile = File(...), session: dict = Depends(require_user)):
    """Columns of an uploaded table and the ones AgriSignal would pick (for the column menus)."""
    try:
        df = S.read_table(await _read_upload(file), file.filename or "")
    except Exception as e:
        return {"success": False, "error": f"Could not read the file: {e}"}
    df.columns = [str(c) for c in df.columns]
    preview = df.head(3).map(lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v)[:120]).to_dict("records")
    return {"success": True, "rows": int(len(df)), "columns": list(df.columns),
            "guess": {"text": pick_col(df, TEXT_COLS) or "", "date": pick_col(df, DATE_COLS) or "",
                      "source": pick_col(df, SRC_COLS) or ""}, "preview": preview}


@router.post("/api/signals/upload")
async def upload_corpus(file: UploadFile = File(...), text_col: str = Form(""), date_col: str = Form(""),
                        source_col: str = Form(""), lexicon: str = Form(""), min_adoption: int = Form(2),
                        semantic: bool = Form(True), output: str = Form("json"),
                        recent_months: int = Form(6), semantic_budget: float = Form(0.02),
                        allow_next: bool = Form(True), backend: str = Form("tfidf"),
                          open_vocab: bool = Form(S.OPEN_VOCAB_DEFAULT),
                        learned: bool = Form(False), sensitivity: bool = Form(False),
                        session: dict = Depends(require_user)):
    options = _upload_options(recent_months, semantic_budget, allow_next, backend, open_vocab)
    try:
        raw = await _read_upload(file)
        df, cols, lex, result = await _upload_run(raw, file.filename or "", text_col, date_col, source_col,
                                                  lexicon, min_adoption, semantic, options)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    summary = _upload_summary(file.filename, cols, lexicon, min_adoption, semantic, options, result)
    if output == "xlsx":
        data = await run_in_threadpool(S.corpus_workbook, result, summary)
        return Response(data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": 'attachment; filename="agrisignal_results.xlsx"'})
    out = {"success": True, **S.corpus_report(result, df), "settings": summary,
           "columns": cols, "landscape": S.landscape(result)}
    if learned:
        L = await run_in_threadpool(S.run_learned_screen, df, result[4].get("_feats"))
        L.pop("prob", None)
        L.pop("in_training", None)
        out["learned"] = L
    if sensitivity:
        try:
            out["sensitivity"] = await run_in_threadpool(
                S.sensitivity_check, df, lex, min_adoption, semantic, result, options,
                "date" if cols["date"] else None, "source" if cols["source"] else None)
        except ValueError as e:
            out["sensitivity"] = {"error": str(e)}
    return out


@router.post("/api/signals/upload/gold-template")
async def upload_gold_template(file: UploadFile = File(...), text_col: str = Form(""), date_col: str = Form(""),
                               source_col: str = Form(""), session: dict = Depends(require_user)):
    """Gold template for the uploaded file itself (two annotators + adjudicated label)."""
    try:
        df, _ = S.upload_frame(await _read_upload(file), file.filename or "", text_col, date_col, source_col)
    except Exception as e:
        return {"success": False, "error": str(e)}
    gold = S.corpus_gold_template(df)
    buf = io.StringIO()
    gold.to_csv(buf, index=False)
    return Response(("\ufeff" + buf.getvalue()).encode("utf-8"), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="agrisignal_gold_template.csv"'})


@router.post("/api/signals/upload/evaluate")
async def upload_evaluate(file: UploadFile = File(...), gold_file: UploadFile = File(...),
                          text_col: str = Form(""), date_col: str = Form(""), source_col: str = Form(""),
                          lexicon: str = Form(""), min_adoption: int = Form(2), semantic: bool = Form(True),
                          recent_months: int = Form(6), semantic_budget: float = Form(0.02),
                          allow_next: bool = Form(True), backend: str = Form("tfidf"),
                          open_vocab: bool = Form(S.OPEN_VOCAB_DEFAULT),
                          predictions: str = Form("rules"), session: dict = Depends(require_user)):
    """Held-out document-level evaluation of the uploaded corpus against a completed Gold file."""
    if predictions not in ("rules", "learned", "rules_or_learned"):
        return {"success": False, "error": "predictions must be rules, learned or rules_or_learned."}
    options = _upload_options(recent_months, semantic_budget, allow_next, backend, open_vocab)
    try:
        raw = await _read_upload(file)
        gold = S.read_table(await _read_upload(gold_file), gold_file.filename or "")
        df, cols, _, result = await _upload_run(raw, file.filename or "", text_col, date_col, source_col,
                                                lexicon, min_adoption, semantic, options)
        learned = None
        if predictions != "rules":
            learned = await run_in_threadpool(S.run_learned_screen, df, result[4].get("_feats"))
        metrics = await run_in_threadpool(S.evaluate_corpus_gold, gold, df, result, min_adoption,
                                          predictions, learned)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    return {"success": True, **metrics,
            "settings": _upload_summary(file.filename, cols, lexicon, min_adoption, semantic, options, result)}


# ------------------------------------------------------------------ English examples (1.9.2)
_EXAMPLE_LEXICON = {
    "practice": ["alternate wetting and drying", "ST25 rice variety", "drip irrigation", "biochar",
                 "solar-powered pump", "drone spraying"],
    "actor": ["cooperative", "smallholder farmers", "extension officers"],
    "problem": ["saltwater intrusion", "drought", "brown planthopper"],
    "result_word": ["water savings", "yield", "methane emissions"],
    "place": ["Soc Trang", "Battambang", "Mekong Delta"],
}


@router.get("/api/signals/examples/corpus.csv")
async def example_corpus(session: dict = Depends(require_user)):
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "research" / "sample_data_en.csv"
    return Response(p.read_bytes(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="agrisignal_example_corpus.csv"'})


@router.get("/api/signals/examples/lexicon.json")
async def example_lexicon(session: dict = Depends(require_user)):
    import json
    return Response(json.dumps(_EXAMPLE_LEXICON, indent=2).encode("utf-8"), media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="lexicon_example.json"'})


# ------------------------------------------------------------------ custom lexicons (admin)
@router.get("/api/signals/lexicons")
async def list_lexicons(session: dict = Depends(require_user)):
    await S.refresh_custom_lexicons(get_db())
    out = []
    for name, origin in S.available_lexicons().items():
        lex = S.load_named_lexicon(name)
        out.append({"name": name, "origin": "bundled" if origin != "uploaded" else "uploaded",
                    "terms": {k: len(v) for k, v in lex.items()}})
    return {"success": True, "lexicons": out}


@router.post("/api/signals/lexicons")
async def upload_lexicon(name: str = Form(...), file: UploadFile = File(...),
                         session: dict = Depends(require_admin)):
    """Add a lexicon JSON (same keys as the 3.5 dashboard upload) usable as 'Extra lexicon' everywhere."""
    import json
    import re
    name = name.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,40}", name):
        return {"success": False, "error": "Name: 2-41 characters, letters, digits, - or _."}
    if (S.LEXICON_DIR / f"{name}.json").exists():
        return {"success": False, "error": f"'{name}' is a bundled lexicon; choose another name."}
    raw = await file.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        return {"success": False, "error": "Lexicon file too large (max 2 MB)."}
    try:
        terms = S.validate_lexicon(json.loads(raw.decode("utf-8-sig")))
    except (ValueError, UnicodeDecodeError) as e:
        return {"success": False, "error": str(e)}
    await get_db().lexicons.update_one({"name": name}, {"$set": {
        "name": name, "terms": terms, "created_by": session["username"],
        "updated_at": datetime.datetime.now(datetime.timezone.utc)}}, upsert=True)
    await S.refresh_custom_lexicons(get_db())
    logger.info("Lexicon %s uploaded by %s: %s", name, session["username"], {k: len(v) for k, v in terms.items()})
    return {"success": True, "name": name, "terms": {k: len(v) for k, v in terms.items()}}


@router.post("/api/signals/lexicons/{name}/delete")
async def delete_lexicon(name: str, session: dict = Depends(require_admin)):
    res = await get_db().lexicons.delete_one({"name": name})
    await S.refresh_custom_lexicons(get_db())
    return {"success": bool(res.deleted_count), "error": None if res.deleted_count else "Not found."}
