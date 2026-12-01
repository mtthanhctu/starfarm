"""Innovation Pipeline: one connected run from raw sources to innovation signals.

For every input (text, web URL or YouTube link) the steps run in order, and each
step's OUTPUT is the next step's INPUT:

    1 ingest      source            -> text, title, date, publisher
    2 translate   text              -> analysis text (optional; skipped if no translator)
    3 ner         analysis text     -> entities (GLiNER2; skipped if not installed)
    4 save        text + entities   -> Space document (date/publisher feed emergence)
    5 prai        Space text        -> Problem / Practice / Actor / Impact (GLiNER2 and/or LLM)
    6 relations   text + entities   -> knowledge-graph triples (GLiNER2, optional)
    7 signals     text + entities + PRAI -> adoption stage, evidence, PRAI-A grounding

Then, once for the whole batch:

    8 innovation  all Space documents of the batch (or all Spaces) -> VERIFY (adopted
                  practices with evidence), DISCOVER (emerging candidates), emergence

Optional steps never block the chain: when a model or server is missing the step
is marked "skipped" with the reason, and the next step uses what is available.
AgriSignal (steps 7-8) always runs, so every run ends with innovation signals.
State lives in MongoDB (`pipeline_jobs`), so progress survives page reloads and
works with several workers.
"""
from __future__ import annotations

import asyncio
import datetime
import logging
import os
from urllib.parse import urlparse

from bson import ObjectId
from starlette.concurrency import run_in_threadpool

from src.core.config import DEFAULT_SETTINGS, get_predicates
from src.core.database import get_db
from src.core.utils import ANALYSABLE_LANGUAGES, detect_text_language

logger = logging.getLogger("starfarm.pipeline")

STEPS = ["ingest", "translate", "ner", "save", "prai", "relations", "signals"]
STEP_LABELS = {
    "ingest": "Ingest", "translate": "Translate", "ner": "NER (GLiNER2)", "save": "Save to Spaces",
    "prai": "PRAI", "relations": "KG relations", "signals": "Adoption & evidence",
}
MAX_ITEMS = max(1, int(os.getenv("STARFARM_PIPELINE_MAX_ITEMS", "200")))   # 1.9.2: was 50
# Sources processed at the same time. Web pages and texts are light (network wait); YouTube
# transcription is CPU/GPU-bound, so videos go one at a time unless the server says otherwise.
CONCURRENCY = {"url": max(1, int(os.getenv("STARFARM_PIPELINE_WEB_CONCURRENCY", "4"))),
               "text": 4,
               "youtube": max(1, int(os.getenv("STARFARM_PIPELINE_YOUTUBE_CONCURRENCY", "1")))}
MAX_TEXT = 200_000
_tasks: set[asyncio.Task] = set()        # keep references so jobs are not garbage-collected


def _now():
    return datetime.datetime.now(datetime.timezone.utc)


def new_item(kind: str, value: str, title: str = "") -> dict:
    return {"kind": kind, "input": value if kind != "text" else value[:300], "title": title,
            "status": "pending", "doc_id": None,
            "steps": {s: {"status": "pending", "detail": ""} for s in STEPS}}


async def create_job(owner: str, texts: list[dict], urls: list[str], youtube: list[str], options: dict) -> str:
    items, payload = [], []
    for t in texts:
        if (t.get("text") or "").strip():
            items.append(new_item("text", t["text"], t.get("title", "")))
            payload.append(t["text"][:MAX_TEXT])
    for u in urls:
        items.append(new_item("url", u))
        payload.append(u)
    for y in youtube:
        items.append(new_item("youtube", y))
        payload.append(y)
    if not items:
        raise ValueError("Add at least one text, URL or YouTube link.")
    if len(items) > MAX_ITEMS:
        raise ValueError(f"At most {MAX_ITEMS} sources per run.")
    job = {"owner": owner, "created_at": _now(), "status": "running", "options": options,
           "items": items, "payload": payload, "result": None, "error": None}
    res = await get_db().pipeline_jobs.insert_one(job)
    job_id = str(res.inserted_id)
    task = asyncio.create_task(run_job(job_id))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return job_id


async def mark_interrupted_jobs() -> None:
    """Jobs that were running when the server stopped can never finish: say so."""
    try:
        await get_db().pipeline_jobs.update_many(
            {"status": "running"},
            {"$set": {"status": "failed", "error": "Interrupted: the server restarted during this run."}})
    except Exception as e:  # pragma: no cover
        logger.warning("Could not mark interrupted pipeline jobs: %s", e)


async def _set_step(job_id: str, i: int, step: str, step_status: str, detail: str = "", **item_fields) -> None:
    """Update one step; ``item_fields`` (e.g. status=, title=, doc_id=) update the item itself."""
    upd = {f"items.{i}.steps.{step}.status": step_status, f"items.{i}.steps.{step}.detail": detail[:500]}
    for k, v in item_fields.items():
        upd[f"items.{i}.{k}"] = v
    await get_db().pipeline_jobs.update_one({"_id": ObjectId(job_id)}, {"$set": upd})


# --------------------------------------------------------------------------- steps
async def _ingest(kind: str, value: str, title: str) -> dict:
    if kind == "text":
        text = value.strip()
        return {"text": text, "title": title or text[:70], "source": "", "source_url": "", "published_at": None,
                "detail": f"{len(text):,} characters"}
    if kind == "url":
        from src.services.extractor import extract_url_content
        r = await run_in_threadpool(extract_url_content, value)
        text = (r.get("text") or "").strip()
        if not text:
            raise ValueError("No readable article text at this URL.")
        meta = r.get("metadata") or {}
        published = None
        if meta.get("date"):
            try:
                published = datetime.datetime.fromisoformat(str(meta["date"])[:10]).replace(
                    tzinfo=datetime.timezone.utc)
            except ValueError:
                published = None
        source = meta.get("sitename") or meta.get("hostname") or urlparse(value).netloc
        return {"text": text, "title": meta.get("title") or value, "source": source, "source_url": value,
                "published_at": published,
                "detail": f"{len(text):,} characters from {source}" + (f", published {str(meta['date'])[:10]}" if published else "")}
    if kind == "youtube":
        import os
        import tempfile
        from src.services import transcribe as tr
        if not tr.is_available():
            raise RuntimeError(tr.INSTALL_HINT)
        import shutil
        out_dir = tempfile.mkdtemp(prefix="starfarm_audio_")
        meta: dict = {}
        try:
            audio, vtitle = await run_in_threadpool(tr.download_audio_from_youtube, value, out_dir, meta)
            device = tr.get_available_devices()[0]
            size = os.getenv("STARFARM_WHISPER_MODEL", "small")   # "base" is weak on Vietnamese/Khmer
            res = await run_in_threadpool(tr.transcribe_audio, audio,
                                          size if size in tr.MODEL_SIZES else "small", device)
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)       # the audio file AND its temp folder
        text = (res.get("text") or "").strip()
        if not text:
            raise ValueError("The transcription is empty.")
        # Publisher = the channel (an independent source for corroboration), date = upload date.
        channel = meta.get("channel") or ""
        published = meta.get("published_at")
        source = f"YouTube: {channel}" if channel else "YouTube"
        detail = f"{len(text):,} characters transcribed from {source}"
        detail += f", published {published:%Y-%m-%d}" if published else ", no upload date"
        return {"text": text, "title": vtitle, "source": source, "source_url": value, "published_at": published,
                "detail": detail}
    raise ValueError(f"Unknown source type {kind!r}")


def _unreadable_note(lang: str) -> str:
    if lang in ANALYSABLE_LANGUAGES:
        return ""
    return (f". WARNING: the text is {lang!r}; AgriSignal reads only Vietnamese and English, "
            "so this source will produce no adoption signals until it is translated")


async def _user_labels(owner: str) -> tuple[list[dict], str]:
    user = await get_db().users.find_one({"username": owner})
    st = (user or {}).get("settings") or DEFAULT_SETTINGS
    return st.get("labels", []), st.get("language", "en")


async def _relations(text: str, labels: list[str], model_id: str, lang: str) -> list[dict]:
    from src.services.ner import extract_with_schema
    preds = await get_predicates(get_db())
    rel_map = {p["name"]: p.get(f"desc_{lang}") or p.get("desc_en") or p["name"] for p in preds}
    res = await run_in_threadpool(extract_with_schema, text, labels, rel_map, model_id)
    out, seen = [], set()
    for name, triples in (res.get("relation_extraction") or {}).items():
        p = next((x for x in preds if x["name"] == name), {})
        label = p.get(f"label_{lang}") or p.get("label_en") or name
        for s_, o_ in triples:
            t = (str(s_).strip(), label, str(o_).strip())
            if all(t) and t not in seen:
                seen.add(t)
                out.append({"subject": t[0], "predicate": t[1], "object": t[2]})
    return out


async def _run_item(job_id: str, i: int, item: dict, value: str, owner: str, opts: dict) -> str | None:
    from src.services import ner as ner_svc
    from src.services import signals as S

    # 1 ingest ---------------------------------------------------------------
    await _set_step(job_id, i, "ingest", "running", status="running")
    try:
        ing = await _ingest(item["kind"], value, item.get("title", ""))
    except Exception as e:
        await _set_step(job_id, i, "ingest", "failed", str(e), status="failed")
        for s in STEPS[1:]:
            await _set_step(job_id, i, s, "skipped", "no text (ingest failed)")
        return None
    text, title = ing["text"][:MAX_TEXT], (ing["title"] or "Untitled")[:200]
    lang = detect_text_language(text)
    await _set_step(job_id, i, "ingest", "ok", f"{ing['detail']}; language: {lang}", title=title)

    # 2 translate ------------------------------------------------------------
    original, translated_from = None, None
    target = opts.get("translate_to") or ""
    auto = ""
    if not target and lang not in ANALYSABLE_LANGUAGES:
        # AgriSignal's lexicon and cues read only Vietnamese and English: a Khmer or Thai
        # source analysed as-is gives no signals at all, silently. Translate it to English.
        target, auto = "en", f" (automatic: AgriSignal cannot read {lang!r})"
    if not target:
        await _set_step(job_id, i, "translate", "skipped", "not requested (AgriSignal reads Vietnamese and English)")
    elif target == lang:
        await _set_step(job_id, i, "translate", "skipped", f"already in {target}")
    else:
        await _set_step(job_id, i, "translate", "running")
        try:
            from src.services.translate import translate_any
            tr = await translate_any(text, lang, target)
            if tr.get("translated_text", "").strip():
                original, translated_from, text = text, lang, tr["translated_text"].strip()
                await _set_step(job_id, i, "translate", "ok",
                                f"{lang} -> {target} with {tr.get('model_used', '?')}{auto}; "
                                "next steps use the translation")
            else:
                await _set_step(job_id, i, "translate", "skipped", "empty translation; continuing with the original"
                                + _unreadable_note(lang))
        except Exception as e:
            await _set_step(job_id, i, "translate", "skipped", f"{e} - continuing with the original text"
                            + _unreadable_note(lang))

    # 3 NER ------------------------------------------------------------------
    labels_cfg, ui_lang = await _user_labels(owner)
    entities, label_names, model_id = {}, [], opts.get("ner_model") or "gliner2-multi-v1"
    if not opts.get("use_ner", True):
        await _set_step(job_id, i, "ner", "skipped", "turned off")
    elif not ner_svc.is_available():
        await _set_step(job_id, i, "ner", "skipped", "GLiNER2 not installed (uv sync --inexact --extra ner)")
    else:
        await _set_step(job_id, i, "ner", "running")
        try:
            desc = {l["name"]: l.get(f"desc_{ui_lang}") or l.get("desc_en") or l["name"] for l in labels_cfg}
            res = await run_in_threadpool(ner_svc.extract_entities, text, desc, model_id)
            entities = res.get("entities", {}) or {}
            label_names = list(desc)
            n = sum(len(v) for v in entities.values())
            lex = S.lexicon_from_entities(entities)
            await _set_step(job_id, i, "ner", "ok",
                            f"{n} entities; {sum(len(v) for v in lex.values())} become rule-lexicon terms for step 7")
        except Exception as e:
            await _set_step(job_id, i, "ner", "skipped", f"NER failed: {e}")

    # 4 save -----------------------------------------------------------------
    await _set_step(job_id, i, "save", "running")
    doc = {"title": title, "text": text, "entities": entities, "labels": label_names,
           "model": model_id if label_names else "rules only (no NER)",
           "author": owner, "created_at": _now(), "source": ing["source"], "source_url": ing["source_url"],
           "published_at": ing["published_at"], "language": detect_text_language(text),
           "pipeline_job": job_id}
    if original:
        doc.update({"original_text": original, "translated_from": translated_from})
    db = get_db()
    doc_id = (await db.spaces_documents.insert_one(doc)).inserted_id
    await _set_step(job_id, i, "save", "ok", "Space document created", doc_id=str(doc_id))

    # 5 PRAI -----------------------------------------------------------------
    prai, notes = {}, []
    if ner_svc.is_available() and opts.get("use_ner", True):
        await _set_step(job_id, i, "prai", "running")
        try:
            from src.services.prai import prai_gliner
            prai["gliner"] = await run_in_threadpool(prai_gliner, text, model_id)
            notes.append(f"GLiNER2: {sum(len(v) for v in prai['gliner'].values())} items")
        except Exception as e:
            notes.append(f"GLiNER2 failed: {e}")
    if opts.get("prai_llm"):
        await _set_step(job_id, i, "prai", "running", "; ".join(notes))
        try:
            from src.services.prai import prai_llm
            prai["ai"] = await prai_llm(text)
            notes.append(f"LLM: {sum(len(v) for v in prai['ai'].values())} items")
        except Exception as e:
            notes.append(f"LLM unavailable: {str(e)[:160]}")
    if prai:
        await db.spaces_documents.update_one({"_id": doc_id}, {"$set": {"prai": prai}})
        n_prac = sum(len(b.get("Practice", [])) for b in prai.values())
        await _set_step(job_id, i, "prai", "ok", "; ".join(notes) + f"; {n_prac} practices go to PRAI-A in step 7")
    else:
        await _set_step(job_id, i, "prai", "skipped",
                        "; ".join(notes) or "needs GLiNER2 or an LLM (tick 'PRAI with LLM')")

    # 6 relations -------------------------------------------------------------
    if not opts.get("relations"):
        await _set_step(job_id, i, "relations", "skipped", "not requested")
    elif not ner_svc.is_available() or not label_names:
        await _set_step(job_id, i, "relations", "skipped", "needs GLiNER2")
    else:
        await _set_step(job_id, i, "relations", "running")
        try:
            rels = await _relations(text, label_names, model_id, ui_lang)
            await db.spaces_documents.update_one({"_id": doc_id}, {"$set": {"relations": rels}})
            await _set_step(job_id, i, "relations", "ok", f"{len(rels)} triples added to the knowledge graph")
        except Exception as e:
            await _set_step(job_id, i, "relations", "skipped", f"relation extraction failed: {e}")

    # 7 adoption & evidence (AgriSignal + PRAI-A) -----------------------------
    await _set_step(job_id, i, "signals", "running")
    saved = await db.spaces_documents.find_one({"_id": doc_id})
    sig = await run_in_threadpool(S.analyze_space_document, saved, True, True, opts.get("lexicon") or None,
                                  int(opts.get("min_adoption", 2)))
    upd = {"signals": sig}
    detail = (f"{sig['summary']['candidates']} practice candidates, {sig['summary']['verified']} VERIFY "
              f"(lexicon +{sum(sig.get('lexicon_extra', {}).values())} terms from NER/PRAI)")
    if any((prai.get(k) or {}).get("Practice") for k in ("gliner", "ai")):
        g = await run_in_threadpool(S.ground_prai, text, prai, int(opts.get("min_adoption", 2)))
        upd["prai.grounding"] = g
        detail += f"; PRAI-A: {g['summary']['verified']} verified, {g['summary']['not_in_text']} not in text"
    await db.spaces_documents.update_one({"_id": doc_id}, {"$set": upd})
    await _set_step(job_id, i, "signals", "ok", detail, status="done")
    return str(doc_id)


async def run_job(job_id: str) -> None:
    from src.services import signals as S
    db = get_db()
    await S.refresh_custom_lexicons(db)
    job = await db.pipeline_jobs.find_one({"_id": ObjectId(job_id)})
    opts = job.get("options") or {}
    doc_ids: list[str] = []
    sems = {k: asyncio.Semaphore(n) for k, n in CONCURRENCY.items()}

    async def one(i: int, item: dict) -> str | None:
        async with sems.get(item["kind"], sems["text"]):
            try:
                return await _run_item(job_id, i, item, job["payload"][i], job["owner"], opts)
            except Exception as e:  # unexpected: record and continue with the other sources
                logger.exception("Pipeline item %s/%s failed", job_id, i)
                await _set_step(job_id, i, "signals", "failed", f"unexpected error: {e}", status="failed")
                return None

    try:
        # 1.9.2: sources run in parallel (by kind, see CONCURRENCY); results keep the input order
        results = await asyncio.gather(*(one(i, it) for i, it in enumerate(job["items"])))
        doc_ids = [d for d in results if d]
        # 8 innovation signals over the batch ---------------------------------
        result = await build_innovation_report(job["owner"], doc_ids, opts)
        await db.pipeline_jobs.update_one({"_id": ObjectId(job_id)}, {"$set": {
            "status": "done", "finished_at": _now(), "result": result, "doc_ids": doc_ids}})
    except Exception as e:
        logger.exception("Pipeline job %s failed", job_id)
        await db.pipeline_jobs.update_one({"_id": ObjectId(job_id)}, {"$set": {
            "status": "failed", "finished_at": _now(), "error": str(e), "doc_ids": doc_ids}})


async def corpus_docs(owner: str, doc_ids: list[str], scope: str) -> list[dict]:
    db = get_db()
    if scope == "all":
        return await db.spaces_documents.find({}).to_list(length=20_000)
    return await db.spaces_documents.find({"_id": {"$in": [ObjectId(d) for d in doc_ids]}}).to_list(length=1000)


async def build_innovation_report(owner: str, doc_ids: list[str], opts: dict) -> dict | None:
    from src.services import signals as S
    scope = opts.get("final_scope") or "batch"
    docs = await corpus_docs(owner, doc_ids, scope)
    if not docs:
        return {"documents": 0, "verify": [], "discover": [], "emergence": [], "scope": scope,
                "note": "No document reached the analysis step."}
    df = S.corpus_frame(docs)
    lex = S.corpus_lexicon(docs, True, True, opts.get("lexicon") or None)
    result = await run_in_threadpool(S.run_corpus, df, lex, int(opts.get("min_adoption", 2)), True)
    report = S.corpus_report(result, df)
    learned = await run_in_threadpool(S.run_learned_screen, df, result[4].get("_feats"))
    learned.pop("prob", None)
    learned.pop("in_training", None)
    report["learned"] = learned
    ids = df["space_id"].tolist()
    for table in ("verify", "discover"):
        for row in report[table]:
            row["space_id"] = ids[row["doc"]] if 0 <= row["doc"] < len(ids) else ""
            row["title"] = df["title"].iloc[row["doc"]] if 0 <= row["doc"] < len(ids) else ""
    report["scope"] = scope
    return report
