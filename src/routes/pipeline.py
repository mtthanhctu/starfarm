"""Innovation Pipeline routes: start a connected run, follow its progress, export its signals."""
from __future__ import annotations

import datetime
import logging
import re

from bson import ObjectId
from fastapi import APIRouter, Cookie, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.core.database import get_db
from src.core.deps import page_session, require_user
from src.core.templates import templates
from src.services import capabilities
from src.services import links as LK
from src.services import pipeline as P
from src.services import signals as S

logger = logging.getLogger("starfarm.routes.pipeline")
router = APIRouter()

YOUTUBE_RX = re.compile(r"^(https?://)?(www\.|m\.)?(youtube\.com|youtu\.be|youtube-nocookie\.com)/", re.I)


class TextIn(BaseModel):
    title: str = Field("", max_length=300)
    text: str = Field(..., max_length=P.MAX_TEXT)


class PipelineIn(BaseModel):
    texts: list[TextIn] = []
    urls: list[str] = []
    youtube: list[str] = []
    translate_to: str = Field("", pattern=r"^(|en|vi)$")
    use_ner: bool = True
    prai_llm: bool = False
    relations: bool = False
    final_scope: str = Field("batch", pattern=r"^(batch|all)$")
    lexicon: str | None = None
    min_adoption: int = Field(2, ge=0, le=4)
    expand_lists: bool = True
    max_per_list: int = Field(25, ge=1, le=200)


def _clean_urls(values: list[str], youtube: bool) -> list[str]:
    out = []
    for v in values:
        v = (v or "").strip()
        if not v:
            continue
        if not re.match(r"^https?://", v, re.I):
            v = "https://" + v
        if youtube and not YOUTUBE_RX.match(v):
            raise ValueError(f"Not a YouTube link: {v}")
        out.append(v)
    return list(dict.fromkeys(out))


def _sort_sources(urls: list[str], youtube: list[str], expand_lists: bool, max_per_list: int):
    """1.9.2: a YouTube link in the web box goes to YouTube, playlists/channels are expanded,
    web links in the YouTube box are refused (they would fail at transcription)."""
    for v in youtube:
        kind, _ = LK.classify(v if re.match(r"^https?://", v, re.I) else "https://" + v)
        if kind == "web":
            raise ValueError(f"Not a YouTube link: {v}")
    sorted_ = LK.sort_links(urls + youtube, expand_lists=expand_lists, max_per_list=max_per_list)
    bad_lists = [x for x in sorted_["lists"] if x["error"]]
    if bad_lists and not sorted_["web"] and not sorted_["youtube"]:
        raise ValueError(f"Could not list the videos of {bad_lists[0]['url']}: {bad_lists[0]['error']}")
    if sorted_["n_invalid"]:
        raise ValueError(f"Not a valid link: {sorted_['invalid'][0]}")
    return sorted_["web"], sorted_["youtube"], sorted_["lists"]


def _public(job: dict) -> dict:
    job = dict(job)
    job["id"] = str(job.pop("_id"))
    job.pop("payload", None)
    for k in ("created_at", "finished_at"):
        if isinstance(job.get(k), datetime.datetime):
            job[k] = job[k].isoformat(timespec="seconds")
    return job


async def _own_job(job_id: str, session: dict) -> dict:
    try:
        job = await get_db().pipeline_jobs.find_one({"_id": ObjectId(job_id)})
    except Exception:
        job = None
    if not job:
        raise HTTPException(404, "Pipeline run not found.")
    if job["owner"] != session["username"] and not session.get("is_admin"):
        raise HTTPException(403, "This run belongs to another user.")
    return job


@router.get("/pipeline", response_class=HTMLResponse)
async def pipeline_page(request: Request, session_id: str | None = Cookie(default=None)):
    session = await page_session(session_id)
    if not session:
        response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        response.delete_cookie(key="session_id")
        return response
    caps = capabilities.report()["features"]
    await S.refresh_custom_lexicons(get_db())
    return templates.TemplateResponse(request=request, name="pipeline.html", context={
        "username": session["username"], "is_admin": session["is_admin"], "active_page": "pipeline",
        "caps": caps, "lexicons": list(S.available_lexicons()), "step_labels": P.STEP_LABELS,
        "steps": P.STEPS, "max_items": P.MAX_ITEMS,
    })


@router.post("/api/pipeline/jobs")
async def start_job(body: PipelineIn, session: dict = Depends(require_user)):
    await S.refresh_custom_lexicons(get_db())
    try:
        urls = _clean_urls(body.urls, youtube=False)
        yts = _clean_urls(body.youtube, youtube=True)
        if any(LK.classify(u)[0] == "youtube_list" for u in urls + yts) or any(
                LK.classify(u)[0] != "web" for u in urls):
            urls, yts, _ = await run_in_threadpool(_sort_sources, urls, yts, body.expand_lists, body.max_per_list)
        if body.lexicon and body.lexicon not in S.available_lexicons():
            raise ValueError(f"Unknown lexicon {body.lexicon!r}.")
        opts = body.model_dump(exclude={"texts", "urls", "youtube", "expand_lists", "max_per_list"})
        job_id = await P.create_job(session["username"], [t.model_dump() for t in body.texts], urls, yts, opts)
    except ValueError as e:
        return {"success": False, "error": str(e)}
    logger.info("Pipeline run %s started by %s", job_id, session["username"])
    return {"success": True, "job_id": job_id}


@router.get("/api/pipeline/jobs")
async def list_jobs(session: dict = Depends(require_user)):
    cur = get_db().pipeline_jobs.find({"owner": session["username"]}).sort("created_at", -1)
    jobs = await cur.to_list(length=20)
    return {"success": True, "jobs": [
        {"id": str(j["_id"]), "status": j["status"], "created_at": j["created_at"].isoformat(timespec="seconds"),
         "items": len(j["items"]),
         "verify": len((j.get("result") or {}).get("verify", []))} for j in jobs]}


@router.get("/api/pipeline/jobs/{job_id}")
async def get_job(job_id: str, session: dict = Depends(require_user)):
    return {"success": True, "job": _public(await _own_job(job_id, session))}


@router.get("/api/pipeline/jobs/{job_id}/signals.xlsx")
async def job_workbook(job_id: str, session: dict = Depends(require_user)):
    job = await _own_job(job_id, session)
    opts = job.get("options") or {}
    await S.refresh_custom_lexicons(get_db())
    docs = await P.corpus_docs(job["owner"], job.get("doc_ids") or [], opts.get("final_scope") or "batch")
    if not docs:
        return {"success": False, "error": "This run produced no documents."}
    df = S.corpus_frame(docs)
    lex = S.corpus_lexicon(docs, True, True, opts.get("lexicon") or None)
    result = await run_in_threadpool(S.run_corpus, df, lex, int(opts.get("min_adoption", 2)), True)
    data = await run_in_threadpool(S.corpus_workbook, result, {
        "engine": S.ENGINE_VERSION, "pipeline_run": job_id, "scope": opts.get("final_scope", "batch"),
        "min_adoption": opts.get("min_adoption", 2), "translate_to": opts.get("translate_to", "")})
    return Response(data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="starfarm_pipeline_{job_id}.xlsx"'})


# ------------------------------------------------------------------ 1.9.2: many links from one file
@router.post("/api/pipeline/links/import")
async def import_links(file: UploadFile = File(...), expand_lists: bool = Form(True),
                       max_per_list: int = Form(25), session: dict = Depends(require_user)):
    """Read a CSV/XLSX/TXT/MD/HTML file, return its web and YouTube links (nothing is run yet)."""
    raw = await file.read(LK.MAX_LINK_FILE_BYTES + 1)
    try:
        links = LK.find_links(raw, file.filename or "")
        if not links:
            return {"success": False, "error": "No http(s) link found in this file."}
        res = await run_in_threadpool(LK.sort_links, links, expand_lists, max(1, min(int(max_per_list), 200)))
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:  # unreadable spreadsheet etc.
        return {"success": False, "error": f"Could not read the file: {e}"}
    res["max_items"] = P.MAX_ITEMS
    logger.info("%s imported %d links (%d web, %d YouTube) from %s", session["username"], res["found"],
                len(res["web"]), len(res["youtube"]), file.filename)
    return {"success": True, **res}


@router.get("/api/pipeline/links/example.csv")
async def example_links(session: dict = Depends(require_user)):
    return Response(LK.example_csv(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="starfarm_links_example.csv"'})
