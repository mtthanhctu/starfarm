import logging
import datetime
from bson import ObjectId
from fastapi import APIRouter, Cookie, Request, HTTPException, Query, status
from fastapi.responses import RedirectResponse, HTMLResponse
from src.core.database import get_db
from src.core.auth import get_session
from src.core.utils import build_highlighted_html
from src.core.templates import templates

logger = logging.getLogger("starfarm.routes.spaces")

import difflib
import re

from starlette.concurrency import run_in_threadpool

from src.core.config import get_predicates
from src.core.deps import can_edit
from src.services.llm import LLMConnectionError, clean_dspy_output, log_dspy_prompt, run_predictor  # noqa: F401


def is_similar_triple(t1: tuple, t2: tuple, threshold: float = 0.75) -> bool:
    """
    Check if two triples (s1, p1, o1) and (s2, p2, o2) are semantically similar.
    Uses difflib SequenceMatcher fuzzy similarity and substring containment checks.
    """
    s1, p1, o1 = t1
    s2, p2, o2 = t2

    def str_sim(a: str, b: str) -> float:
        if a == b:
            return 1.0
        if not a or not b:
            return 0.0
        if (len(a) >= 3 and a in b) or (len(b) >= 3 and b in a):
            return 0.95
        return difflib.SequenceMatcher(None, a, b).ratio()

    # Predicate check: exact, slug, or similarity
    p1_slug = p1.replace(" ", "_")
    p2_slug = p2.replace(" ", "_")
    pred_match = (p1 == p2) or (p1_slug == p2_slug) or (str_sim(p1, p2) >= 0.7)
    if not pred_match:
        return False

    # Fixed: the original function stopped here and implicitly returned None,
    # so "already in table" was never detected.
    return str_sim(s1, s2) >= threshold and str_sim(o1, o2) >= threshold


async def _edit_guard(db, doc_id: str, session: dict):
    """(doc, None) when the user may change the document, else (None, error_dict)."""
    try:
        doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
    except Exception:
        return None, {"success": False, "error": "Invalid document ID."}
    if not doc:
        return None, {"success": False, "error": "Document not found."}
    if not can_edit(doc, session):
        return None, {"success": False,
                      "error": "Only the document's author (or an admin) can change this document."}
    return doc, None


router = APIRouter()

@router.post("/spaces/save")
async def save_to_spaces(
    request: Request,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    try:
        data = await request.json()
        title = data.get("title", "").strip()
        text = data.get("text", "").strip()
        entities = data.get("entities", {})
        labels = data.get("labels", [])
        model = data.get("model", "gliner2-multi-v1")
        
        if not title:
            return {"success": False, "error": "Title is required."}
        if not text:
            return {"success": False, "error": "Text is required."}
            
        db = get_db()
        doc = {
            "title": title,
            "text": text,
            "entities": entities,
            "labels": labels,
            "model": model,
            "author": session["username"],
            "created_at": datetime.datetime.now(datetime.timezone.utc)
        }
        await db.spaces_documents.insert_one(doc)
        logger.info(f"Document '{title}' saved to Spaces by user '{session['username']}'.")
        return {"success": True, "message": "Document saved successfully to Spaces."}
    except Exception as e:
        logger.error(f"Failed to save document to Spaces: {e}")
        return {"success": False, "error": f"Failed to save document: {str(e)}"}


@router.get("/spaces", response_class=HTMLResponse)
async def spaces_list_page(
    request: Request,
    q: str | None = None,
    session_id: str | None = Cookie(default=None),
    success: str | None = None,
    error: str | None = None
):
    if not session_id:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    session = await get_session(session_id)
    if not session:
        response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        response.delete_cookie(key="session_id")
        return response

    username = session["username"]
    db = get_db()
    
    # Query documents
    query = {}
    if q:
        # Search by title or text case-insensitive
        query = {
            "$or": [
                {"title": {"$regex": re.escape(q), "$options": "i"}},
                {"text": {"$regex": re.escape(q), "$options": "i"}}
            ]
        }
    
    cursor = db.spaces_documents.find(query).sort("created_at", -1)
    documents = await cursor.to_list(length=200)
    
    return templates.TemplateResponse(
        request=request,
        name="spaces.html",
        context={
            "username": username,
            "is_admin": session["is_admin"],
            "documents": documents,
            "q": q or "",
            "success": success,
            "error": error,
            "active_page": "spaces"
        }
    )


@router.get("/spaces/{doc_id}", response_class=HTMLResponse)
async def space_document_detail(
    request: Request,
    doc_id: str,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    session = await get_session(session_id)
    if not session:
        response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        response.delete_cookie(key="session_id")
        return response

    username = session["username"]
    db = get_db()
    
    try:
        doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
    except Exception:
        return RedirectResponse(url="/spaces?error=Invalid document ID.", status_code=status.HTTP_303_SEE_OTHER)
        
    if not doc:
        return RedirectResponse(url="/spaces?error=Document not found.", status_code=status.HTTP_303_SEE_OTHER)
        
    # Render highlighted HTML using existing build_highlighted_html logic
    labels = doc.get("labels", [])
    entities = doc.get("entities", {})
    text = doc.get("text", "")
    
    highlighted_html = build_highlighted_html(text, entities, labels)
    
    predicates = await get_predicates(db)
    
    return templates.TemplateResponse(
        request=request,
        name="space_detail.html",
        context={
            "username": username,
            "is_admin": session["is_admin"],
            "doc": doc,
            "highlighted_html": highlighted_html,
            "predicates": predicates,
            "active_page": "spaces"
        }
    )


@router.post("/spaces/{doc_id}/delete")
async def delete_space_document(
    doc_id: str,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    session = await get_session(session_id)
    if not session:
        response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        response.delete_cookie(key="session_id")
        return response

    username = session["username"]
    db = get_db()
    
    try:
        doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
    except Exception:
        return RedirectResponse(url="/spaces?error=Invalid document ID.", status_code=status.HTTP_303_SEE_OTHER)
        
    if not doc:
        return RedirectResponse(url="/spaces?error=Document not found.", status_code=status.HTTP_303_SEE_OTHER)
        
    # Authorization check: author, or an admin moderating
    if not can_edit(doc, session):
        return RedirectResponse(url=f"/spaces?error=You do not have permission to delete this document.", status_code=status.HTTP_303_SEE_OTHER)
        
    try:
        await db.spaces_documents.delete_one({"_id": ObjectId(doc_id)})
        logger.info(f"Document '{doc.get('title')}' (ID: {doc_id}) deleted by author '{username}'.")
        return RedirectResponse(url=f"/spaces?success=Document '{doc.get('title')}' deleted successfully.", status_code=status.HTTP_303_SEE_OTHER)
    except Exception as e:
        logger.error(f"Failed to delete document {doc_id}: {e}")
        return RedirectResponse(url=f"/spaces?error=Failed to delete document: {str(e)}", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/spaces/{doc_id}/relations/add")
async def add_relation(
    doc_id: str,
    request: Request,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    _doc, _denied = await _edit_guard(db, doc_id, session)
    if _denied:
        return _denied
    try:
        data = await request.json()
        subject = data.get("subject", "").strip()
        predicate = data.get("predicate", "").strip()
        obj = data.get("object", "").strip()

        if not subject or not predicate or not obj:
            return {"success": False, "error": "Subject, predicate, and object are required."}

        # Add to document relations array
        res = await db.spaces_documents.update_one(
            {"_id": ObjectId(doc_id)},
            {"$push": {"relations": {"subject": subject, "predicate": predicate, "object": obj}}}
        )
        if res.matched_count == 0:
            return {"success": False, "error": "Document not found."}

        logger.info(f"Relation ({subject} - {predicate} - {obj}) added to document {doc_id} by user {session['username']}")
        return {"success": True}
    except Exception as e:
        logger.error(f"Failed to add relation to doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}


@router.post("/spaces/{doc_id}/relations/delete")
async def delete_relation(
    doc_id: str,
    request: Request,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    _doc, _denied = await _edit_guard(db, doc_id, session)
    if _denied:
        return _denied
    try:
        data = await request.json()
        subject = data.get("subject", "").strip()
        predicate = data.get("predicate", "").strip()
        obj = data.get("object", "").strip()

        # Remove from document relations array
        res = await db.spaces_documents.update_one(
            {"_id": ObjectId(doc_id)},
            {"$pull": {"relations": {"subject": subject, "predicate": predicate, "object": obj}}}
        )
        if res.matched_count == 0:
            return {"success": False, "error": "Document not found."}

        logger.info(f"Relation ({subject} - {predicate} - {obj}) deleted from document {doc_id} by user {session['username']}")
        return {"success": True}
    except Exception as e:
        logger.error(f"Failed to delete relation from doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}


@router.post("/spaces/{doc_id}/relations/delete-all")
async def delete_all_relations(
    doc_id: str,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    _doc, _denied = await _edit_guard(db, doc_id, session)
    if _denied:
        return _denied
    try:
        res = await db.spaces_documents.update_one(
            {"_id": ObjectId(doc_id)},
            {"$set": {"relations": []}}
        )
        if res.matched_count == 0:
            return {"success": False, "error": "Document not found."}

        logger.info(f"All relations cleared from document {doc_id} by user {session['username']}")
        return {"success": True}
    except Exception as e:
        logger.error(f"Failed to delete all relations from doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}


@router.post("/spaces/{doc_id}/relations/auto-extract")
async def auto_extract_relations(
    doc_id: str,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    _doc, _denied = await _edit_guard(db, doc_id, session)
    if _denied:
        return _denied
    try:
        doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
        if not doc:
            return {"success": False, "error": "Document not found."}

        # Get active language for descriptions
        user = await db.users.find_one({"username": session["username"]})
        user_settings = user.get("settings", {}) if user else {}
        lang = user_settings.get("language", "en")

        predicates = await get_predicates(db)

        labels = doc.get("labels", [])
        text = doc.get("text", "")
        model_id = doc.get("model", "gliner2-multi-v1")

        if not labels or not text:
            return {"success": True, "relations": []}

        # Build relations dictionary for GLiNER2
        relations_map = {}
        for pred in predicates:
            desc = pred.get(f"desc_{lang}") or pred.get("desc_en") or pred.get("desc_vi") or f"{pred.get('label_vi')} / {pred.get('label_en')}"
            relations_map[pred["name"]] = desc

        from src.services.ner import NERUnavailable, extract_with_schema
        try:
            results = await run_in_threadpool(extract_with_schema, text, labels, relations_map, model_id)
        except NERUnavailable as e:
            return {"success": False, "error": str(e)}
        relation_extraction = results.get("relation_extraction", {})

        extracted_relations = []
        for rel_name, triples in relation_extraction.items():
            # Match relation key with its label corresponding to active language
            pred_obj = next((p for p in predicates if p["name"] == rel_name), None)
            if pred_obj:
                pred_label = pred_obj.get(f"label_{lang}") or pred_obj.get("label_vi") or pred_obj.get("label_en") or rel_name
            else:
                pred_label = rel_name
            for s, o in triples:
                extracted_relations.append({
                    "subject": s.strip(),
                    "predicate": pred_label,
                    "object": o.strip()
                })

        # Save to DB, avoiding duplicate relations
        existing_relations = doc.get("relations", [])
        existing_set = {(r["subject"], r["predicate"], r["object"]) for r in existing_relations}

        new_to_add = []
        for r in extracted_relations:
            triple_tuple = (r["subject"], r["predicate"], r["object"])
            if triple_tuple not in existing_set:
                new_to_add.append(r)
                existing_set.add(triple_tuple)

        if new_to_add:
            await db.spaces_documents.update_one(
                {"_id": ObjectId(doc_id)},
                {"$push": {"relations": {"$each": new_to_add}}}
            )

        logger.info(f"GLiNER2 auto-extracted {len(new_to_add)} new relations for doc {doc_id}")
        
        # Return complete updated relations list
        updated_doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
        return {"success": True, "relations": updated_doc.get("relations", [])}
    except Exception as e:
        logger.error(f"Failed to auto-extract relations for doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}


@router.post("/spaces/{doc_id}/relations/suggest")
async def suggest_relations(
    doc_id: str,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    try:
        doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
        if not doc:
            return {"success": False, "error": "Document not found."}

        # Get active language for descriptions
        user = await db.users.find_one({"username": session["username"]})
        user_settings = user.get("settings", {}) if user else {}
        lang = user_settings.get("language", "en")

        predicates = await get_predicates(db)

        # Use predicate label based on user active language
        pred_labels = [p.get(f"label_{lang}") or p.get("label_vi") or p.get("label_en") for p in predicates]

        import dspy
        
        class GenerateKGRelations(dspy.Signature):
            """
            Extract relationship triples (Subject - Predicate - Object) from the document text based on the allowed predicates list.
            Format output as: Subject | Predicate | Object (one triple per line).
            Only extract relationships that are explicitly mentioned in the text.
            Do not include headers, numbering, bullets, or extra text. Output only the triples.
            """
            text = dspy.InputField(desc="The document text to analyze")
            predicates = dspy.InputField(desc="Comma-separated allowed relationship predicates list")
            relations = dspy.OutputField(desc="Suggested triples in the format 'Subject | Predicate | Object', one per line")

        # Configure DSPy LM
        from src.services.llm import get_dspy_lm
        lm = await get_dspy_lm()
        predictor = dspy.ChainOfThought(GenerateKGRelations)
        log_dspy_prompt(GenerateKGRelations, {"text": doc.get("text", ""), "predicates": ", ".join(pred_labels)}, "Generate KG Relations")
        result = await run_predictor(lm, predictor, text=doc.get("text", ""),
                predicates=", ".join(pred_labels)
            )

        existing_relations = doc.get("relations", [])
        existing_triples = []
        for r in existing_relations:
            s_c = (r.get("subject") or "").lower().strip()
            p_c = (r.get("predicate") or "").lower().strip()
            o_c = (r.get("object") or "").lower().strip()
            if s_c and p_c and o_c:
                existing_triples.append((s_c, p_c, o_c))

        registered_set = set()
        for p in predicates:
            if p.get("name"): registered_set.add(p["name"].lower().replace(" ", "_"))
            if p.get("label_en"): registered_set.add(p["label_en"].lower().strip())
            if p.get("label_vi"): registered_set.add(p["label_vi"].lower().strip())

        relations_text = result.relations
        suggestions = []
        if relations_text:
            for line in relations_text.split("\n"):
                line = line.strip()
                if not line or "|" not in line:
                    continue
                parts = line.split("|")
                if len(parts) >= 3:
                    sub = parts[0].strip()
                    pred = parts[1].strip()
                    obj = parts[2].strip()
                    
                    import re
                    sub = re.sub(r'^\d+[\.\)\-\s]+', '', sub).strip()
                    pred = re.sub(r'^\d+[\.\)\-\s]+', '', pred).strip()
                    obj = re.sub(r'^\d+[\.\)\-\s]+', '', obj).strip()
                    
                    if not sub or not pred or not obj:
                        continue

                    sub_clean = sub.lower().strip()
                    pred_clean = pred.lower().strip()
                    obj_clean = obj.lower().strip()
                    target_t = (sub_clean, pred_clean, obj_clean)

                    pred_slug = pred_clean.replace(" ", "_")
                    in_settings = (pred_clean in registered_set) or (pred_slug in registered_set)
                    already_exists = any(is_similar_triple(target_t, ex_t, threshold=0.75) for ex_t in existing_triples)

                    # Prevent duplicate suggestions in output
                    if not any(s["subject"] == sub and s["predicate"] == pred and s["object"] == obj for s in suggestions):
                        suggestions.append({
                            "subject": sub,
                            "predicate": pred,
                            "object": obj,
                            "in_settings": in_settings,
                            "already_exists": already_exists
                        })

        logger.info(f"AI suggested {len(suggestions)} relations for doc {doc_id} using model '{lm.model}'")
        return {"success": True, "suggestions": suggestions}
    except LLMConnectionError as e:
        logger.error(f"Failed to suggest relations for doc {doc_id}: LLM connection error: {e}")
        return {"success": False, "error": f"LLM connection error: {e}"}
    except Exception as e:
        logger.error(f"Failed to suggest relations for doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}


@router.post("/spaces/{doc_id}/prai/extract-gliner")
async def extract_prai_gliner(
    doc_id: str,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    _doc, _denied = await _edit_guard(db, doc_id, session)
    if _denied:
        return _denied
    try:
        doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
        if not doc:
            return {"success": False, "error": "Document not found."}

        text = doc.get("text", "")
        model_id = doc.get("model", "gliner2-multi-v1")
        if not text:
            return {"success": False, "error": "Document contains no text."}

        from src.services.ner import NERUnavailable
        from src.services.prai import prai_gliner
        try:
            prai_results = await run_in_threadpool(prai_gliner, text, model_id)
        except NERUnavailable as e:
            return {"success": False, "error": str(e)}

        await db.spaces_documents.update_one(
            {"_id": ObjectId(doc_id)},
            {"$set": {"prai.gliner": prai_results}}
        )

        logger.info(f"GLiNER2 extracted PRAI items for document {doc_id}")
        return {"success": True, "prai_gliner": prai_results}
    except Exception as e:
        logger.error(f"GLiNER2 PRAI extraction failed for doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}


@router.post("/spaces/{doc_id}/prai/extract-ai")
async def extract_prai_ai(
    doc_id: str,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    _doc, _denied = await _edit_guard(db, doc_id, session)
    if _denied:
        return _denied
    try:
        doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
        if not doc:
            return {"success": False, "error": "Document not found."}

        text = doc.get("text", "")
        if not text:
            return {"success": False, "error": "Document contains no text."}

        from src.services.prai import prai_llm
        prai_ai = await prai_llm(text)

        await db.spaces_documents.update_one(
            {"_id": ObjectId(doc_id)},
            {"$set": {"prai.ai": prai_ai}}
        )

        logger.info(f"AI (DSPy) extracted PRAI items for document {doc_id}")
        return {"success": True, "prai_ai": prai_ai}
    except LLMConnectionError as e:
        logger.error(f"AI PRAI extraction failed for doc {doc_id}: LLM connection error: {e}")
        return {"success": False, "error": f"LLM connection error: {e}"}
    except Exception as e:
        logger.error(f"AI PRAI extraction failed for doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}


@router.post("/spaces/{doc_id}/prai/clear")
async def clear_prai(
    doc_id: str,
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    _doc, _denied = await _edit_guard(db, doc_id, session)
    if _denied:
        return _denied
    try:
        await db.spaces_documents.update_one(
            {"_id": ObjectId(doc_id)},
            {"$unset": {"prai": ""}}
        )
        logger.info(f"PRAI extractions cleared for document {doc_id}")
        return {"success": True}
    except Exception as e:
        logger.error(f"Failed to clear PRAI for doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}


from src.core.utils import detect_text_language  # noqa: E402  (moved to core.utils)


@router.post("/spaces/{doc_id}/prai/synthesize-sentences")
async def synthesize_prai_sentences(
    doc_id: str,
    lang: str | None = Query(default=None),
    session_id: str | None = Cookie(default=None)
):
    if not session_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")

    db = get_db()
    _doc, _denied = await _edit_guard(db, doc_id, session)
    if _denied:
        return _denied
    try:
        doc = await db.spaces_documents.find_one({"_id": ObjectId(doc_id)})
        if not doc:
            return {"success": False, "error": "Document not found."}

        text = doc.get("text", "")
        if not text:
            return {"success": False, "error": "Document contains no text."}

        # Auto-detect language if not explicitly passed
        if not lang or lang.strip().lower() not in ["vi", "en"]:
            lang = detect_text_language(text)

        relations = doc.get("relations", [])
        prai_data = doc.get("prai", {})

        import dspy
        from src.services.llm import get_dspy_lm

        lang_code = lang.lower().strip()
        if lang_code == "en":
            class SynthesizePRAISentencesEN(dspy.Signature):
                """
                Synthesize structured agricultural PRAI narrative sentences in English based ONLY on the provided document text, extracted PRAI entities {Problem, Practice, Actor, Impact}, and Knowledge Graph triples.
                
                CRITICAL REQUIREMENTS:
                1. GRAMMAR & FLUENCY RULE: Write natural, grammatically correct English sentences. NEVER repeat consecutive action verbs like "applied applying" or "applied spraying"! Use proper phrasing such as "applied [Practice]", "used [Practice]", or "adopted [Practice]".
                2. SEMANTIC LOGIC & CAUSE-EFFECT RULE: Practices (R) are applied to CONTROL, MITIGATE, or PREVENT Problems (P) and Negative Damage/Impact (I). NEVER output absurd logic such as "applied practice X to reduce grain quality"! If Impact (I) is negative (e.g. "grain quality reduction", "reduce grain quality"), phrase it as "to prevent [Impact]", "to mitigate [Impact]", or "to avoid [Impact]".
                3. STRICT FAITHFULNESS & GROUNDING: Rely ONLY on facts, entities, locations, and organizations present in the provided input text. NEVER introduce or hallucinate outside location names, province names, actors, or organizations!
                4. Output strictly 1 structured line per distinct Problem/Situation using the exact format:
                   Actor: <A> | Problem: <P> | Practice: <R> | Impact: <I> | Sentence: <Sentence text>
                5. VERBATIM RULE: The exact words specified in <A>, <P>, <R>, <I> MUST appear verbatim inside <Sentence text> so they can be highlighted accurately.
                
                Example output format:
                Actor: Farmers | Problem: Rice blast disease | Practice: Trichoderma bio-preparations | Impact: Grain quality reduction | Sentence: To control rice blast disease, farmers applied Trichoderma bio-preparations to prevent grain quality reduction.
                """
                text = dspy.InputField(desc="Document text context")
                prai_entities = dspy.InputField(desc="Extracted PRAI entities (P, R, A, I)")
                kg_relations = dspy.InputField(desc="Knowledge Graph triples (Subject | Predicate | Object)")
                sentences = dspy.OutputField(desc="Synthesized English PRAI narrative lines connecting A, P, R, I")

            SigClass = SynthesizePRAISentencesEN
        else:
            class SynthesizePRAISentencesVI(dspy.Signature):
                """
                Synthesize structured agricultural PRAI narrative sentences in Vietnamese based ONLY on the provided document text, extracted PRAI entities {Problem, Practice, Actor, Impact}, and Knowledge Graph triples.
                
                YÊU CẦU BẮT BUỘC & CHẶT CHẼ:
                1. QUY TẮC NGỮ PHÁP & TRÔI CHẢY: Câu văn chuẩn ngữ pháp tiếng Việt, diễn đạt tự nhiên. TUYỆT ĐỐI KHÔNG lặp động từ vụng về như "áp dụng áp dụng", "áp dụng phun chế phẩm"! Dùng các từ nối tự nhiên như "áp dụng [Practice]", "sử dụng [Practice]", hoặc "triển khai [Practice]".
                2. QUY TẮC LOGIC NGỮ NGHĨA & NGUYÊN NHÂN - KẾT QUẢ (SEMANTIC LOGIC & CAUSE-EFFECT):
                   - Biện pháp/Kỹ thuật (Practice) được áp dụng là để KHẮC PHỤC / HẠN CHẾ / NGĂN NGỪA Vấn đề (Problem) và Tác hại (Impact).
                   - TUYỆT ĐỐI KHÔNG viết các câu ngớ ngẩn vô lý như "áp dụng giải pháp A nhằm giảm chất lượng hạt gạo" hoặc "phun thuốc nhằm gây thiệt hại"!
                   - Nếu Impact là tác hại/hậu quả tiêu cực (ví dụ: "giảm chất lượng hạt gạo", "thất thu năng suất"), câu BẮT BUỘC phải diễn đạt là "nhằm HẠN CHẾ / NGĂN NGỪA / KHẮC PHỤC [Impact]" (ví dụ: "...nhằm hạn chế giảm chất lượng hạt gạo").
                   - Nếu Impact là kết quả tích cực (ví dụ: "tăng năng suất"), câu diễn đạt là "...giúp / nhằm [Impact]".
                3. QUY TẮC TRÁNH ẢO GIÁC (ANTI-HALLUCINATION): TUYỆT ĐỐI CHỈ sử dụng thông tin, tác nhân, địa danh, tỉnh thành có sẵn trong văn bản bài viết. KHÔNG BAO GIỜ tự bịa thêm tên tỉnh thành hoặc tổ chức không có trong bài!
                4. Xuất chính xác 1 dòng cấu trúc cho MỖI Vấn đề (Problem) theo đúng định dạng:
                   Actor: <A> | Problem: <P> | Practice: <R> | Impact: <I> | Sentence: <Nội dung câu kịch bản>
                5. QUY TẮC NGUYÊN VÊN: Các từ/cụm từ chính xác được ghi ở <A>, <P>, <R>, <I> BẮT BUỘC phải xuất hiện nguyên văn (verbatim) trong <Nội dung câu kịch bản> để hệ thống tô màu chính xác cả 4 yếu tố.
                
                Example output format:
                Actor: Nông dân | Problem: Bệnh đạo ôn | Practice: Chế phẩm sinh học Trichoderma | Impact: Giảm chất lượng hạt gạo | Sentence: Để khắc phục bệnh đạo ôn, nông dân áp dụng chế phẩm sinh học Trichoderma nhằm hạn chế giảm chất lượng hạt gạo.
                """
                text = dspy.InputField(desc="Document text context")
                prai_entities = dspy.InputField(desc="Extracted PRAI entities (P, R, A, I)")
                kg_relations = dspy.InputField(desc="Knowledge Graph triples (Subject | Predicate | Object)")
                sentences = dspy.OutputField(desc="Synthesized Vietnamese PRAI narrative lines connecting A, P, R, I")

            SigClass = SynthesizePRAISentencesVI

        # Format inputs for LLM
        kg_formatted = "\n".join([f"{r.get('subject')} | {r.get('predicate')} | {r.get('object')}" for r in relations]) if relations else "None"
        
        gliner_prai = prai_data.get("gliner", {})
        ai_prai = prai_data.get("ai", {})
        
        prai_summary = []
        for k in ["Problem", "Practice", "Actor", "Impact"]:
            g_items = [i.get("text") if isinstance(i, dict) else i for i in gliner_prai.get(k, [])]
            a_items = ai_prai.get(k, [])
            combined = list(dict.fromkeys([x for x in (g_items + a_items) if x]))
            if combined:
                prai_summary.append(f"{k}s: {', '.join(combined)}")
        
        prai_input_str = "\n".join(prai_summary) if prai_summary else "None"

        lm = await get_dspy_lm()
        predictor = dspy.ChainOfThought(SigClass)
        log_dspy_prompt(SigClass, {
                "text": text,
                "prai_entities": prai_input_str,
                "kg_relations": kg_formatted
            }, f"Synthesize Sentences ({lang_code})")
        res = await run_predictor(lm, predictor, text=text,
                prai_entities=prai_input_str,
                kg_relations=kg_formatted)

        logger.info(f"=== [DSPy Raw Output - Synthesize Sentences ({lang_code})] ===\n{getattr(res, 'sentences', '')}\n=========================================================")

        output_text = clean_dspy_output(res.sentences or "")
        parsed_sentences = []
        
        if output_text:
            import re
            lines = output_text.split("\n")
            for line in lines:
                line = clean_dspy_output(line.strip())
                if not line or ("completed" in line.lower() and len(line) < 25):
                    continue
                
                if "|" in line and "Sentence:" in line:
                    parts = line.split("|")
                    item = {"actor": "", "problem": "", "practice": "", "impact": "", "sentence": "", "lang": lang_code}
                    for p in parts:
                        if ":" in p:
                            k, v = p.split(":", 1)
                            k = k.strip().lower()
                            v = clean_dspy_output(v.strip())
                            if "actor" in k: item["actor"] = v
                            elif "problem" in k: item["problem"] = v
                            elif "practice" in k: item["practice"] = v
                            elif "impact" in k: item["impact"] = v
                            elif "sentence" in k: item["sentence"] = v
                    if item["sentence"]:
                        item["sentence"] = clean_dspy_output(item["sentence"])
                        parsed_sentences.append(item)
                else:
                    clean_line = re.sub(r'^\d+[\.\)\-\s]+', '', line).strip()
                    clean_line = clean_dspy_output(clean_line)
                    if clean_line and len(clean_line) > 10 and not clean_line.lower().startswith("completed"):
                        parsed_sentences.append({"sentence": clean_line, "lang": lang_code})

        await db.spaces_documents.update_one(
            {"_id": ObjectId(doc_id)},
            {"$set": {"prai.sentences": parsed_sentences}}
        )

        logger.info(f"Synthesized {len(parsed_sentences)} PRAI narrative sentences ({lang_code}) for doc {doc_id}")
        return {"success": True, "sentences": parsed_sentences}
    except LLMConnectionError as e:
        logger.error(f"Failed to synthesize PRAI sentences for doc {doc_id}: LLM connection error: {e}")
        return {"success": False, "error": f"LLM connection error: {e}"}
    except Exception as e:
        logger.error(f"Failed to synthesize PRAI sentences for doc {doc_id}: {e}")
        return {"success": False, "error": str(e)}
