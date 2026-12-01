"""FastAPI dependencies for authentication and authorisation.

``require_user`` / ``require_admin`` are for JSON endpoints (raise 401/403).
Page routes keep their redirect-to-login behaviour through ``page_session``.
"""
from __future__ import annotations

from bson import ObjectId
from fastapi import Cookie, HTTPException, status

from src.core.auth import get_session
from src.core.database import get_db


async def require_user(session_id: str | None = Cookie(default=None)) -> dict:
    session = await get_session(session_id) if session_id else None
    if not session:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
    return session


async def require_admin(session_id: str | None = Cookie(default=None)) -> dict:
    session = await require_user(session_id)
    if not session.get("is_admin"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin only")
    return session


async def page_session(session_id: str | None) -> dict | None:
    """Session for an HTML page, or None (caller redirects to the login page)."""
    return await get_session(session_id) if session_id else None


def parse_object_id(doc_id: str) -> ObjectId:
    try:
        return ObjectId(doc_id)
    except Exception:
        raise HTTPException(status_code=404, detail="Document not found.")


def can_edit(doc: dict, session: dict) -> bool:
    """Space documents are edited by their author; admins may moderate any document."""
    return doc.get("author") == session.get("username") or bool(session.get("is_admin"))


async def load_space_doc(doc_id: str, session: dict, *, for_edit: bool) -> dict:
    """Fetch a Space document; with ``for_edit`` also enforce author-or-admin."""
    doc = await get_db().spaces_documents.find_one({"_id": parse_object_id(doc_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    if for_edit and not can_edit(doc, session):
        raise HTTPException(status_code=403,
                            detail="Only the document's author (or an admin) can change it.")
    return doc
