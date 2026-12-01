"""Report which optional features are usable in this installation.

Shown on the dashboard so a user immediately sees why a button is disabled and
which `uv sync --extra ...` command enables it.
"""
from __future__ import annotations

import importlib.util
import os
import shutil


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def report() -> dict:
    from src.core.appconfig import get_config
    from src.services import llm, ner
    from src.services import transcribe

    cfg = get_config()
    feats = {
        "agrisignal": {"label": "AgriSignal adoption & evidence engine", "ok": _has("agrisignal"),
                       "hint": "core feature"},
        "embeddings": {"label": "Transformer embeddings (ONNX, torch-free)",
                       "ok": _has("onnxruntime") and _has("tokenizers"),
                       "hint": "uv sync --inexact --extra embeddings"},
        "ner": {"label": "GLiNER2 entity & relation extraction", "ok": ner.is_available(),
                "hint": "uv sync --inexact --extra ner"},
        "llm": {"label": "LLM features (DSPy)", "ok": llm.is_installed(),
                "hint": "uv sync --inexact --extra llm; set CONDUCTOR_API_BASE",
                "detail": llm.api_base()
                          + (f"  (key {llm.masked_key()})" if llm.api_key() else "  (no key)")
                          + (f"  +{len(llm.providers()) - 1} fallback"
                             if len(llm.providers()) > 1 else "")},
        "translate": {"label": "Translation (TranslateGemma)", "ok": _has("chonkie"),
                      "hint": "uv sync --inexact --extra translate; set TRANSLATE_API_BASE",
                      "detail": os.getenv("TRANSLATE_API_BASE", "")},
        "transcribe": {"label": "YouTube transcription (Whisper)",
                       "ok": transcribe.is_available() and shutil.which("ffmpeg") is not None,
                       "hint": "uv sync --inexact --extra transcribe; install ffmpeg"},
    }
    return {"env": cfg.env, "storage": cfg.storage, "features": feats}
