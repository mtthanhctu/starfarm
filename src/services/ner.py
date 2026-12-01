"""GLiNER2 named-entity recognition (optional ``ner`` extra: torch + gliner2).

The module imports without torch/gliner2 installed; ``is_available()`` reports
whether NER can run, and every entry point raises ``NERUnavailable`` with an
install hint instead of crashing the whole application at import time.
"""
import importlib.util
import logging
import threading

logger = logging.getLogger("starfarm.ner")

# Module-level singleton
_model = None
_model_name: str | None = None
_lock = threading.RLock()       # model calls run in a worker thread (see routes)
_patched = False

DEFAULT_MODEL_ID = "gliner2-multi-v1"
AVAILABLE_MODELS = {
    "gliner2-multi-v1": {
        "repo_id": "fastino/gliner2-multi-v1",
        "name": "GLiNER2 Multilingual (fastino/gliner2-multi-v1)"
    },
    "gliner2-base-v1": {
        "repo_id": "fastino/gliner2-base-v1",
        "name": "GLiNER2 Base English (fastino/gliner2-base-v1)"
    }
}

INSTALL_HINT = ("NER is not installed. Install the optional extra with "
                "`uv sync --inexact --extra ner` (or `make install-full`) and restart.")


class NERUnavailable(RuntimeError):
    pass


def is_available() -> bool:
    return (importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("gliner2") is not None)


def current_model_name() -> str | None:
    return _model_name


def _install_progress_patch() -> None:
    """Wrap GLiNER2's DataLoader in a tqdm bar (logging only). Applied once, lazily."""
    global _patched
    if _patched:
        return
    try:
        import gliner2.inference.engine as engine
        from torch.utils.data import DataLoader as OrigDataLoader
        from tqdm import tqdm

        class TqdmDataLoader(OrigDataLoader):
            def __iter__(self):
                if len(self) > 1:
                    return iter(tqdm(super().__iter__(), total=len(self),
                                     desc="Extracting NER batches", leave=False))
                return super().__iter__()

        engine.DataLoader = TqdmDataLoader
    except Exception as e:  # progress bars are cosmetic
        logger.debug("GLiNER2 progress patch not applied: %s", e)
    _patched = True


def load_model(model_id: str = DEFAULT_MODEL_ID):
    """Load the GLiNER2 model into memory. Unloads previous model if model_id changes."""
    global _model, _model_name
    if not is_available():
        raise NERUnavailable(INSTALL_HINT)
    with _lock:
        if _model is not None and _model_name == model_id:
            logger.info(f"NER model {model_id} already loaded, skipping.")
            return

        import torch
        from gliner2 import GLiNER2
        from src.core.utils import get_device
        _install_progress_patch()

        if _model is not None:
            logger.info(f"Unloading previous NER model: {_model_name}")
            _model = None
            _model_name = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()

        device = get_device()
        device_type = device.type if hasattr(device, "type") else str(device)
        # fp16 on accelerators; full precision on CPU (fp16 is slow there)
        quantize = device_type in ("cuda", "mps")
        compile_model = False

        repo_id = AVAILABLE_MODELS.get(model_id, AVAILABLE_MODELS[DEFAULT_MODEL_ID])["repo_id"]
        logger.info(f"Loading GLiNER2 model '{repo_id}' on {device_type} "
                    f"(quantize={quantize}, compile={compile_model})...")
        _model = GLiNER2.from_pretrained(
            repo_id,
            map_location=device,
            quantize=quantize,
            compile=compile_model
        )
        _model_name = model_id
        logger.info(f"GLiNER2 model '{model_id}' loaded successfully.")


def get_model(model_id: str = DEFAULT_MODEL_ID):
    """Return the loaded model singleton, loading/switching if necessary."""
    with _lock:
        if _model is None or _model_name != model_id:
            load_model(model_id)
        return _model


def extract_entities(text: str, labels: list[str] | dict[str, str],
                     model_id: str = DEFAULT_MODEL_ID) -> dict:
    """
    Run NER extraction on the given text with the specified labels.
    Uses extract_entities_long to support long document extraction.
    Returns the result dict from GLiNER2 with global spans and confidence scores.

    Blocking (CPU/GPU bound): call it through ``run_in_threadpool`` from async code.
    """
    with _lock:
        model = get_model(model_id)
        return model.extract_entities_long(
            text,
            labels,
            chunk_size=512,
            chunk_overlap=96,
            include_spans=True,
            include_confidence=True
        )


def extract_with_schema(text: str, entity_labels: list[str], relations: dict[str, str],
                        model_id: str = DEFAULT_MODEL_ID) -> dict:
    """GLiNER2 joint entity + relation extraction (blocking; use a threadpool)."""
    with _lock:
        model = get_model(model_id)
        schema = model.create_schema()
        schema.entities(entity_labels)
        schema.relations(relations)
        return model.extract(text, schema)
