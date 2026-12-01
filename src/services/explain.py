"""Web bridge for word-level explanations (LIME / Kernel SHAP) of the VERIFY models.

Models:
  rules   the AgriSignal rule decision (R1): 1 = a practice reached the VERIFY gate
  tfidf   TF-IDF + logistic regression (S0), research/models/tfidf_verify.joblib, ships with the repo
  hybrid  BGE + rule features (H1), research/models/verify_classifier.joblib + the BGE download
"""
from __future__ import annotations

import threading
import unicodedata
from pathlib import Path

from agrisignal import explain as X
from src.services import signals as S

TFIDF_PATH = Path(__file__).resolve().parents[2] / "research" / "models" / "tfidf_verify.joblib"
MODELS = ("rules", "tfidf", "hybrid")
METHODS = ("lime", "shap")
_cache: dict = {}
_lock = threading.Lock()          # explanations are CPU-heavy: one at a time per process

MODEL_INFO = {
    "rules": {"label": "Rule decision (R1)",
              "about": "1 when the rule engine finds a practice at the VERIFY gate, else 0. "
                       "The explanation shows which words the decision depends on."},
    "tfidf": {"label": "TF-IDF + logistic regression (S0)",
              "about": "Transparent learned baseline trained on the 996 Battambang units (English)."},
    "hybrid": {"label": "Hybrid BGE + rule features (H1)",
               "about": "The 3.5 learned screen. Each perturbed text is re-embedded and re-run through the rules."},
}


def _tfidf_bundle():
    if "tfidf" not in _cache:
        import warnings

        import joblib
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _cache["tfidf"] = joblib.load(TFIDF_PATH)
    return _cache["tfidf"]


def model_status() -> dict:
    out = {"rules": {"available": True}}
    if TFIDF_PATH.exists():
        cv = _tfidf_bundle()["summary"].get("grouped_cv", {})
        out["tfidf"] = {"available": True, "cv": cv}
    else:
        out["tfidf"] = {"available": False,
                        "reason": "research/models/tfidf_verify.joblib missing: "
                                  "uv run python research/train_tfidf_classifier.py"}
    st = S.learned_screen_status()
    out["hybrid"] = ({"available": True, "cv": st.get("cv", {})} if st["available"]
                     else {"available": False, "reason": st["reason"]})
    for k, v in out.items():
        v.update(MODEL_INFO[k])
    return out


def predictor(model: str, lexicon: dict, min_adoption: int):
    if model == "rules":
        return X.rule_predictor(lexicon, min_adoption)
    if model == "tfidf":
        return X.tfidf_predictor(_tfidf_bundle()["pipeline"])
    if model == "hybrid":
        st = S.learned_screen_status()
        if not st["available"]:
            raise ValueError(f"The hybrid model is not available: {st['reason']}.")
        from agrisignal.agri_signal_engine import Embedder
        key = ("emb", st["model_dir"])
        emb = S._learned_cache.get(key)
        if emb is None:
            emb = Embedder(True, log=lambda *a: None, model_name=st["model_dir"])
            if not emb.is_dense:
                raise ValueError(f"Could not load the transformer: {emb.error}")
            S._learned_cache[key] = emb
        return X.hybrid_predictor(S._load_classifier(), emb, lexicon, min_adoption)
    raise ValueError(f"Unknown model {model!r}.")


def explain_text(text: str, model: str = "tfidf", methods=("lime", "shap"), n_samples: int = 600,
                 lexicon: dict | None = None, min_adoption: int = 2, seed: int = 0) -> dict:
    text = unicodedata.normalize("NFC", text or "").strip()
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}.")
    methods = [m for m in methods if m in METHODS] or ["lime"]
    status = model_status()[model]
    if not status["available"]:
        raise ValueError(f"{status['label']} is not available: {status['reason']}.")
    predict = predictor(model, lexicon or {}, min_adoption)
    with _lock:
        res = X.explain(text, predict, methods=methods, n_samples=n_samples, seed=seed)
    lang = S.detect_text_language(text)
    notes = []
    if model == "rules":
        notes.append("The rule decision is 0 or 1, so the words get credit only when removing them "
                     "changes the decision; the adoption cues highlighted by Analyze are the rule's own reasons.")
    if model in ("tfidf", "hybrid") and lang != "en":
        notes.append(f"The text looks {lang!r}; this model was trained on English interviews only, "
                     "so its score and explanation are not validated here.")
    if model == "tfidf":
        known = set(_tfidf_bundle()["pipeline"][0].vocabulary_)
        unk = sum(w not in known for w in res["words"])
        if unk:
            notes.append(f"{unk} of {res['n_words']} words are unknown to the TF-IDF vocabulary "
                         "and cannot change its score.")
    res.update({"model": model, "model_label": status["label"], "model_about": status["about"],
                "cv": status.get("cv", {}), "language": lang, "notes": notes,
                "spans": X.word_spans(text), "text": text, "n_samples": n_samples, "seed": seed})
    return res


def tfidf_global(n: int = 25) -> dict:
    """Global explanation of the linear TF-IDF model: its strongest positive and negative terms."""
    if not TFIDF_PATH.exists():
        return {}
    import numpy as np
    pipe = _tfidf_bundle()["pipeline"]
    names = np.asarray(pipe[0].get_feature_names_out())
    coef = pipe[-1].coef_[0]
    order = np.argsort(coef)
    return {"positive": [[str(names[i]), round(float(coef[i]), 3)] for i in order[::-1][:n]],
            "negative": [[str(names[i]), round(float(coef[i]), 3)] for i in order[:n]]}


def lexicon_for(name: str | None) -> dict:
    return S.load_named_lexicon(name)
