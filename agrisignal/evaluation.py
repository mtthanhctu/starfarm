"""Strict document-level Gold evaluation for the current corpus and frozen run."""
from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def _text(value: object) -> str:
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFC", str(value)).strip()


def _hash(value: object) -> str:
    return hashlib.sha256(_text(value).encode("utf-8")).hexdigest()


def gold_template(corpus: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """One row per original document, including those with zero candidates."""
    if text_col not in corpus:
        raise ValueError(f"Text column {text_col!r} does not exist.")
    values = corpus[text_col].tolist()
    return pd.DataFrame({
        "doc": np.arange(len(values), dtype=int),
        "text_sha256": [_hash(v) for v in values],
        "gold_verify": [""] * len(values),
        "text_for_annotation": [_text(v) for v in values],
        "annotator_notes": [""] * len(values),
    })


@dataclass
class Evaluation:
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    precision_ci: tuple[float, float]
    recall_ci: tuple[float, float]
    details: pd.DataFrame


def _wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z*np.sqrt((p*(1-p) + z*z/(4*n))/n)/denominator
    return (float(max(0.0, center-half)), float(min(1.0, center+half)))


def evaluate_document_gold(gold: pd.DataFrame, corpus: pd.DataFrame,
                           text_col: str, feats: pd.DataFrame,
                           min_adoption: int, pred: "np.ndarray | None" = None) -> Evaluation:
    """Compute VERIFY P/R/F1 using all input documents, before top-N/export.

    Fails closed for partial, reordered or stale Gold files. A document is
    predicted positive if ANY candidate in it meets the adoption gate.
    """
    expected = gold_template(corpus, text_col)
    required = {"doc", "text_sha256", "gold_verify"}
    if missing := required - set(gold.columns):
        raise ValueError(f"Gold file is missing columns: {', '.join(sorted(missing))}.")
    g = gold.copy()
    ids = pd.to_numeric(g["doc"], errors="coerce")
    if ids.isna().any() or (ids % 1 != 0).any():
        raise ValueError("Every doc ID must be an integer from the current corpus.")
    g["doc"] = ids.astype(int)
    if len(g) != len(expected) or g["doc"].duplicated().any() or set(g["doc"]) != set(expected["doc"]):
        raise ValueError("Gold must contain each current corpus doc ID exactly once, including missed documents.")
    g = g.sort_values("doc").reset_index(drop=True)
    if not g["text_sha256"].astype(str).eq(expected["text_sha256"]).all():
        raise ValueError("Gold does not match this corpus and text column. Download a fresh Gold template.")
    labels = pd.to_numeric(g["gold_verify"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Label every document gold_verify as 0 or 1; partial Gold cannot yield recall/F1.")
    positives: set[int] = set()
    if pred is not None:  # v3.5: externally supplied per-document predictions (0/1)
        pred = np.asarray(pred).astype(int)
        if len(pred) != len(expected):
            raise ValueError("Prediction vector length does not match the corpus.")
        positives = set(np.flatnonzero(pred == 1).tolist())
    elif feats is not None and not feats.empty:
        eligible = (feats["adoption"].astype(int) >= min_adoption)
        if "practice_src" in feats:
            eligible &= feats["practice_src"].ne("sem")
        positives = set(feats.loc[eligible, "doc"].astype(int))
    g["pred_verify"] = g["doc"].isin(positives).astype(int)
    g["gold_verify"] = labels.astype(int)
    g["outcome"] = np.select(
        [(g.gold_verify == 1) & (g.pred_verify == 1),
         (g.gold_verify == 0) & (g.pred_verify == 1),
         (g.gold_verify == 1) & (g.pred_verify == 0)],
        ["TP", "FP", "FN"], default="TN")
    tn, fp, fn, tp = confusion_matrix(g.gold_verify, g.pred_verify, labels=[0, 1]).ravel().tolist()
    p, r, f, _ = precision_recall_fscore_support(g.gold_verify, g.pred_verify,
                                                  average="binary", zero_division=0)
    return Evaluation(int(tp), int(fp), int(fn), int(tn), float(p), float(r), float(f),
                      _wilson(int(tp), int(tp+fp)), _wilson(int(tp), int(tp+fn)), g)
