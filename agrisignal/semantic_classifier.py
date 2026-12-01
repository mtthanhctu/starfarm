"""Learned VERIFY screening for v3.5: embedding (+ rule features) + logistic regression.

The rule engine remains the explainable VERIFY decision. This classifier is an
optional, separately evaluated screen: it gives every document a probability
that a practice was actually tried or implemented, learned from a label file.

    from agrisignal.semantic_classifier import train, load, score
    clf = train(texts, labels, embedder, feats)            # feats: mine(...)[4]["_feats"]
    save(clf, "models/verify_classifier.joblib")
    prob = score(load("models/verify_classifier.joblib"), texts, embedder, feats)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RULE_FEATURES = ["has_rule_practice", "n_candidates", "max_negated", "max_mention",
                 "max_planned", "max_pilot", "max_implemented", "max_scaled",
                 "max_evidence_tier_scaled", "rule_verify"]


def rule_features(feats: Optional[pd.DataFrame], n: int) -> np.ndarray:
    """Per-document features from the rule engine's candidates (no labels involved).

    Semantic-only candidates are ignored, so the features do not depend on the
    embedding backend or the semantic budget.
    """
    F = np.zeros((n, len(RULE_FEATURES)))
    if feats is None or feats.empty:
        return F
    f = feats[feats.practice_src.ne("sem")]
    for d, g in f.groupby("doc"):
        d = int(d)
        if d >= n:
            continue
        a = g.adoption.astype(int)
        F[d, 0] = 1
        F[d, 1] = len(g)
        F[d, 2 + int(a.max()) + 1] = 1
        F[d, 8] = g.evidence.astype(int).max() / 3
        F[d, 9] = int((a >= 2).any())
    return F


@dataclass
class VerifyClassifier:
    embedding_model: str
    embedding_backend: str
    dim: int
    use_rule_features: bool
    pipeline: object
    training_hashes: List[str] = field(default_factory=list)
    training_summary: Dict = field(default_factory=dict)
    threshold: float = 0.5
    version: str = "3.5"


def make_model():
    return make_pipeline(StandardScaler(with_mean=False),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))


def features(texts: List[str], embedder, feats, use_rule_features: bool,
             embeddings: Optional[np.ndarray] = None) -> np.ndarray:
    E = embeddings if embeddings is not None else embedder.encode(list(texts))
    return np.hstack([E, rule_features(feats, len(texts))]) if use_rule_features else E


def train(texts, labels, embedder, feats=None, use_rule_features=True, hashes=None,
          summary=None, embeddings=None) -> VerifyClassifier:
    if not getattr(embedder, "is_dense", False):
        raise ValueError("A transformer embedder is required (TF-IDF fallback is not accepted).")
    X = features(texts, embedder, feats, use_rule_features, embeddings)
    y = np.asarray(labels, dtype=int)
    pipe = make_model().fit(X, y)
    E_dim = X.shape[1] - (len(RULE_FEATURES) if use_rule_features else 0)
    return VerifyClassifier(embedder.model_name, embedder.description, int(E_dim),
                            use_rule_features, pipe, list(hashes or []), dict(summary or {}))


def score(clf: VerifyClassifier, texts, embedder, feats=None, embeddings=None) -> np.ndarray:
    if not getattr(embedder, "is_dense", False):
        raise ValueError("The classifier needs its transformer; the run is on TF-IDF.")
    X = features(texts, embedder, feats, clf.use_rule_features, embeddings)
    E_dim = X.shape[1] - (len(RULE_FEATURES) if clf.use_rule_features else 0)
    if E_dim != clf.dim:
        raise ValueError(f"Embedding size {E_dim} does not match the classifier ({clf.dim}); "
                         f"it was trained with {clf.embedding_model}.")
    return clf.pipeline.predict_proba(X)[:, 1]


def save(clf: VerifyClassifier, path) -> None:
    import joblib
    joblib.dump(clf, path)


def load(path) -> VerifyClassifier:
    import sys
    import joblib
    # Models saved by the standalone AgriSignal 3.5 bundle pickled this class as the
    # top-level module `semantic_classifier`; alias it so they still load.
    sys.modules.setdefault("semantic_classifier", sys.modules[__name__])
    return joblib.load(path)
