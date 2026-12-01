"""Local explanations for AgriSignal VERIFY models: LIME and Kernel SHAP over words.

Both methods are model-agnostic. They explain one text by removing words from it and
watching how a model's score changes:

* LIME (Ribeiro, Singh & Guestrin, KDD 2016): random word removals, weighted by how
  close each perturbed text stays to the original, then a weighted ridge regression.
  Returns one weight per word plus the local fit (R^2) of that surrogate.
* Kernel SHAP (Lundberg & Lee, NeurIPS 2017): word coalitions weighted by the Shapley
  kernel and a weighted least-squares fit constrained so the values add up exactly to
  f(text) - f(empty text). With at most ``EXACT_MAX_WORDS`` distinct words every
  coalition is enumerated and the values are the exact Shapley values.

A "feature" is a distinct word (case-folded); removing it removes every occurrence, as
in ``lime.LimeTextExplainer(bow=True)``. Removal deletes the characters of the word
and keeps punctuation, so sentence structure and the rule engine's clause splitting
survive. Everything is seeded and deterministic.

Faithfulness follows ERASER (DeYoung et al., ACL 2020): comprehensiveness is the drop
in the predicted-class score when the top-ranked words are removed, sufficiency is the
drop when only they are kept, averaged over 5/10/20/50% of the words (AOPC), and both
are compared with a random ranking of the same size.

The predictors below wrap the three VERIFY models of AgriSignal 3.5: the rule decision
(R1), a TF-IDF logistic regression (S0) and the hybrid BGE + rule-feature classifier
(H1). A predictor maps a list of texts to an array of scores in [0, 1].

Pure numpy / scikit-learn; ``lime`` and ``shap`` are not needed. ``uv run --with lime
--with shap python research/explain_eval.py --crosscheck`` compares with them: Kernel SHAP
agrees with ``shap.KernelExplainer(l1_reg=False)`` to 1e-15; LIME ranks agree (Spearman ~0.98).
Note that shap's default ``l1_reg="auto"`` may drop a word and give it 0.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

Predictor = Callable[[List[str]], np.ndarray]

WORD_RX = re.compile(r"\w+(?:[-'’]\w+)*", re.UNICODE)
EXACT_MAX_WORDS = 11          # 2^11 = 2048 coalitions
MAX_WORDS = 150               # distinct words a single explanation accepts
AOPC_BINS = (0.05, 0.10, 0.20, 0.50)


# ---------------------------------------------------------------- text <-> features
@dataclass
class TextFeatures:
    text: str
    words: List[str]                  # distinct case-folded words, in first-seen order
    spans: List[List[tuple]]          # character spans of every occurrence of each word

    @property
    def m(self) -> int:
        return len(self.words)


def text_features(text: str) -> TextFeatures:
    words: List[str] = []
    spans: List[List[tuple]] = []
    index: Dict[str, int] = {}
    for mt in WORD_RX.finditer(text or ""):
        w = mt.group(0).lower()
        if w not in index:
            index[w] = len(words)
            words.append(w)
            spans.append([])
        spans[index[w]].append(mt.span())
    return TextFeatures(text or "", words, spans)


def masked_text(tf: TextFeatures, keep: np.ndarray) -> str:
    """The text with every occurrence of the words where keep == 0 deleted."""
    cut = sorted(s for j in np.flatnonzero(np.asarray(keep) == 0) for s in tf.spans[j])
    if not cut:
        return tf.text
    out, last = [], 0
    for a, b in cut:
        out.append(tf.text[last:a])
        last = b
    out.append(tf.text[last:])
    return re.sub(r"[ \t]{2,}", " ", "".join(out)).strip()


def _evaluate(tf: TextFeatures, Z: np.ndarray, predict: Predictor) -> np.ndarray:
    """Score every coalition row of Z, calling the model once per distinct text."""
    texts = [masked_text(tf, z) for z in Z]
    uniq = list(dict.fromkeys(texts))
    scores = np.asarray(predict(uniq), dtype=float)
    lookup = dict(zip(uniq, scores))
    return np.array([lookup[t] for t in texts])


# ---------------------------------------------------------------- LIME
def lime_explain(text: str, predict: Predictor, n_samples: int = 600, kernel_width: float = 25.0,
                 alpha: float = 1.0, seed: int = 0) -> dict:
    """LIME for text with the defaults of lime.LimeTextExplainer (cosine distance x 100,
    exponential kernel of width 25, ridge alpha 1), fitted on all words."""
    from sklearn.linear_model import Ridge
    tf = text_features(text)
    m = tf.m
    if m == 0:
        raise ValueError("The text has no words to explain.")
    rng = np.random.default_rng(seed)
    Z = np.ones((n_samples, m), dtype=int)
    for i in range(1, n_samples):
        k = int(rng.integers(1, m)) if m > 1 else 1
        Z[i, rng.choice(m, size=k, replace=False)] = 0
    y = _evaluate(tf, Z, predict)
    norm = np.sqrt(Z.sum(1)) * math.sqrt(m)
    cos = np.divide(Z.sum(1), norm, out=np.zeros(n_samples), where=norm > 0)
    dist = (1 - cos) * 100
    w = np.sqrt(np.exp(-(dist ** 2) / kernel_width ** 2))
    model = Ridge(alpha=alpha, fit_intercept=True, random_state=seed).fit(Z, y, sample_weight=w)
    return {"method": "lime", "words": tf.words, "weights": model.coef_.tolist(),
            "intercept": float(model.intercept_), "score": float(y[0]),
            "local_r2": float(model.score(Z, y, sample_weight=w)),
            "local_pred": float(model.predict(np.ones((1, m)))[0]),
            "n_evals": int(n_samples), "seed": seed}


# ---------------------------------------------------------------- Kernel SHAP
def _shapley_kernel(m: int, s: int) -> float:
    return (m - 1) / (math.comb(m, s) * s * (m - s))


def kernel_shap_explain(text: str, predict: Predictor, n_samples: int = 600, seed: int = 0,
                        exact_max: int = EXACT_MAX_WORDS) -> dict:
    """Kernel SHAP with word removal as the background (base value = f(empty text))."""
    tf = text_features(text)
    m = tf.m
    if m == 0:
        raise ValueError("The text has no words to explain.")
    fx, f0 = (float(v) for v in _evaluate(tf, np.array([np.ones(m, int), np.zeros(m, int)]), predict))
    if m == 1:
        return {"method": "shap", "words": tf.words, "weights": [fx - f0], "base": f0, "score": fx,
                "exact": True, "n_evals": 2, "additivity_gap": 0.0, "seed": seed}
    exact = m <= exact_max
    if exact:
        Z = np.array([[(c >> j) & 1 for j in range(m)] for c in range(1, 2 ** m - 1)], dtype=int)
        w = np.array([_shapley_kernel(m, int(z.sum())) for z in Z])
    else:
        rng = np.random.default_rng(seed)
        sizes = np.arange(1, m)
        q = (m - 1) / (sizes * (m - sizes))
        q = q / q.sum()
        rows, seen = [], set()
        budget = max(2 * m, n_samples - 2)
        tries = 0
        while len(rows) < budget and tries < budget * 20:
            tries += 1
            s = int(rng.choice(sizes, p=q))
            z = np.zeros(m, dtype=int)
            z[rng.choice(m, size=s, replace=False)] = 1
            for cand in (z, 1 - z):                     # paired sampling
                key = cand.tobytes()
                if key not in seen:
                    seen.add(key)
                    rows.append(cand)
        Z = np.array(rows[:budget])
        w = np.ones(len(Z))                             # sampled in proportion to the kernel
    y = _evaluate(tf, Z, predict) - f0
    total = fx - f0
    # constraint sum(phi) = total: eliminate the last word
    X = Z[:, :-1] - Z[:, [-1]]
    t = y - Z[:, -1] * total
    sw = np.sqrt(w)
    phi_rest, *_ = np.linalg.lstsq(X * sw[:, None], t * sw, rcond=None)
    phi = np.append(phi_rest, total - phi_rest.sum())
    return {"method": "shap", "words": tf.words, "weights": phi.tolist(), "base": f0, "score": fx,
            "exact": bool(exact), "n_evals": int(len(Z) + 2),
            "additivity_gap": float(abs(f0 + phi.sum() - fx)), "seed": seed}


def exact_shapley(text: str, predict: Predictor) -> np.ndarray:
    """Brute-force Shapley values (for tests; exponential in the number of words)."""
    tf = text_features(text)
    m = tf.m
    Z = np.array([[(c >> j) & 1 for j in range(m)] for c in range(2 ** m)], dtype=int)
    v = dict(zip(map(bytes, Z.astype(np.uint8)), _evaluate(tf, Z, predict)))
    phi = np.zeros(m)
    for c in range(2 ** m):
        z = Z[c]
        s = int(z.sum())
        for j in np.flatnonzero(z == 0):
            z2 = z.copy()
            z2[j] = 1
            wgt = math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)
            phi[j] += wgt * (v[bytes(z2.astype(np.uint8))] - v[bytes(z.astype(np.uint8))])
    return phi


# ---------------------------------------------------------------- faithfulness
def faithfulness(text: str, predict: Predictor, weights: Sequence[float], seed: int = 0,
                 n_random: int = 5) -> dict:
    """ERASER comprehensiveness / sufficiency (AOPC over 5-50% of the words) for the
    predicted class, against random rankings of the same size."""
    tf = text_features(text)
    m = tf.m
    w = np.asarray(weights, dtype=float)
    fx = float(predict([tf.text])[0])
    positive = fx >= 0.5
    pc = (lambda p: p) if positive else (lambda p: 1 - p)
    order = np.argsort(-w if positive else w, kind="stable")   # evidence for the predicted class first
    rng = np.random.default_rng(seed)
    randoms = [rng.permutation(m) for _ in range(n_random)]
    ks = sorted({max(1, int(round(b * m))) for b in AOPC_BINS})
    rows, tags = [], []
    for name, ords in (("model", [order]), ("random", randoms)):
        for r, o in enumerate(ords):
            for k in ks:
                drop = np.ones(m, int)
                drop[o[:k]] = 0
                keep = 1 - drop
                rows += [drop, keep]
                tags += [(name, r, k, "comp"), (name, r, k, "suff")]
    s = _evaluate(tf, np.array(rows), predict)
    out = {"comp": {}, "suff": {}}
    for kind in ("comp", "suff"):
        for name in ("model", "random"):
            vals = [pc(fx) - pc(s[i]) for i, t in enumerate(tags) if t[0] == name and t[3] == kind]
            out[kind][name] = float(np.mean(vals))
    return {"comprehensiveness": out["comp"]["model"], "comprehensiveness_random": out["comp"]["random"],
            "sufficiency": out["suff"]["model"], "sufficiency_random": out["suff"]["random"],
            "k_words": ks, "predicted": "positive" if positive else "negative"}


def agreement(a: Sequence[float], b: Sequence[float], k: int = 5) -> dict:
    """How much two explanations of the same text agree: Spearman rank correlation of the
    weights and overlap of the top-k words by absolute weight."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2:
        return {"spearman": None, "topk_overlap": None, "k": k}
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        rho = np.nan
    else:
        from scipy.stats import spearmanr
        rho = spearmanr(a, b).statistic
    kk = min(k, len(a))
    ta, tb = set(np.argsort(-np.abs(a))[:kk]), set(np.argsort(-np.abs(b))[:kk])
    return {"spearman": None if np.isnan(rho) else float(rho), "topk_overlap": len(ta & tb) / kk, "k": kk}


# ---------------------------------------------------------------- predictors
def rule_predictor(lexicon_extra: Optional[dict], min_adoption: int = 2) -> Predictor:
    """R1: 1 when the rule engine finds a practice at the VERIFY gate, else 0. Each text
    is scored on its own (the engine's per-document features do not depend on the batch)."""
    def predict(texts: List[str]) -> np.ndarray:
        return rule_scores(texts, lexicon_extra, min_adoption)[0].astype(float)
    predict.__name__ = "rules"
    return predict


def rule_scores(texts: List[str], lexicon_extra: Optional[dict], min_adoption: int = 2):
    from agrisignal.agri_signal_engine import Settings, mine
    texts = list(texts)
    pred = np.zeros(len(texts), dtype=int)
    if not texts:
        return pred, pd.DataFrame()
    df = pd.DataFrame({"Content": [t if t.strip() else "." for t in texts]})
    info = mine(df, "Content", Settings(top_n=10 ** 6, use_st=False, semantic_budget=0,
                                        min_adoption=min_adoption),
                lexicon_extra=lexicon_extra or None, log=lambda *_: None)[4]
    feats = info.get("_feats", pd.DataFrame())
    if feats is not None and not feats.empty:
        pred[feats.loc[feats.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
    return pred, feats


def tfidf_predictor(model) -> Predictor:
    """S0: a scikit-learn text pipeline with predict_proba (TF-IDF + logistic regression)."""
    def predict(texts: List[str]) -> np.ndarray:
        return model.predict_proba(list(texts))[:, 1]
    predict.__name__ = "tfidf"
    return predict


def hybrid_predictor(clf, embedder, lexicon_extra: Optional[dict], min_adoption: int = 2) -> Predictor:
    """H1: BGE embedding + rule features -> logistic regression (agrisignal.semantic_classifier).
    Every perturbed text is re-embedded and re-run through the rules."""
    from agrisignal.semantic_classifier import score

    def predict(texts: List[str]) -> np.ndarray:
        texts = list(texts)
        _, feats = rule_scores(texts, lexicon_extra, min_adoption)
        return score(clf, [t if t.strip() else "." for t in texts], embedder, feats)
    predict.__name__ = "hybrid"
    return predict


# ---------------------------------------------------------------- one call
def explain(text: str, predict: Predictor, methods: Sequence[str] = ("lime", "shap"),
            n_samples: int = 600, seed: int = 0, with_faithfulness: bool = True) -> dict:
    tf = text_features(text)
    if tf.m == 0:
        raise ValueError("The text has no words to explain.")
    if tf.m > MAX_WORDS:
        raise ValueError(f"The text has {tf.m} distinct words; explain a passage of at most "
                         f"{MAX_WORDS} (one paragraph or a few sentences).")
    out: dict = {"words": tf.words, "n_words": tf.m, "results": {}}
    for meth in methods:
        t0 = time.perf_counter()
        if meth == "lime":
            r = lime_explain(text, predict, n_samples=n_samples, seed=seed)
        elif meth == "shap":
            r = kernel_shap_explain(text, predict, n_samples=n_samples, seed=seed)
        else:
            raise ValueError(f"Unknown method {meth!r}.")
        if with_faithfulness:
            r["faithfulness"] = faithfulness(text, predict, r["weights"], seed=seed)
        r["seconds"] = round(time.perf_counter() - t0, 2)
        out["results"][meth] = r
        out["score"] = r["score"]
    if "lime" in out["results"] and "shap" in out["results"]:
        out["agreement"] = agreement(out["results"]["lime"]["weights"], out["results"]["shap"]["weights"])
    return out


def word_spans(text: str) -> List[dict]:
    """Every word occurrence with its feature index, for highlighting the original text."""
    tf = text_features(text)
    index = {w: i for i, w in enumerate(tf.words)}
    return [{"start": a, "end": b, "feature": index[text[a:b].lower()]}
            for a, b in sorted(s for sp in tf.spans for s in sp)]
