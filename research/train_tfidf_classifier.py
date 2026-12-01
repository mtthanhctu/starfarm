"""Train the transparent TF-IDF VERIFY model (benchmark S0) on ALL labelled units.

    uv run python research/train_tfidf_classifier.py

Same recipe as solution S0 of benchmark_v35.py (word 1-2 grams, min_df 2, sublinear tf,
balanced logistic regression), but as one scikit-learn pipeline so it scores raw text.
It needs no transformer download, so explanations (LIME / SHAP) work out of the box.
Its expected performance is measured here with 5-fold GroupKFold by interview, the
vectoriser refitted inside every fold, and stored in the file.

The model is English-only (Battambang interviews). On other languages most words are
out of vocabulary and the score falls back to the intercept.
"""
from __future__ import annotations

import argparse
import datetime
import sys as _sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root -> `agrisignal`
from agrisignal.evaluation import _hash  # noqa: E402
from research.benchmark_v35 import load  # noqa: E402

HERE = Path(__file__).resolve().parent


def make_pipe():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))


def grouped_cv(texts, y, groups, folds=5) -> dict:
    prob = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(texts, y, groups):
        prob[te] = make_pipe().fit([texts[i] for i in tr], y[tr]).predict_proba([texts[i] for i in te])[:, 1]
    pred = (prob >= .5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"folds": folds, "grouping": "interview (Source)", "f1": round(float(f), 3),
            "precision": round(float(p), 3), "recall": round(float(r), 3),
            "accuracy": round(float((pred == y).mean()), 3), "auc": round(float(roc_auc_score(y, prob)), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, default=HERE / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv")
    ap.add_argument("--gold", type=Path, default=HERE / "data" / "STARFARM_gold_verify_semantic_996.csv")
    ap.add_argument("--out", type=Path, default=HERE / "models" / "tfidf_verify.joblib")
    a = ap.parse_args()
    import joblib
    import sklearn

    data = load(a.pool, a.gold)
    texts, y = data.Content.tolist(), data.y.to_numpy().astype(int)
    cv = grouped_cv(texts, y, data.Source.to_numpy())
    pipe = make_pipe().fit(texts, y)
    bundle = {"pipeline": pipe, "kind": "tfidf_logreg", "version": "S0-1",
              "threshold": 0.5, "training_hashes": data.Content.map(_hash).tolist(),
              "summary": {"units": len(data), "positives": int(y.sum()), "label_file": a.gold.name,
                          "grouped_cv": cv, "language": "en", "sklearn": sklearn.__version__,
                          "trained": datetime.date.today().isoformat(),
                          "vocabulary": len(pipe[0].vocabulary_)}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, a.out, compress=3)
    print(f"saved {a.out} · vocabulary {bundle['summary']['vocabulary']} · grouped CV {cv}")


if __name__ == "__main__":
    main()
