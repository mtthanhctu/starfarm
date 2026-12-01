"""Train the learned VERIFY screen on ALL labelled units and save it for the dashboard.

    python train_verify_classifier.py --model models/bge-small-en-v1.5

The saved model cannot be evaluated on the units it was trained on; its expected
performance is the grouped cross-validated figure from benchmark_v35.py, which is
copied into the file (training_summary) and shown in the dashboard.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root -> `agrisignal` importable
from agrisignal.agri_signal_engine import Embedder, Settings, mine
from benchmark_v35 import load
from agrisignal.evaluation import _hash
from agrisignal.semantic_classifier import save, train

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(HERE / "models" / "bge-small-en-v1.5"))
    ap.add_argument("--pool", type=Path, default=HERE / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv")
    ap.add_argument("--gold", type=Path, default=HERE / "data" / "STARFARM_gold_verify_semantic_996.csv")
    ap.add_argument("--no-rule-features", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "models" / "verify_classifier.joblib")
    a = ap.parse_args()

    data = load(a.pool, a.gold)
    emb = Embedder(True, log=print, model_name=a.model)
    if not emb.is_dense:
        raise SystemExit(f"Could not load {a.model}: {emb.error}. Run download_models.py first.")
    lex = json.loads((HERE.parent / "agrisignal" / "lexicons" / "battambang.json").read_text(encoding="utf-8"))
    feats = mine(data, "Content", Settings(top_n=10**6, use_st=False, semantic_budget=0),
                 src_col="Source", lexicon_extra=lex, log=lambda _: None)[4]["_feats"]
    cv = {}
    res = HERE / "benchmark_output" / "benchmark_results.csv"
    if res.exists():
        r = pd.read_csv(res)
        tag = Path(a.model).name
        want = ("Embedding + logistic regression" if a.no_rule_features else "Hybrid") + f"%{tag}"
        hit = r[r.solution.str.contains(want.split('%')[0], regex=False) &
                r.solution.str.contains(tag, regex=False)]
        if len(hit):
            cv = hit.iloc[0][["id", "solution", "f1", "precision", "recall", "f1_ci"]].to_dict()
    clf = train(data.Content.tolist(), data.y.to_numpy(), emb, feats,
                use_rule_features=not a.no_rule_features,
                hashes=data.Content.map(_hash).tolist(),
                summary=dict(units=len(data), positives=int(data.y.sum()),
                             label_file=a.gold.name, grouped_cv=cv))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(clf, a.out)
    print(f"saved {a.out} · {clf.embedding_backend} · rule features={clf.use_rule_features}")
    print(f"expected performance (grouped CV): {cv or 'run benchmark_v35.py first'}")


if __name__ == "__main__":
    main()
