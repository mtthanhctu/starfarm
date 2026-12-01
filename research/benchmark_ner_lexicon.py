"""Experiment: can GLiNER2 replace the hand-built lexicon? (STAR-FRAM x AgriSignal)

Motivation (BENCHMARK_REPORT.md): the rule engine reaches F1 0.832 with the
hand-built Battambang lexicon (R1) but only 0.031 with the generic lexicon (R0).
The lexicon, not the rules, is the bottleneck. Starfarm already runs GLiNER2 NER;
this script tests whether NER-derived terms can supply that lexicon automatically.

Solutions (same 996 units, same gold_verify labels, same pilot gate as benchmark_v35):
  R0     rules, generic lexicon                              (reference)
  R1     rules + hand-built Battambang lexicon               (reference)
  N1     rules + GLiNER2 lexicon, union over the corpus      (no labels used)
  N1-cf  rules + GLiNER2 lexicon cross-fitted by interview:  terms for a held-out
         fold come only from the OTHER folds' interviews     (simulates new interviews)
  N2     rules + Battambang lexicon + GLiNER2 lexicon (union)

GLiNER2 output is cached (``--cache``), so the slow NER pass runs once per model.
Metrics: F1/P/R with 95% CIs by bootstrap over interviews, and paired F1
differences against R0 and R1 (2,000 resamples).

    uv sync --extra ner --extra research
    uv run python research/benchmark_ner_lexicon.py --model gliner2-base-v1
    uv run python research/benchmark_ner_lexicon.py --fake --limit 120     # code-path smoke test
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from agrisignal.agri_signal_engine import Settings, mine
from research.benchmark_v35 import cluster_bootstrap, load, metrics, paired_f1_difference

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# English labels for the Battambang interviews; descriptions guide GLiNER2.
NER_LABELS = {
    "agricultural practice": "A farming practice, technique or technology a farmer uses, e.g. "
                             "transplanting, broadcasting seed, pumping water, applying fertilizer, crop rotation",
    "crop variety": "A named crop or rice variety or cultivar, e.g. Sen Kro Ob, OM 54, Sra Ngae",
    "agricultural input": "A fertilizer, pesticide, herbicide, organic fertilizer or other farm input",
    "farming problem": "A farming problem such as drought, lack of water, pests, insects, poor soil",
    "farmer organization": "A farmer group, cooperative, water user community, NGO or government office",
    "location": "A village, commune, district or province",
}
SLOT = {"agricultural practice": "practice", "crop variety": "practice", "agricultural input": "practice",
        "farming problem": "problem", "farmer organization": "actor", "location": "place"}


def clean(term: str) -> str | None:
    t = re.sub(r"\s+", " ", str(term)).strip(" ,.;:()[]\"'").strip()
    if len(t) < 3 or len(t) > 60 or re.fullmatch(r"[\d\s.,%/-]+", t):
        return None
    if t.lower() in {"farm", "farming", "rice", "the farm", "water", "land", "field", "crop", "crops"}:
        return None          # too generic to name a practice
    return t


def run_ner(texts: list[str], model_id: str, fake: bool) -> list[dict]:
    if fake:   # deterministic stand-in: exercises the pipeline without torch/model download
        vocab = {"practice": ["transplanting", "broadcasting", "pumping", "organic fertilizer",
                              "Sen Kro Ob", "OM 54", "pesticide", "land leveling"],
                 "problem": ["drought", "lack of water", "insects"], "place": ["Battambang"]}
        out = []
        for t in texts:
            low = t.lower()
            out.append({slot: [w for w in words if w.lower() in low] for slot, words in vocab.items()})
        return out
    from src.services.ner import extract_entities
    out, t0 = [], time.perf_counter()
    for i, t in enumerate(texts):
        res = extract_entities(t, NER_LABELS, model_id=model_id).get("entities", {})
        doc: dict[str, list[str]] = {}
        for label, items in res.items():
            slot = SLOT.get(label)
            for it in items or []:
                txt = it.get("text") if isinstance(it, dict) else it
                if slot and txt:
                    doc.setdefault(slot, []).append(txt)
        out.append(doc)
        if (i + 1) % 50 == 0:
            print(f"  NER {i + 1}/{len(texts)}  ({time.perf_counter() - t0:.0f}s)")
    return out


def union_lexicon(per_doc: list[dict], idx) -> dict[str, list[str]]:
    lex: dict[str, list[str]] = {}
    seen: dict[str, set] = {}
    for i in idx:
        for slot, terms in per_doc[i].items():
            for t in terms:
                c = clean(t)
                if c and c.lower() not in seen.setdefault(slot, set()):
                    seen[slot].add(c.lower())
                    lex.setdefault(slot, []).append(c)
    return lex


def merge(*lexes):
    out: dict[str, list[str]] = {}
    for lx in lexes:
        for k, v in (lx or {}).items():
            out[k] = list(dict.fromkeys(out.get(k, []) + list(v)))
    return out


def rules(df: pd.DataFrame, lexicon) -> np.ndarray:
    _, _, _, _, info = mine(df, "Content", Settings(top_n=10**6, use_st=False, semantic_budget=0,
                                                    min_adoption=2),
                            src_col="Source", lexicon_extra=lexicon or None, log=lambda _: None)
    f = info.get("_feats", pd.DataFrame())
    pred = np.zeros(len(df), dtype=int)
    if not f.empty:
        pred[f.loc[f.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
    return pred


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gliner2-base-v1", help="gliner2-base-v1 | gliner2-multi-v1")
    ap.add_argument("--pool", type=Path, default=HERE / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv")
    ap.add_argument("--gold", type=Path, default=HERE / "data" / "STARFARM_gold_verify_semantic_996.csv")
    ap.add_argument("--out", type=Path, default=HERE / "benchmark_output")
    ap.add_argument("--cache", type=Path, default=None, help="JSON cache of NER output")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="first N units only (smoke tests)")
    ap.add_argument("--fake", action="store_true", help="keyword stand-in for GLiNER2 (no torch)")
    a = ap.parse_args(argv)

    data = load(a.pool, a.gold)
    if a.limit:
        data = data.head(a.limit).reset_index(drop=True)
    y, groups, n = data.y.to_numpy(), data.Source.to_numpy(), len(data)
    tag = "fake" if a.fake else a.model.replace("/", "_")
    cache = a.cache or (a.out / f"ner_entities_{tag}{'_' + str(n) if a.limit else ''}.json")
    a.out.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        per_doc = json.loads(cache.read_text(encoding="utf-8"))
        print(f"NER output loaded from {cache}")
    else:
        print(f"Running NER ({'fake' if a.fake else a.model}) on {n} units ...")
        per_doc = run_ner(data.Content.tolist(), a.model, a.fake)
        cache.write_text(json.dumps(per_doc, ensure_ascii=False), encoding="utf-8")
    if len(per_doc) != n:
        raise SystemExit(f"Cache has {len(per_doc)} rows, pool has {n}: delete {cache}.")

    batt = json.loads((ROOT / "agrisignal" / "lexicons" / "battambang.json").read_text(encoding="utf-8"))
    ner_all = union_lexicon(per_doc, range(n))
    preds = {"R0": rules(data, None), "R1": rules(data, batt), "N1": rules(data, ner_all),
             "N2": rules(data, merge(batt, ner_all))}
    cf = np.zeros(n, dtype=int)
    k = min(a.folds, len(np.unique(groups)))
    for tr, te in GroupKFold(n_splits=k).split(data, y, groups):
        lex = union_lexicon(per_doc, tr)
        cf[te] = rules(data.iloc[te].reset_index(drop=True), lex)
    preds["N1-cf"] = cf

    names = {"R0": "Rules, generic lexicon", "R1": "Rules + hand-built Battambang lexicon",
             "N1": "Rules + GLiNER2 lexicon (corpus union)",
             "N1-cf": "Rules + GLiNER2 lexicon (cross-fitted by interview)",
             "N2": "Rules + Battambang + GLiNER2 lexicon"}
    rows = []
    for sid, p in preds.items():
        m = metrics(y, p)
        m.update(cluster_bootstrap(y, p, groups))
        if sid not in ("R0", "R1"):
            for ref in ("R0", "R1"):
                d, lo, hi = paired_f1_difference(y, p, preds[ref], groups)
                m[f"f1_minus_{ref}"] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        rows.append({"id": sid, "solution": names[sid], **m})
        print(f"{sid:6s} F1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f}  {names[sid]}")
    res = pd.DataFrame(rows)
    out = a.out / f"ner_lexicon_results_{tag}{'_' + str(n) if a.limit else ''}.csv"
    res.to_csv(out, index=False)
    print(f"\nLexicon sizes (N1): " + ", ".join(f"{k}={len(v)}" for k, v in ner_all.items()))
    print(f"Results: {out}\nNote: agreement with the supplied label file (see BENCHMARK_REPORT.md), "
          f"not accuracy against independent annotators.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
