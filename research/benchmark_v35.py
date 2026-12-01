"""Benchmark v3.5 VERIFY solutions on the Battambang 996-unit pool + label file.

Usage (defaults use the bundled data):
    python benchmark_v35.py --models models/bge-small-en-v1.5 models/all-MiniLM-L6-v2

Solutions (target: gold_verify, document = one pool unit):
  B0  always positive                  reference floor: F1 of predicting every unit positive
  R0  rules, generic lexicon           lexicon + adoption cue + modality (no training)
  R1  rules + Battambang lexicon       as R0 with battambang_lexicon.json
  Z*  zero-shot embedding              cosine to two fixed label descriptions (no training)
  S0  TF-IDF + logistic regression     supervised baseline without a transformer
  S*  embedding + logistic regression  supervised, one per transformer
  H*  hybrid                           embedding + R1 rule features + logistic regression

Protocol, fixed before looking at results:
  * supervised models: 5-fold GroupKFold by interview (Source); a unit is always
    scored by a model that never saw its interview. No hyperparameter search:
    C=1.0, class_weight='balanced', threshold 0.5.
  * metrics on pooled out-of-fold predictions; 95% CIs by bootstrap over interviews.
  * time = wall clock on this machine; encoding time is counted once per model and
    reported separately from training/prediction.
Metrics are agreement with the supplied label file. They are not accuracy against
an independent ground truth unless that file was produced by independent readers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root -> `agrisignal` importable
from agrisignal.agri_signal_engine import Embedder, Settings, mine
from agrisignal.evaluation import _hash
from agrisignal.semantic_classifier import make_model, rule_features

HERE = Path(__file__).resolve().parent
POS_DESC = ("A farmer actually grew, planted, tried, used or implemented an agricultural "
            "practice on their own plot, for example a rice variety, pumping water, "
            "broadcasting seed, applying fertilizer or growing a new crop.")
NEG_DESC = ("A description of feelings, family, places, prices, plans or wishes, or general "
            "background, with no farming practice actually carried out.")


def load(pool_path: Path, gold_path: Path) -> pd.DataFrame:
    pool = pd.read_csv(pool_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    gold = pd.read_csv(gold_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if len(pool) != len(gold):
        raise ValueError(f"Row counts differ: pool {len(pool)} vs labels {len(gold)}")
    gold = gold.assign(doc=pd.to_numeric(gold.doc)).sort_values("doc").reset_index(drop=True)
    if gold.doc.tolist() != list(range(len(pool))):
        raise ValueError("Label doc ids must be 0..n-1, one per pool row.")
    hashes = pool.Content.map(_hash)
    if not hashes.eq(gold.text_sha256).all():
        raise ValueError(f"{int((~hashes.eq(gold.text_sha256)).sum())} text hashes differ: "
                         "the label file does not belong to this pool.")
    if not gold.gold_verify.isin(["0", "1"]).all():
        raise ValueError("Every gold_verify must be 0 or 1.")
    pool["y"] = gold.gold_verify.astype(int).to_numpy()
    return pool


def metrics(y, pred, score=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out = dict(precision=p, recall=r, f1=f, accuracy=accuracy_score(y, pred),
               tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), predicted_positive=int(pred.sum()))
    out["auc"] = roc_auc_score(y, score) if score is not None and len(set(y)) == 2 else np.nan
    return out


def cluster_bootstrap(y, pred, groups, n=1000, seed=42) -> dict:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    vals = {"precision": [], "recall": [], "f1": []}
    for _ in range(n):
        take = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug), replace=True)])
        p, r, f, _ = precision_recall_fscore_support(y[take], pred[take], average="binary",
                                                     zero_division=0)
        vals["precision"].append(p); vals["recall"].append(r); vals["f1"].append(f)
    return {f"{k}_ci": f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
            for k, v in vals.items()}


def paired_f1_difference(y, a, b, groups, mask=None, n=2000, seed=42) -> tuple:
    """Bootstrap over interviews of F1(a) - F1(b) on the same resampled units."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(n):
        take = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug), replace=True)])
        if mask is not None:
            take = take[mask[take]]
        fa = precision_recall_fscore_support(y[take], a[take], average="binary", zero_division=0)[2]
        fb = precision_recall_fscore_support(y[take], b[take], average="binary", zero_division=0)[2]
        out.append(fa - fb)
    return float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def rule_predictions(texts: pd.DataFrame, lexicon_extra) -> tuple[np.ndarray, pd.DataFrame, float]:
    t0 = time.perf_counter()
    _, _, _, _, info = mine(texts, "Content", Settings(top_n=10**6, use_st=False, semantic_budget=0,
                                                       min_adoption=2),
                            src_col="Source", lexicon_extra=lexicon_extra, log=lambda _: None)
    secs = time.perf_counter() - t0
    feats = info.get("_feats", pd.DataFrame())
    pred = np.zeros(len(texts), dtype=int)
    if not feats.empty:
        pred[feats.loc[feats.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
    return pred, feats, secs


def cv_predict(X, y, groups, make_model, folds=5):
    prob = np.zeros(len(y))
    fold_f1 = []
    t0 = time.perf_counter()
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = make_model().fit(X[tr], y[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
        fold_f1.append(precision_recall_fscore_support(y[te], (prob[te] >= .5).astype(int),
                                                       average="binary", zero_division=0)[2])
    return prob, time.perf_counter() - t0, float(np.std(fold_f1))


def short(model: str) -> str:
    return Path(model).name.replace("sentence-transformers_", "")


def run(pool_path, gold_path, models, out_dir, folds=5, seed=42):
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load(pool_path, gold_path)
    y, groups, n = data.y.to_numpy(), data.Source.to_numpy(), len(data)
    lex = json.loads((HERE.parent / "agrisignal" / "lexicons" / "battambang.json").read_text(encoding="utf-8"))
    rows, preds = [], pd.DataFrame({"unit_id": data.unit_id, "Source": data.Source,
                                    "review_group": data.review_group, "gold_verify": y})

    def record(sid, name, family, pred, score=None, train_s=0.0, encode_s=0.0, fold_std=np.nan,
               note=""):
        m = metrics(y, pred, score)
        m.update(cluster_bootstrap(y, pred, groups, seed=seed))
        m.update(id=sid, solution=name, family=family, encode_seconds=round(encode_s, 2),
                 train_predict_seconds=round(train_s, 2),
                 total_seconds=round(encode_s + train_s, 2),
                 ms_per_unit=round(1000 * (encode_s + train_s) / n, 2),
                 f1_fold_std=round(fold_std, 3) if fold_std == fold_std else "", note=note)
        rows.append(m)
        preds[f"pred_{sid}"] = pred
        if score is not None:
            preds[f"score_{sid}"] = np.round(score, 4)
        print(f"{sid:6s} F1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"time={m['total_seconds']}s  {name}")

    record("B0", "Always positive (reference floor)", "baseline", np.ones(n, dtype=int),
           note="any useful method must beat this")
    # ---- rules ----------------------------------------------------------
    p0, _, s0 = rule_predictions(data, None)
    record("R0", "Rules v3.5, generic lexicon", "rules", p0, train_s=s0,
           note="lexicon + adoption cue + modality, pilot gate")
    p1, feats1, s1 = rule_predictions(data, lex)
    record("R1", "Rules v3.5 + Battambang lexicon", "rules", p1, train_s=s1,
           note="R0 + battambang_lexicon.json")
    RF = rule_features(feats1, n)

    lr = make_model

    # ---- TF-IDF baseline -------------------------------------------------
    t0 = time.perf_counter()
    Xt = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(data.Content)
    vec_s = time.perf_counter() - t0
    tf_lr = lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    prob, tr_s, sd = cv_predict(Xt, y, groups, tf_lr, folds)
    record("S0", "TF-IDF (word 1-2 gram) + logistic regression", "supervised",
           (prob >= .5).astype(int), prob, tr_s, vec_s, sd,
           note="vocabulary fitted on all texts (unsupervised); no labels leak")

    # ---- transformers ----------------------------------------------------
    model_info = []
    for k, model in enumerate(models, start=1):
        t0 = time.perf_counter()
        emb = Embedder(True, log=print, model_name=model)
        load_s = time.perf_counter() - t0
        if not emb.is_dense:
            print(f"!! skipping {model}: {emb.error}")
            continue
        t0 = time.perf_counter()
        E = emb.encode(data.Content.tolist())
        enc_s = time.perf_counter() - t0
        model_info.append(dict(model=model, backend=emb.description, dim=int(E.shape[1]),
                               load_seconds=round(load_s, 2), encode_seconds=round(enc_s, 2),
                               ms_per_unit_encode=round(1000 * enc_s / n, 2)))
        tag = short(model)
        # zero-shot
        t0 = time.perf_counter()
        D = emb.encode([POS_DESC, NEG_DESC])
        margin = E @ D[0] - E @ D[1]
        zs = time.perf_counter() - t0
        record(f"Z{k}", f"Zero-shot similarity · {tag}", "zero-shot", (margin > 0).astype(int),
               margin, zs, enc_s, note="two fixed label descriptions; no training, no tuning")
        # supervised on embeddings
        prob, tr_s, sd = cv_predict(E, y, groups, lr, folds)
        record(f"S{k}", f"Embedding + logistic regression · {tag}", "supervised",
               (prob >= .5).astype(int), prob, tr_s, enc_s, sd)
        # hybrid
        XH = np.hstack([E, RF])
        prob, tr_s, sd = cv_predict(XH, y, groups, lr, folds)
        record(f"H{k}", f"Hybrid: embedding + rule features · {tag}", "hybrid",
               (prob >= .5).astype(int), prob, tr_s, enc_s + s1, sd,
               note="encode time includes the R1 rule pass")
        np.save(out_dir / f"embeddings_{tag}.npy", E.astype(np.float32))

    res = pd.DataFrame(rows)
    cols = ["id", "solution", "family", "f1", "precision", "recall", "accuracy", "auc",
            "f1_ci", "precision_ci", "recall_ci", "tp", "fp", "fn", "tn", "predicted_positive",
            "encode_seconds", "train_predict_seconds", "total_seconds", "ms_per_unit",
            "f1_fold_std", "note"]
    res = res[cols]
    for c in ("f1", "precision", "recall", "accuracy", "auc"):
        res[c] = res[c].astype(float).round(4)
    res.to_csv(out_dir / "benchmark_results.csv", index=False, encoding="utf-8-sig")
    preds.to_csv(out_dir / "per_unit_predictions.csv", index=False, encoding="utf-8-sig")

    # recall/precision by review group
    g_rows = []
    for sid in res.id:
        for grp, g in preds.groupby("review_group"):
            yy, pp = g.gold_verify.to_numpy(), g[f"pred_{sid}"].to_numpy()
            pr, rc, f1, _ = precision_recall_fscore_support(yy, pp, average="binary", zero_division=0)
            g_rows.append(dict(id=sid, review_group=grp, units=len(g), positives=int(yy.sum()),
                               precision=round(pr, 3), recall=round(rc, 3), f1=round(f1, 3)))
    pd.DataFrame(g_rows).to_csv(out_dir / "per_group_metrics.csv", index=False, encoding="utf-8-sig")

    # By the kind of note attached to each label (first clause of annotator_notes).
    # The supplied file uses a handful of fixed note templates; if they come from
    # different labelling procedures, agreement can differ sharply between them.
    gold = pd.read_csv(gold_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if "annotator_notes" in gold.columns and gold.annotator_notes.ne("").any():
        gold = gold.assign(doc=pd.to_numeric(gold.doc)).sort_values("doc").reset_index(drop=True)
        # Group by the note's family: text before ':' when present ("Reviewed passage: ...")
        # so that its positive and negative variants form one mixed-class subset.
        first = gold.annotator_notes.str.split(";").str[0].str.strip()
        preds["label_note"] = np.where(first.str.contains(":"), first.str.split(":").str[0],
                                       first).astype(str)
        t_rows = []
        for sid in res.id:
            for note, g in preds.groupby("label_note"):
                yy, pp = g.gold_verify.to_numpy(), g[f"pred_{sid}"].to_numpy()
                pr, rc, f1, _ = precision_recall_fscore_support(yy, pp, average="binary", zero_division=0)
                t_rows.append(dict(id=sid, label_note=note, units=len(g), positives=int(yy.sum()),
                                   precision=round(pr, 3), recall=round(rc, 3), f1=round(f1, 3),
                                   accuracy=round(float((pp == yy).mean()), 3)))
        pd.DataFrame(t_rows).to_csv(out_dir / "per_label_note_metrics.csv", index=False,
                                    encoding="utf-8-sig")
        preds.to_csv(out_dir / "per_unit_predictions.csv", index=False, encoding="utf-8-sig")

    # Paired differences in F1 (same bootstrap resamples for both solutions).
    subsets = [("all units", None)]
    if "label_note" in preds:
        for note, g in preds.groupby("label_note"):
            if len(g) >= 60 and g.gold_verify.nunique() == 2:
                subsets.append((note, preds.label_note.eq(note).to_numpy()))
    d_rows = []
    others = [i for i in res.id if i not in ("B0", "R0")]
    for ref in ("R1", "S0"):
        for sid in others:
            if sid == ref:
                continue
            for name, mask in subsets:
                if mask is not None and ref != "R1":
                    continue
                m, lo, hi = paired_f1_difference(y, preds[f"pred_{sid}"].to_numpy(),
                                                 preds[f"pred_{ref}"].to_numpy(), groups, mask, seed=seed)
                d_rows.append(dict(solution=sid, reference=ref, subset=name, f1_difference=round(m, 3),
                                   ci_low=round(lo, 3), ci_high=round(hi, 3),
                                   clear=("better" if lo > 0 else "worse" if hi < 0 else "not distinguishable")))
    pd.DataFrame(d_rows).to_csv(out_dir / "paired_f1_differences.csv", index=False, encoding="utf-8-sig")

    env = dict(python=platform.python_version(), machine=platform.machine(),
               cpu_count=os.cpu_count(), processor=platform.processor() or "unknown",
               units=n, positives=int(y.sum()), interviews=int(len(set(groups))), folds=folds,
               models=model_info)
    (out_dir / "benchmark_environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    return res, env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=HERE / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv")
    ap.add_argument("--gold", type=Path, default=HERE / "data" / "STARFARM_gold_verify_semantic_996.csv")
    ap.add_argument("--models", nargs="*", default=[],
                    help="local model folders (see download_models.py) or sentence-transformers ids")
    ap.add_argument("--out", type=Path, default=HERE / "benchmark_output")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    res, _ = run(a.pool, a.gold, a.models, a.out, a.folds)
    print(res[["id", "solution", "f1", "precision", "recall", "total_seconds"]].to_string(index=False))


if __name__ == "__main__":
    main()
