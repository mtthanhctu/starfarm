"""Evaluate LIME and Kernel SHAP explanations of the VERIFY models on Battambang.

    uv run python research/explain_eval.py                       # rules + TF-IDF, 100 units
    uv run python research/explain_eval.py --models rules,tfidf,hybrid   # + H1 (needs the BGE download)
    uv run --with lime --with shap python research/explain_eval.py --crosscheck   # + compare with lime / shap

What is measured (per model x method, on a stratified sample of the 996 units):

* Faithfulness (ERASER, DeYoung et al. 2020): comprehensiveness and sufficiency, AOPC
  over 5/10/20/50% of the words, against random word rankings. Good explanations have
  comprehensiveness above random and sufficiency below random.
* Plausibility: do the words an explanation ranks highest fall inside the passages the
  original annotators coloured YELLOW (farmer-led practice) or RED (project / expected
  practice)? Measured on positive units that carry such spans: average precision (AP)
  of the word scores and R-precision, against the base rate of rationale words.
* Agreement between LIME and SHAP (Spearman, top-5 overlap) and stability across seeds.
* Cross-check (optional): Kernel SHAP against shap.KernelExplainer on short sentences
  (exact enumeration, must agree to numerical precision) and LIME against
  lime.LimeTextExplainer (independent random samples, so rank agreement is reported).

The TF-IDF and H1 models were trained on these 996 units, so these are explanations of
fitted models on their training data; they describe the models, not generalisation.
Writes research/explain_output/: per_unit.csv, summary.csv, crosscheck.json, EXPLAIN_REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import sys as _sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root
from agrisignal import explain as X  # noqa: E402
from research.benchmark_v35 import load  # noqa: E402

HERE = Path(__file__).resolve().parent
RATIONALE_COLORS = {"YELLOW", "RED"}


def sample_units(data: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified by gold label x review group, proportional, without replacement."""
    if n >= len(data):
        return data
    frac = n / len(data)
    parts = [g.sample(n=max(1, int(round(len(g) * frac))), random_state=seed)
             for _, g in data.groupby(["y", "review_group"])]
    return pd.concat(parts).sample(frac=1, random_state=seed).head(n)


def rationale_mask(text: str, color_spans: str) -> np.ndarray | None:
    spans = [(s["start"], s["end"]) for s in json.loads(color_spans or "[]")
             if str(s.get("color", "")).upper() in RATIONALE_COLORS]
    if not spans:
        return None
    tf = X.text_features(text)
    return np.array([any(a < e and b > s for (a, b) in occ for (s, e) in spans) for occ in tf.spans], dtype=int)


def plausibility(weights, mask) -> dict:
    from sklearn.metrics import average_precision_score
    w = np.asarray(weights, float)
    if mask is None or mask.sum() == 0 or mask.sum() == len(mask):
        return {}
    k = int(mask.sum())
    top = np.argsort(-w, kind="stable")[:k]
    return {"ap": float(average_precision_score(mask, w)), "r_precision": float(mask[top].mean()),
            "base_rate": float(mask.mean())}


def build_predictors(names, lex):
    preds = {}
    for name in names:
        if name == "rules":
            preds[name] = X.rule_predictor(lex)
        elif name == "tfidf":
            import joblib
            preds[name] = X.tfidf_predictor(joblib.load(HERE / "models" / "tfidf_verify.joblib")["pipeline"])
        elif name == "hybrid":
            import warnings

            from agrisignal.agri_signal_engine import Embedder
            from agrisignal.semantic_classifier import load as load_clf
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = load_clf(HERE / "models" / "verify_classifier.joblib")
            emb = Embedder(True, log=print, model_name=str(HERE / "models" / Path(clf.embedding_model).name))
            if not emb.is_dense:
                raise SystemExit(f"H1 needs the BGE model: {emb.error}. Run research/download_models.py.")
            preds[name] = X.hybrid_predictor(clf, emb, lex)
        else:
            raise SystemExit(f"unknown model {name}")
    return preds


def ci(vals):
    v = np.asarray([x for x in vals if x is not None and not np.isnan(x)], float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(0)
    boots = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return (float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def crosscheck(predict, sentences, n_lime=2000) -> dict:
    out = {}
    try:
        import shap
        diffs = []
        for s in sentences:
            tf = X.text_features(s)
            m = tf.m

            def g(Z, tf=tf):
                return np.asarray(predict([X.masked_text(tf, z) for z in np.asarray(Z).round().astype(int)]))
            ex = shap.KernelExplainer(g, np.zeros((1, m)))
            ref = np.asarray(ex.shap_values(np.ones((1, m)), nsamples=2 ** m, l1_reg=False, silent=True)).reshape(-1)
            ours = np.asarray(X.kernel_shap_explain(s, predict)["weights"])
            diffs.append(float(np.abs(ref - ours).max()))
        out["shap"] = {"package": f"shap {shap.__version__}", "sentences": len(sentences),
                       "max_abs_diff": max(diffs), "mean_abs_diff": float(np.mean(diffs))}
    except ImportError:
        out["shap"] = {"skipped": "pip install shap"}
    try:
        import lime
        from lime.lime_text import LimeTextExplainer
        from scipy.stats import spearmanr
        rhos = []
        for s in sentences:
            s = s.lower()
            ours = X.lime_explain(s, predict, n_samples=n_lime, seed=1)
            le = LimeTextExplainer(class_names=["neg", "pos"], bow=True, feature_selection="none",
                                   split_expression=r"\W+", random_state=1)
            ref = dict(le.explain_instance(s, lambda t: np.c_[1 - predict(list(t)), predict(list(t))],
                                           num_features=len(ours["words"]), num_samples=n_lime).as_list())
            common = [w for w in ours["words"] if w in ref]
            if len(common) > 2:
                a = [ours["weights"][ours["words"].index(w)] for w in common]
                rhos.append(float(spearmanr(a, [ref[w] for w in common]).statistic))
        out["lime"] = {"package": f"lime {getattr(lime, '__version__', '0.2')}", "sentences": len(rhos),
                       "samples": n_lime, "mean_spearman": float(np.nanmean(rhos)), "min_spearman": float(np.nanmin(rhos))}
    except ImportError:
        out["lime"] = {"skipped": "pip install lime"}
    return out


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="rules,tfidf")
    ap.add_argument("--methods", default="lime,shap")
    ap.add_argument("--n-units", type=int, default=100)
    ap.add_argument("--samples", type=int, default=600)
    ap.add_argument("--stability-units", type=int, default=30, help="units re-explained with another seed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crosscheck", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "explain_output")
    a = ap.parse_args()

    data = load(HERE / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv",
                HERE / "data" / "STARFARM_gold_verify_semantic_996.csv")
    data["doc"] = range(len(data))
    lex = json.loads((HERE.parent / "agrisignal" / "lexicons" / "battambang.json").read_text(encoding="utf-8"))
    preds = build_predictors(a.models.split(","), lex)
    methods = a.methods.split(",")
    units = sample_units(data[data.Content.map(lambda t: 0 < X.text_features(t).m <= X.MAX_WORDS)],
                         a.n_units, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mname, predict in preds.items():
        t0 = time.perf_counter()
        for j, (_, u) in enumerate(units.iterrows()):
            mask = rationale_mask(u.Content, u.color_spans) if u.y == 1 else None
            res = X.explain(u.Content, predict, methods=methods, n_samples=a.samples, seed=a.seed)
            stab = {}
            if j < a.stability_units:
                res2 = X.explain(u.Content, predict, methods=methods, n_samples=a.samples, seed=a.seed + 1,
                                 with_faithfulness=False)
                stab = {m: X.agreement(res["results"][m]["weights"], res2["results"][m]["weights"])["spearman"]
                        for m in methods}
            for meth in methods:
                r = res["results"][meth]
                f = r["faithfulness"]
                pl = plausibility(r["weights"], mask)
                rows.append({"model": mname, "method": meth, "doc": int(u.doc), "gold": int(u.y),
                             "review_group": u.review_group, "n_words": res["n_words"], "score": r["score"],
                             "constant": bool(np.allclose(r["weights"], 0)),
                             "comp": f["comprehensiveness"], "comp_random": f["comprehensiveness_random"],
                             "suff": f["sufficiency"], "suff_random": f["sufficiency_random"],
                             "local_r2": r.get("local_r2"), "exact": r.get("exact"),
                             "ap": pl.get("ap"), "r_precision": pl.get("r_precision"),
                             "base_rate": pl.get("base_rate"),
                             "lime_shap_spearman": (res.get("agreement") or {}).get("spearman"),
                             "lime_shap_top5": (res.get("agreement") or {}).get("topk_overlap"),
                             "seed_spearman": stab.get(meth), "seconds": r["seconds"]})
        print(f"{mname}: {len(units)} units in {time.perf_counter() - t0:.0f} s")
    per = pd.DataFrame(rows)
    per.to_csv(a.out / "per_unit.csv", index=False)

    summ = []
    for (mname, meth), g in per.groupby(["model", "method"], sort=False):
        live = g[~g.constant]
        rec = {"model": mname, "method": meth, "units": len(g), "explained (non-constant)": len(live)}
        for col in ("comp", "comp_random", "suff", "suff_random", "ap", "base_rate", "r_precision",
                    "local_r2", "lime_shap_spearman", "lime_shap_top5", "seed_spearman"):
            m, lo, hi = ci(live[col].astype(float))
            rec[col] = None if np.isnan(m) else round(m, 3)
            if col in ("comp", "suff", "ap"):
                rec[col + "_ci"] = None if np.isnan(m) else f"[{lo:.3f}, {hi:.3f}]"
        rec["better_than_random"] = round(float(((live.comp > live.comp_random) & (live.suff < live.suff_random)).mean()), 3) if len(live) else None
        rec["plausibility_units"] = int(live.ap.notna().sum())
        rec["sec_per_unit"] = round(float(g.seconds.mean()), 2)
        summ.append(rec)
    summary = pd.DataFrame(summ)
    summary.to_csv(a.out / "summary.csv", index=False)

    cc = {}
    if a.crosscheck:
        sent = pd.read_csv(HERE / "data" / "AgriSignal_Battambang_sentence_annotations.csv", usecols=["text"]).text
        short = [s for s in sent.dropna().astype(str) if 6 <= X.text_features(s).m <= 10][:20]
        cc = {name: crosscheck(p, short) for name, p in preds.items() if name in ("tfidf",)}
        (a.out / "crosscheck.json").write_text(json.dumps(cc, indent=2))

    lines = ["# Explanation evaluation (LIME / Kernel SHAP)", "",
             f"Units: {len(units)} stratified from the 996 Battambang units (seed {a.seed}); "
             f"{a.samples} perturbations per explanation; stability on {min(a.stability_units, len(units))} units.",
             "Models trained on these units (TF-IDF, H1): explanations describe the fitted models.", "",
             md_table(summary), ""]
    if "tfidf" in preds:
        import joblib
        pipe = joblib.load(HERE / "models" / "tfidf_verify.joblib")["pipeline"]
        names, coef = np.asarray(pipe[0].get_feature_names_out()), pipe[-1].coef_[0]
        o = np.argsort(coef)
        lines += ["## Global terms of the TF-IDF model (exact: linear coefficients)", "",
                  "Positive: " + ", ".join(f"{names[i]} ({coef[i]:+.2f})" for i in o[::-1][:30]), "",
                  "Negative: " + ", ".join(f"{names[i]} ({coef[i]:+.2f})" for i in o[:30]), ""]
    if cc:
        lines += ["## Cross-check with the reference packages", "", "```json", json.dumps(cc, indent=2), "```", ""]
    (a.out / "EXPLAIN_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string(index=False))
    if cc:
        print(json.dumps(cc, indent=2))


if __name__ == "__main__":
    main()
