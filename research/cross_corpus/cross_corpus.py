"""Out-of-domain evaluation: rules (R0 generic, R1 +Battambang lexicon) and TF-IDF S0 on VAAS news,
plus Battambang<->VAAS transfer. Bootstrap CIs over articles / interviews."""
import sys, json, time
from pathlib import Path
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "research"))
import numpy as np, pandas as pd
from benchmark_v35 import load, metrics, cluster_bootstrap, rule_predictions, paired_f1_difference
from agrisignal.semantic_classifier import make_model  # noqa
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline, make_union

D = REPO / "research" / "data"
bat = load(D / "AgriSignal_Battambang_semantic_evaluation_pool.csv", D / "STARFARM_gold_verify_semantic_996.csv")
vaas = load(D / "VAAS/AgriSignal_VAAS_semantic_evaluation_pool.csv", D / "VAAS/STARFARM_gold_verify_VAAS_11493.csv")
vaas["grp"] = vaas["article_id"].astype(str); bat["grp"] = bat["Source"].astype(str)
lex = json.loads((REPO / "agrisignal/lexicons/battambang.json").read_text(encoding="utf-8"))

def tfidf():
    return make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))

rows, preds = [], {}
def rec(corpus, sid, name, df, pred, score=None, secs=0.0):
    y = df.y.to_numpy(); g = df.grp.to_numpy()
    m = metrics(y, pred, score); m.update(cluster_bootstrap(y, pred, g, n=1000))
    rows.append(dict(corpus=corpus, id=sid, solution=name, n=len(y), pos=int(y.sum()), seconds=round(secs, 1), **m))
    preds[(corpus, sid)] = pred
    print(corpus, sid, f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} {m['f1_ci']}", flush=True)

for corpus, df in (("Battambang", bat), ("VAAS", vaas)):
    y = df.y.to_numpy()
    rec(corpus, "B0", "Always positive", df, np.ones(len(df), int))
    p0, _, s0 = rule_predictions(df, None);  rec(corpus, "R0", "Rules, generic lexicon", df, p0, secs=s0)
    p1, _, s1 = rule_predictions(df, lex);   rec(corpus, "R1", "Rules + Battambang lexicon", df, p1, secs=s1)
    # in-domain TF-IDF, grouped CV
    prob = np.zeros(len(df))
    for tr, te in GroupKFold(5).split(df.Content, y, df.grp):
        prob[te] = tfidf().fit(df.Content.iloc[tr], y[tr]).predict_proba(df.Content.iloc[te])[:, 1]
    rec(corpus, "S0-cv", "TF-IDF LR, grouped 5-fold CV (in-domain)", df, (prob >= .5).astype(int), prob)
    rec(corpus, "R1|S0-cv", "R1 OR TF-IDF (in-domain)", df, ((prob >= .5) | (p1 == 1)).astype(int))
# transfer
for src, tgt, sname, tname in ((bat, vaas, "Battambang", "VAAS"), (vaas, bat, "VAAS", "Battambang")):
    m = tfidf().fit(src.Content, src.y); prob = m.predict_proba(tgt.Content)[:, 1]
    rec(tname, f"S0-from-{sname}", f"TF-IDF LR trained on {sname} only", tgt, (prob >= .5).astype(int), prob)
    r1 = preds[(tname, "R1")]
    rec(tname, f"R1|S0-from-{sname}", f"R1 OR TF-IDF trained on {sname}", tgt, ((prob >= .5) | (r1 == 1)).astype(int))

res = pd.DataFrame(rows); res.to_csv(OUT / "cross_corpus_results.csv", index=False)
# paired diffs on VAAS
y = vaas.y.to_numpy(); g = vaas.grp.to_numpy()
for a, b in (("R1", "R0"), ("S0-cv", "R1"), ("R1|S0-cv", "S0-cv")):
    print("VAAS", a, "-", b, paired_f1_difference(y, preds[("VAAS", a)], preds[("VAAS", b)], g, n=1000))
# VAAS per label category for R1
v = vaas.assign(r1=preds[("VAAS", "R1")])
cat = pd.read_csv(D / "VAAS/AgriSignal_VAAS_unit_annotations.csv", usecols=["label_category"])
v["cat"] = cat.label_category.values
print(v.groupby("cat").agg(n=("y", "size"), gold_pos=("y", "mean"), r1_pos=("r1", "mean")).round(3))
v[["unit_id", "cat", "y", "r1", "Content"]].to_csv(OUT / "vaas_r1_predictions.csv", index=False)
