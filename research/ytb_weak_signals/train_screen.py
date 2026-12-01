"""Learned screen for the YouTube weak signals: S2 (TF-IDF word 1-2 + char_wb 3-5, logistic regression),
the setting of code/best_run.py, trained on the English gold units of VAAS (11,493) + Battambang (996)."""
import sys, hashlib, unicodedata
import numpy as np, pandas as pd, joblib
from pathlib import Path
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, f1_score, recall_score
D = Path(sys.argv[1]); OUT = Path(sys.argv[2])
h = lambda t: hashlib.sha256(unicodedata.normalize("NFC", str(t)).strip().encode()).hexdigest()
def load(pool, gold, gcol):
    p = pd.read_csv(pool); g = pd.read_csv(gold)
    assert len(p) == len(g) and all(h(a) == b for a, b in zip(p.Content, g.text_sha256)), pool
    return pd.DataFrame({"text": p.Content.astype(str), "y": g.gold_verify.astype(int), "group": p[gcol].astype(str)})
va = load(D/"VAAS/AgriSignal_VAAS_semantic_evaluation_pool.csv", D/"VAAS/STARFARM_gold_verify_VAAS_11493.csv", "article_id")
bb = load(D/"Battambang/AgriSignal_Battambang_semantic_evaluation_pool.csv", D/"Battambang/STARFARM_gold_verify_semantic_996.csv", "Source")
va["corpus"], bb["corpus"] = "VAAS", "Battambang"
def feats():
    return (TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=150000))
def fit(texts, y):
    w, c = feats(); X = hstack([w.fit_transform(texts), c.fit_transform(texts)]).tocsr()
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(X, y); return w, c, m
def prob(model, texts):
    w, c, m = model; return m.predict_proba(hstack([w.transform(texts), c.transform(texts)]).tocsr())[:, 1]
def rep(y, s, name):
    out = {"set": name, "n": int(len(y)), "pos_rate": round(float(y.mean()), 3), "auc": round(roc_auc_score(y, s), 3),
           "f1@0.5": round(f1_score(y, s >= .5), 3)}
    for t in (0.8, 0.9):
        k = s >= t
        out[f"n@{t}"] = int(k.sum()); out[f"precision@{t}"] = round(float(y[k].mean()) if k.any() else float("nan"), 3)
        out[f"recall@{t}"] = round(float(recall_score(y, k)), 3)
    print(out); return out
allc = pd.concat([va, bb], ignore_index=True)
rows = []
# 1) grouped 5-fold CV on the pooled training data (groups = article / interview)
oof = np.zeros(len(allc))
for tr, te in GroupKFold(5).split(allc, allc.y, allc.corpus + ":" + allc.group):
    oof[te] = prob(fit(allc.text.iloc[tr], allc.y.iloc[tr]), allc.text.iloc[te])
for cname in ("VAAS", "Battambang"):
    k = (allc.corpus == cname).values; rows.append(rep(allc.y.values[k], oof[k], f"CV pooled -> {cname}"))
rows.append(rep(allc.y.values, oof, "CV pooled -> all"))
# 2) cross-corpus transfer (a proxy for a new genre such as YouTube)
rows.append(rep(bb.y.values, prob(fit(va.text, va.y), bb.text), "train VAAS -> test Battambang"))
rows.append(rep(va.y.values, prob(fit(bb.text, bb.y), va.text), "train Battambang -> test VAAS"))
pd.DataFrame(rows).to_csv(OUT/"learned_screen_validation.csv", index=False)
final = fit(allc.text, allc.y)
joblib.dump({"model": final, "kind": "S2 tfidf word+char LR", "trained_on": "VAAS 11493 + Battambang 996 gold_verify"}, OUT/"screen_s2.joblib", compress=3)
print("saved")
