"""Domain adaptation: how many labelled VAAS-dev units does a learned screen need to beat
the open-vocabulary rules on VAAS-test? TF-IDF (word+char) LR, with and without R1+open
rule features (hybrid, H-tfidf), with and without the 996 Battambang units."""
import sys, json
from pathlib import Path
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "research"))
import numpy as np, pandas as pd, scipy.sparse as sp
from benchmark_v35 import load, cluster_bootstrap
from agrisignal.agri_signal_engine import Settings, mine
from agrisignal.semantic_classifier import rule_features
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_union
D = REPO / "research" / "data"
lex = json.loads((REPO / "agrisignal/lexicons/battambang.json").read_text(encoding="utf-8"))
vaas = load(D / "VAAS/AgriSignal_VAAS_semantic_evaluation_pool.csv", D / "VAAS/STARFARM_gold_verify_VAAS_11493.csv")
split = pd.read_csv(D / "VAAS/vaas_article_split_20261129.csv").split.values
bat = load(D / "AgriSignal_Battambang_semantic_evaluation_pool.csv", D / "STARFARM_gold_verify_semantic_996.csv")
def rules(df):
    _, _, _, _, info = mine(df, "Content", Settings(top_n=10**6, use_st=False, semantic_budget=0, min_adoption=2,
                            open_vocab=True), src_col="Source", lexicon_extra=lex, log=lambda _: None)
    f = info["_feats"]; pred = np.zeros(len(df), int); pred[f.loc[f.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
    return pred, rule_features(f, len(df))
dev = vaas[split == "dev"].reset_index(drop=True); test = vaas[split == "test"].reset_index(drop=True)
rp_dev, RF_dev = rules(dev); rp_test, RF_test = rules(test); rp_bat, RF_bat = rules(bat)
yt = test.y.to_numpy(); gt = test.article_id.astype(str).to_numpy()
vec = make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                 TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True))
rows = []
def evaluate(name, k, seed, prob, extra=None):
    pred = (prob >= .5).astype(int); orp = (pred | rp_test).astype(int)
    r = dict(setting=name, k=k, seed=seed, f1=f1_score(yt, pred), p=precision_score(yt, pred, zero_division=0),
             r=recall_score(yt, pred), auc=roc_auc_score(yt, prob), f1_or_rules=f1_score(yt, orp))
    rows.append(r)
r = dict(setting="rules R1+open", k=0, seed=0, f1=f1_score(yt, rp_test), p=precision_score(yt, rp_test),
         r=recall_score(yt, rp_test), auc=np.nan, f1_or_rules=f1_score(yt, rp_test)); rows.append(r)
arts = np.array(sorted(dev.article_id.astype(str).unique()))
for seed in range(5):
    rng = np.random.default_rng(seed); order = rng.permutation(arts)
    units = np.concatenate([np.flatnonzero(dev.article_id.astype(str).values == a) for a in order])
    for k in (0, 50, 100, 200, 400, 800, 1600, 3200, len(dev)):
        if k == len(dev) and seed > 0: continue
        idx = units[:k]
        for with_bat in (False, True):
            texts = list(dev.Content.iloc[idx]) + (list(bat.Content) if with_bat else [])
            y = np.r_[dev.y.to_numpy()[idx], bat.y.to_numpy() if with_bat else []].astype(int)
            RF = np.vstack([RF_dev[idx]] + ([RF_bat] if with_bat else []))
            if len(y) == 0 or len(set(y)) < 2: continue
            v = vec.fit(texts); X = v.transform(texts); Xt = v.transform(test.Content)
            base = f"{'VAAS-k + Battambang' if with_bat else 'VAAS-k'}"
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(X, y)
            evaluate(f"S0 TF-IDF | {base}", k, seed, m.predict_proba(Xt)[:, 1])
            Xh = sp.hstack([X, sp.csr_matrix(RF * 3)]).tocsr(); Xth = sp.hstack([Xt, sp.csr_matrix(RF_test * 3)]).tocsr()
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(Xh, y)
            evaluate(f"H-tfidf (TF-IDF + rule features) | {base}", k, seed, m.predict_proba(Xth)[:, 1])
    print("seed", seed, "done", flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "adaptation_curve_raw.csv", index=False)
agg = res.groupby(["setting", "k"]).agg(f1=("f1", "mean"), f1_sd=("f1", "std"), p=("p", "mean"), r=("r", "mean"),
                                         auc=("auc", "mean"), f1_or_rules=("f1_or_rules", "mean"), runs=("f1", "size")).round(3)
agg.to_csv(OUT / "adaptation_curve.csv"); print(agg.to_string())
