"""R1+open on ALL VAAS units (comparable with the team's 5-fold CV table) and error breakdown on VAAS test."""
import sys, json
from pathlib import Path
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2]); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "research"))
import numpy as np, pandas as pd
from benchmark_v35 import load, metrics, cluster_bootstrap
from agrisignal.agri_signal_engine import Settings, mine
D = REPO / "research/data"; lex = json.loads((REPO / "agrisignal/lexicons/battambang.json").read_text())
v = load(D / "VAAS/AgriSignal_VAAS_semantic_evaluation_pool.csv", D / "VAAS/STARFARM_gold_verify_VAAS_11493.csv")
cat = pd.read_csv(D / "VAAS/AgriSignal_VAAS_unit_annotations.csv", usecols=["label_category"]).label_category.values
split = pd.read_csv(D / "VAAS/vaas_article_split_20261129.csv").split.values
_, _, _, _, info = mine(v, "Content", Settings(top_n=10**6, use_st=False, semantic_budget=0, min_adoption=2, open_vocab=True),
                        src_col="Source", lexicon_extra=lex, log=lambda _: None)
f = info["_feats"]; p = np.zeros(len(v), int); p[f.loc[f.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
m = metrics(v.y.to_numpy(), p); m.update(cluster_bootstrap(v.y.to_numpy(), p, v.article_id.astype(str).to_numpy()))
print("ALL VAAS R1+open", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in m.items()})
t = pd.DataFrame({"y": v.y, "p": p, "cat": cat})[split == "test"]
rate = t.groupby("cat").p.mean().round(3); fp = t[(t.p == 1) & (t.y == 0)].cat.value_counts(normalize=True).round(3)
print("pass rate by category (test):", rate.to_dict()); print("FP share (test):", fp.to_dict(), "n FP", int(((t.p == 1) & (t.y == 0)).sum()))
pd.DataFrame([dict(corpus="VAAS all", **m)]).to_csv(OUT / "vaas_all_r1open.csv", index=False)
