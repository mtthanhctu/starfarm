"""Case study: VERIFY + emergence on all 11,493 VAAS units (dated 2021-2025), open vocabulary."""
import sys, json, time
from pathlib import Path
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2]); sys.path.insert(0, str(REPO))
import pandas as pd
from agrisignal.agri_signal_engine import Settings, mine
D = REPO / "research" / "data" / "VAAS"
pool = pd.read_csv(D / "AgriSignal_VAAS_semantic_evaluation_pool.csv", dtype=str, keep_default_na=False)
t = time.time()
res = mine(pool, "Content", Settings(top_n=10**6, use_st=False, semantic_budget=0, min_adoption=2, open_vocab=True),
           date_col="date", src_col="article_id", log=lambda _: None)
secs = time.time() - t
f = res[4]["_feats"]
print(f"{len(pool)} units, {len(f)} candidates, {int(f.verify_eligible.sum())} VERIFY, {secs:.1f} s")
v = f[f.verify_eligible.eq(1)]
g = (v.groupby(v.practice.str.lower())
       .agg(units=("doc", "nunique"), articles=("source", "nunique"), first=("period", "min"), last=("period", "max"),
            emergence=("emergence_pct", "max"), growth=("pct_growth", "max"), novelty=("pct_novelty", "max"),
            stage=("adoption_name", lambda x: x.value_counts().index[0]))
       .query("articles >= 3").sort_values(["emergence", "articles"], ascending=False))
g.head(25).to_csv(OUT / "vaas_emerging_verified_top25.csv")
print(g.head(25).to_string())
print(f.period.astype(str).str[:4].value_counts().sort_index().to_dict())
