"""YouTube corpus (24 videos, 1,238 passages, ASR + machine translation): what the rules verify.
The YouTube labels are SILVER (rules VERIFY or learned screen p >= 0.5), so agreement with them is
descriptive only; accuracy needs the human labels of the 150-passage agreement sample."""
import sys, json
from pathlib import Path
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2]); sys.path.insert(0, str(REPO))
import numpy as np, pandas as pd
from agrisignal.agri_signal_engine import Settings, mine
D = REPO / "research/data/YouTube"
pool = pd.read_csv(D / "AgriSignal_YouTube_semantic_evaluation_pool.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
silver = pd.read_csv(D / "STARFARM_silver_verify_YouTube_1238.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
lex = json.loads((REPO / "agrisignal/lexicons/battambang.json").read_text(encoding="utf-8"))
rows, keep = [], {}
for sid, ov in (("R1", False), ("R1+open", True)):
    _, _, _, _, info = mine(pool, "Content", Settings(top_n=10**6, use_st=False, semantic_budget=0, min_adoption=2,
                            open_vocab=ov), src_col="Source", lexicon_extra=lex, log=lambda _: None)
    f = info["_feats"]; p = np.zeros(len(pool), int); p[f.loc[f.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
    s = silver.gold_verify.astype(int).to_numpy()
    rows.append(dict(system=sid, verified_passages=int(p.sum()), share=round(p.mean(), 3),
                     videos_with_verified=int(pool.Source[p == 1].nunique()),
                     agree_with_silver=round(float((p == s).mean()), 3), silver_positive=int(s.sum())))
    keep[sid] = (p, f)
pd.DataFrame(rows).to_csv(OUT / "youtube_rules_summary.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
p, f = keep["R1+open"]
v = f[f.verify_eligible.eq(1)]
top = v.practice.str.lower().value_counts().head(20)
print(top.to_string()); top.to_csv(OUT / "youtube_verified_practices_top20.csv")
ex = v.drop_duplicates("doc").sample(min(8, len(v)), random_state=1)[["practice", "implemented_cue", "marked"]]
ex.to_csv(OUT / "youtube_verified_examples.csv", index=False); print(ex.to_string()[:2500])
