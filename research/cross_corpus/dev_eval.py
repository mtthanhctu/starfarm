"""Evaluate rules with/without open_vocab on VAAS split (dev|test) and Battambang."""
import sys, json, time
from pathlib import Path
REPO = Path(sys.argv[1]); SPLIT = sys.argv[2]; OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else None
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "research"))
import numpy as np, pandas as pd
from benchmark_v35 import load, metrics, cluster_bootstrap
from agrisignal.agri_signal_engine import Settings, mine
D = REPO / "research" / "data"
lex = json.loads((REPO / "agrisignal/lexicons/battambang.json").read_text(encoding="utf-8"))
def rules(df, open_vocab, lexx=lex):
    _, _, _, _, info = mine(df, "Content", Settings(top_n=10**6, use_st=False, semantic_budget=0, min_adoption=2,
                            open_vocab=open_vocab), src_col="Source", lexicon_extra=lexx, log=lambda _: None)
    f = info.get("_feats", pd.DataFrame()); pred = np.zeros(len(df), int)
    if not f.empty: pred[f.loc[f.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
    return pred, f
vaas = load(D / "VAAS/AgriSignal_VAAS_semantic_evaluation_pool.csv", D / "VAAS/STARFARM_gold_verify_VAAS_11493.csv")
sp = pd.read_csv(D / "VAAS/vaas_article_split_20261129.csv")
assert (sp.unit_id.astype(str).values == vaas.unit_id.astype(str).values).all()
v = vaas[sp.split.values == SPLIT].reset_index(drop=True); v["grp"] = v.article_id.astype(str)
bat = load(D / "AgriSignal_Battambang_semantic_evaluation_pool.csv", D / "STARFARM_gold_verify_semantic_996.csv"); bat["grp"] = bat.Source
rows = []
for name, df in ((f"VAAS-{SPLIT}", v), ("Battambang", bat)):
    for sid, ov, lx in (("R0", False, None), ("R1", False, lex), ("R0+open", True, None), ("R1+open", True, lex)):
        t = time.time(); p, f = rules(df, ov, lx); s = time.time() - t
        m = metrics(df.y.to_numpy(), p); m.update(cluster_bootstrap(df.y.to_numpy(), p, df.grp.to_numpy(), n=1000))
        rows.append(dict(corpus=name, id=sid, n=len(df), seconds=round(s, 1), **m))
        print(f"{name:12s} {sid:8s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} {m['f1_ci']} ({s:.0f}s)", flush=True)
        if OUT is not None and sid == "R1+open":
            df.assign(pred=p)[["unit_id", "y", "pred", "Content"]].to_csv(OUT / f"pred_{name}_{sid}.csv", index=False)
            f.to_pickle(OUT / f"feats_{name}_{sid}.pkl")
if OUT is not None:
    pd.DataFrame(rows).to_csv(OUT / f"rules_{SPLIT}.csv", index=False)
