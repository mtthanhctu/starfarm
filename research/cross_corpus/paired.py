import sys, json; from pathlib import Path
REPO=Path(sys.argv[1]); OUT=Path(sys.argv[2]); sys.path.insert(0,str(REPO)); sys.path.insert(0,str(REPO/"research"))
import numpy as np, pandas as pd
from benchmark_v35 import load, paired_f1_difference
from agrisignal.agri_signal_engine import Settings, mine
D=REPO/"research"/"data"; lex=json.loads((REPO/"agrisignal/lexicons/battambang.json").read_text())
def rules(df, ov, lx):
    _,_,_,_,info=mine(df,"Content",Settings(top_n=10**6,use_st=False,semantic_budget=0,min_adoption=2,open_vocab=ov),src_col="Source",lexicon_extra=lx,log=lambda _:None)
    f=info["_feats"]; p=np.zeros(len(df),int); p[f.loc[f.verify_eligible.eq(1),"doc"].astype(int).unique()]=1; return p
v=load(D/"VAAS/AgriSignal_VAAS_semantic_evaluation_pool.csv",D/"VAAS/STARFARM_gold_verify_VAAS_11493.csv")
s=pd.read_csv(D/"VAAS/vaas_article_split_20261129.csv").split.values; t=v[s=="test"].reset_index(drop=True)
b=load(D/"AgriSignal_Battambang_semantic_evaluation_pool.csv",D/"STARFARM_gold_verify_semantic_996.csv")
rows=[]
for name,df,g in (("VAAS-test",t,t.article_id.astype(str).values),("Battambang",b,b.Source.values)):
    P={k:rules(df,ov,lx) for k,ov,lx in (("R0",False,None),("R1",False,lex),("R0+open",True,None),("R1+open",True,lex))}
    for a,c in (("R1+open","R1"),("R0+open","R0"),("R0+open","R1"),("R1+open","R0+open")):
        m,lo,hi=paired_f1_difference(df.y.to_numpy(),P[a],P[c],g,n=2000); rows.append(dict(corpus=name,comparison=f"{a} - {c}",mean=round(m,3),ci_low=round(lo,3),ci_high=round(hi,3)))
        print(name,a,"-",c,round(m,3),[round(lo,3),round(hi,3)],flush=True)
pd.DataFrame(rows).to_csv(OUT/"paired_rules.csv",index=False)
