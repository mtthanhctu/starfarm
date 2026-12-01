import pandas as pd, numpy as np
u=pd.read_csv("research/data/VAAS/AgriSignal_VAAS_unit_annotations.csv",usecols=["unit_id","article_id"])
arts=np.array(sorted(u.article_id.astype(str).unique()))
rng=np.random.default_rng(20261129); rng.shuffle(arts)
dev=set(arts[:len(arts)//2])
u["split"]=np.where(u.article_id.astype(str).isin(dev),"dev","test")
u.to_csv("research/data/VAAS/vaas_article_split_20261129.csv",index=False)
print(u.split.value_counts(), u.groupby("split").article_id.nunique())
