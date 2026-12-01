"""Draw the 100-unit VAAS agreement sample (seed 20261118).

    uv run python research/agreement_sample/draw_vaas_sample.py
50 units labelled 1 and 50 labelled 0 in STARFARM_gold_verify_VAAS_11493.csv; the negatives are stratified by the
file's label category (GN, NP, PL, ST, RT, NG; at least one unit per category with 5+ units); at most one unit per
article within each label; units of 80+ characters. Set A = V001-V050 (25 + 25).
"""
import hashlib
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "research/data/VAAS"
OUT = Path(__file__).resolve().parent / "data"
p = pd.read_csv(D / "AgriSignal_VAAS_semantic_evaluation_pool.csv")
g = pd.read_csv(D / "STARFARM_gold_verify_VAAS_11493.csv")
u = pd.read_csv(D / "AgriSignal_VAAS_unit_annotations.csv")
h = lambda t: hashlib.sha256(unicodedata.normalize("NFC", str(t)).strip().encode()).hexdigest()  # noqa: E731
assert all(h(a) == b for a, b in zip(p.Content, g.text_sha256)), "label file does not match the pool"
assert (u.unit_id == p.unit_id).all()
p["doc"] = g["doc"]; p["gold"] = g.gold_verify.astype(int); p["note"] = g.annotator_notes
p["category"] = u.label_category; p["confidence"] = u.label_confidence
p["practice_span"] = u.practice_span; p["adoption_cue_span"] = u.adoption_cue_span
elig = p[p.Content.str.len() >= 80].copy()
rng = np.random.default_rng(20261118)


def one_per_article(df, n):
    df = df.sample(frac=1, random_state=int(rng.integers(1e9)))
    return df.drop_duplicates("article_id").head(n)


pos = one_per_article(elig[elig.gold == 1], 50)
neg_pool = elig[(elig.gold == 0) & ~elig.article_id.isin(pos.article_id)]
cat = neg_pool.category.value_counts()
alloc = (cat / cat.sum() * 50).round().astype(int)
for c in cat.index:
    if cat[c] >= 5 and alloc[c] == 0:
        alloc[c] = 1
while alloc.sum() > 50:
    alloc[alloc.idxmax()] -= 1
while alloc.sum() < 50:
    alloc[alloc.idxmax()] += 1
neg = pd.concat([one_per_article(neg_pool[neg_pool.category == c], k) for c, k in alloc.items() if k])


def split(df):
    df = df.sample(frac=1, random_state=int(rng.integers(1e9))).sort_values("category", kind="stable")
    df["set"] = ["A" if i % 2 == 0 else "B" for i in range(len(df))]
    return df


s = pd.concat([split(pos), split(neg)]).sample(frac=1, random_state=7)
s = pd.concat([s[s.set == "A"], s[s.set == "B"]]).reset_index(drop=True)
s["sample_id"] = [f"V{i + 1:03d}" for i in range(len(s))]
OUT.mkdir(exist_ok=True)
s.to_csv(OUT / "vaas_sample.csv", index=False, encoding="utf-8-sig")
print(len(s), s.gold.value_counts().to_dict(), s.category.value_counts().to_dict(), "articles", s.article_id.nunique())
print("set A", s[s.set == "A"].gold.value_counts().to_dict())
