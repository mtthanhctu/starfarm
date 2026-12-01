"""Extend the Battambang and VAAS agreement samples from 50 + 50 to 50 positives + 100 negatives (request of 19 Nov 2026:
more negatives, to be closer to a realistic class balance).

    uv run python research/agreement_sample/extend_samples.py

The 100 units already drawn keep their ids (S001-S100, V001-V100), so labels already given stay valid. 50 negatives
are added (S101-S150, V101-V150) with the same rules as the first draw. The 150 units are then shown in a new random
order, so that the added units are not grouped at the end, and a new Set A (50 units: 17 positives + 33 negatives) is
taken for a first check; Set B is the other 100.
Writes data/sample150.csv and data/vaas_sample150.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"


def allocate(counts, n):
    alloc = (counts / counts.sum() * n).round().astype(int)
    for k in counts.index:
        if counts[k] >= 5 and alloc[k] == 0:
            alloc[k] = 1
    while alloc.sum() > n:
        alloc[alloc.idxmax()] -= 1
    while alloc.sum() < n:
        alloc[alloc.idxmax()] += 1
    return alloc


def reorder(s, strat, rng):
    """New display order; Set A = one third of every stratum (label x family/category)."""
    s = s.sample(frac=1, random_state=int(rng.integers(1e9))).sort_values(strat, kind="stable").reset_index(drop=True)
    s["set"] = ["A" if i % 3 == 0 else "B" for i in range(len(s))]
    a, b = s[s.set == "A"], s[s.set == "B"]
    return pd.concat([a.sample(frac=1, random_state=int(rng.integers(1e9))),
                      b.sample(frac=1, random_state=int(rng.integers(1e9)))]).reset_index(drop=True)


# ------------------------------------------------------------------ Battambang
rng = np.random.default_rng(20261119)
allu = pd.read_csv(DATA / "all_units.csv")
s = pd.read_csv(DATA / "sample.csv")
s["set_100"] = s["set"]
used_per_interview = s.interview.value_counts().to_dict()
pool = allu[(allu.Content.str.len() >= 80) & (allu.gold == 0) & ~allu.doc.isin(s.doc)]
picks = []
for fam, k in allocate(pool.family.value_counts(), 50).items():
    if k == 0:
        continue
    sub = pool[pool.family == fam].sample(frac=1, random_state=int(rng.integers(1e9)))
    sub = sub.assign(r=sub.groupby("interview").cumcount()).sort_values("r", kind="stable")
    got = []
    for _, r in sub.iterrows():
        if used_per_interview.get(r.interview, 0) >= 3:
            continue
        got.append(r); used_per_interview[r.interview] = used_per_interview.get(r.interview, 0) + 1
        if len(got) == k:
            break
    for _, r in sub.iterrows():                      # only if the cap leaves too few units in this family
        if len(got) == k:
            break
        if r.doc not in {x.doc for x in got}:
            got.append(r); used_per_interview[r.interview] = used_per_interview.get(r.interview, 0) + 1
    assert len(got) == k, fam
    picks.append(pd.DataFrame(got))
new = pd.concat(picks).drop(columns="r")
new["sample_id"] = [f"S{i:03d}" for i in range(101, 151)]
new["set_100"] = ""
s150 = pd.concat([s, new], ignore_index=True)
s150["strat"] = s150.gold.astype(str) + "|" + s150.family
s150 = reorder(s150, "strat", rng)
s150.to_csv(DATA / "sample150.csv", index=False, encoding="utf-8-sig")
print("Battambang", len(s150), s150.gold.value_counts().to_dict(), "Set A", s150[s150.set == "A"].gold.value_counts().to_dict(),
      "interviews", s150.interview.nunique(), "max/interview", s150.interview.value_counts().max())

# ------------------------------------------------------------------ VAAS
rng = np.random.default_rng(20261119 + 1)
D = ROOT / "research/data/VAAS"
p = pd.read_csv(D / "AgriSignal_VAAS_semantic_evaluation_pool.csv")
g = pd.read_csv(D / "STARFARM_gold_verify_VAAS_11493.csv")
u = pd.read_csv(D / "AgriSignal_VAAS_unit_annotations.csv")
p["doc"] = g["doc"]; p["gold"] = g.gold_verify.astype(int); p["note"] = g.annotator_notes
p["category"] = u.label_category; p["confidence"] = u.label_confidence
p["practice_span"] = u.practice_span; p["adoption_cue_span"] = u.adoption_cue_span
v = pd.read_csv(DATA / "vaas_sample.csv")
v["set_100"] = v["set"]
pool = p[(p.Content.str.len() >= 80) & (p.gold == 0) & ~p.article_id.isin(v.article_id)]
picks = []
for cat, k in allocate(pool.category.value_counts(), 50).items():
    if k:
        sub = pool[pool.category == cat].sample(frac=1, random_state=int(rng.integers(1e9)))
        sub = sub[~sub.article_id.isin(pd.concat(picks).article_id if picks else [])]
        picks.append(sub.drop_duplicates("article_id").head(k))
new = pd.concat(picks)
assert len(new) == 50 and new.article_id.is_unique
new["sample_id"] = [f"V{i:03d}" for i in range(101, 151)]
new["set_100"] = ""
v150 = pd.concat([v, new], ignore_index=True)
v150["strat"] = v150.gold.astype(str) + "|" + v150.category
v150 = reorder(v150, "strat", rng)
v150.to_csv(DATA / "vaas_sample150.csv", index=False, encoding="utf-8-sig")
print("VAAS", len(v150), v150.gold.value_counts().to_dict(), "Set A", v150[v150.set == "A"].gold.value_counts().to_dict(),
      "articles", v150.article_id.nunique(), "new categories", new.category.value_counts().to_dict())
