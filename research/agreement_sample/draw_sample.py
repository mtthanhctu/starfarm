"""Draw the 100-unit agreement sample from the Battambang gold file (seed 20261113).

    uv run python research/agreement_sample/draw_sample.py
Writes data/all_units.csv (996 units with label family) and data/sample.csv (100 units, Set A = S001-S050).
"""
import hashlib
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "data"
p = pd.read_csv(ROOT / "research/data/AgriSignal_Battambang_semantic_evaluation_pool.csv")
g = pd.read_csv(ROOT / "research/data/STARFARM_gold_verify_semantic_996.csv")
h = lambda t: hashlib.sha256(unicodedata.normalize("NFC", str(t)).strip().encode()).hexdigest()  # noqa: E731
assert all(h(a) == b for a, b in zip(p.Content, g.text_sha256)), "label file does not match the pool"
p["doc"] = g["doc"]; p["gold"] = g.gold_verify.astype(int); p["note"] = g.annotator_notes
p["family"] = p.note.str.split(";").str[0].str.strip()
p["confidence"] = p.note.str.extract(r"confidence=(\w+)")[0]
p["interview"] = p.Source
elig = p[p.Content.str.len() >= 80].copy()           # very short lines are trivially negative
rng = np.random.default_rng(20261113)


def draw(df, n):
    fam = df.family.value_counts()
    alloc = (fam / fam.sum() * n).round().astype(int)
    for f in fam.index:
        if fam[f] >= 5 and alloc[f] == 0:
            alloc[f] = 1
    while alloc.sum() > n:
        alloc[alloc.idxmax()] -= 1
    while alloc.sum() < n:
        alloc[alloc.idxmax()] += 1
    picks = []
    for f, k in alloc.items():
        sub = df[df.family == f].sample(frac=1, random_state=int(rng.integers(1e9)))
        sub = sub.assign(r=sub.groupby("interview").cumcount()).sort_values("r", kind="stable")
        picks.append(sub.head(k))
    return pd.concat(picks)


def split(df):
    df = df.sample(frac=1, random_state=int(rng.integers(1e9))).sort_values("family", kind="stable")
    df["set"] = ["A" if i % 2 == 0 else "B" for i in range(len(df))]
    return df


pos = draw(elig[elig.gold == 1], 50)
neg = draw(elig[elig.gold == 0], 50)
s = pd.concat([split(pos), split(neg)]).sample(frac=1, random_state=7)
s = pd.concat([s[s.set == "A"], s[s.set == "B"]]).reset_index(drop=True)
s["sample_id"] = [f"S{i + 1:03d}" for i in range(len(s))]
OUT.mkdir(exist_ok=True)
p.to_csv(OUT / "all_units.csv", index=False, encoding="utf-8-sig")
s.drop(columns="r").to_csv(OUT / "sample.csv", index=False, encoding="utf-8-sig")
print(len(s), "units;", s.gold.value_counts().to_dict(), "; interviews", s.interview.nunique())
