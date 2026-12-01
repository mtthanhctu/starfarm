"""Score the 150-unit agreement samples (Battambang, VAAS, YouTube) as soon as labels come back.

    uv run python research/agreement_sample/score_agreement.py COORD_DIR OUT_DIR

COORD_DIR holds the three coordinator workbooks from the Drive folder STARFARM-150examples:
  Battambang_gold996_and_kappa_coordinator.xlsx, VAAS_gold11493_and_kappa_coordinator.xlsx,
  YouTube_agreement_sample_coordinator.xlsx
with the annotators' 0/1 pasted into the Sample_key sheet (annotator_2 (Raphaëlle); annotator_1 for YouTube).

Output (OUT_DIR):
  agreement_kappa.csv     Cohen's kappa for every pair of label sources that both cover a unit
                          (file, auto_blind, auto_codebook, annotator_1, annotator_2), Set A and all.
  system_vs_reference.csv P / R / F1 of R0, R1, R0+open, R1+open against each reference, on the sample
                          and RE-WEIGHTED to the corpus (Battambang and VAAS samples are stratified by
                          the file label: 50 positives + 100 negatives, so unweighted precision is biased).
  sample_predictions.csv  every sampled unit with its labels and system predictions.

Reference used for the paper: the adjudicated human label = annotator_2 when only one human labelled,
or the agreed label of annotator_1 and annotator_2 (disagreements listed for adjudication).
Until humans have labelled, the script reports the file and the automatic (LLM) blind labels only,
and says so in a `reference_kind` column.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from agrisignal.agri_signal_engine import Settings, mine  # noqa: E402

D = REPO / "research" / "data"
LEX = json.loads((REPO / "agrisignal" / "lexicons" / "battambang.json").read_text(encoding="utf-8"))
SYSTEMS = (("R0", False, None), ("R1", False, LEX), ("R0+open", True, None), ("R1+open", True, LEX))
POP = {"Battambang": (504, 492), "VAAS": (1968, 9525)}   # file positives / negatives in the corpus
TEST_ONLY = "--all-vaas" not in sys.argv


def sample_key(path: Path) -> pd.DataFrame:
    import openpyxl
    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True)["Sample_key"].iter_rows(values_only=True))
    head = [str(h) if h is not None else f"col{i}" for i, h in enumerate(rows[0])]
    df = pd.DataFrame([list(r) + [None] * (len(head) - len(r)) for r in rows[1:]], columns=head)
    df = df[df.sample_id.astype(str).str.match(r"^[SVY]\d{3}$")].copy()
    ren = {c: "annotator_2" for c in df.columns if c.startswith("annotator_2")}
    return df.rename(columns=ren)


def as01(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s.astype(str).str.strip().replace({"None": None, "nan": None, "": None}), errors="coerce")
    return v.where(v.isin([0, 1]))


def kappa(a: pd.Series, b: pd.Series) -> tuple[int, float, float]:
    m = a.notna() & b.notna()
    if m.sum() == 0:
        return 0, np.nan, np.nan
    x, y = a[m].astype(int), b[m].astype(int)
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return int(m.sum()), po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def rules(df: pd.DataFrame, text: str, src: str) -> dict:
    out = {}
    for sid, ov, lx in SYSTEMS:
        _, _, _, _, info = mine(df, text, Settings(top_n=10**6, use_st=False, semantic_budget=0, min_adoption=2,
                                                   open_vocab=ov), src_col=src, lexicon_extra=lx, log=lambda _: None)
        f = info.get("_feats", pd.DataFrame())
        p = np.zeros(len(df), int)
        if not f.empty:
            p[f.loc[f.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
        out[sid] = p
    return out


def prf(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    tp, fp, fn = (w * ((p == 1) & (y == 1))).sum(), (w * ((p == 1) & (y == 0))).sum(), (w * ((p == 0) & (y == 1))).sum()
    pr = tp / (tp + fp) if tp + fp else np.nan
    rc = tp / (tp + fn) if tp + fn else np.nan
    return pr, rc, (2 * pr * rc / (pr + rc) if pr and rc else np.nan)


def corpus(name: str, coord: Path):
    key = sample_key(coord)
    if name == "Battambang":
        pool = pd.read_csv(D / "AgriSignal_Battambang_semantic_evaluation_pool.csv", dtype=str, keep_default_na=False)
        key["row"] = pd.to_numeric(key.unit_doc_id).astype(int)
        preds = rules(pool, "Content", "Source")
    elif name == "VAAS":
        pool = pd.read_csv(D / "VAAS/AgriSignal_VAAS_semantic_evaluation_pool.csv", dtype=str, keep_default_na=False)
        idx = {u: i for i, u in enumerate(pool.unit_id)}
        key["row"] = key.unit_id.map(idx)
        preds = rules(pool, "Content", "Source")
        # The open-vocabulary rules were written on the VAAS dev articles: score only test articles.
        split = pd.read_csv(D / "VAAS/vaas_article_split_20261129.csv", dtype=str)
        key["split"] = key.unit_id.map(dict(zip(split.unit_id, split.split)))
        if TEST_ONLY:
            key = key[key.split.eq("test")].copy()
    else:
        pool = pd.read_csv(D / "YouTube/AgriSignal_YouTube_semantic_evaluation_pool.csv", dtype=str,
                           keep_default_na=False, encoding="utf-8-sig")
        idx = {u: i for i, u in enumerate(pool.unit_id)}
        key["row"] = key.unit_id.map(idx)
        preds = rules(pool, "Content", "Source")
    key = key[key.row.notna()].copy()
    key["row"] = key.row.astype(int)
    for sid in preds:
        key[sid] = preds[sid][key.row.to_numpy()]
    labels = {c: as01(key[c]) for c in ("file_label", "auto_blind", "auto_codebook", "annotator_1", "annotator_2",
                                         "auto_screen", "auto_rules") if c in key.columns}
    for c, v in labels.items():
        key[c] = v
    human = [c for c in ("annotator_1", "annotator_2") if c in labels and labels[c].notna().any()]
    if len(human) == 2:
        both = key[human[0]].notna() & key[human[1]].notna()
        key["human"] = key[human[0]].where(both & (key[human[0]] == key[human[1]]))
        key["needs_adjudication"] = both & (key[human[0]] != key[human[1]])
    elif len(human) == 1:
        key["human"] = key[human[0]]
    kap = []
    srcs = [c for c in ("file_label", "auto_blind", "auto_codebook", "annotator_1", "annotator_2", "human",
                        "auto_screen", "auto_rules") if c in key.columns]
    for i, a in enumerate(srcs):
        for b in srcs[i + 1:]:
            for subset, m in (("Set A", key.set.eq("A")), ("All", key.set.notna())):
                n, po, k = kappa(key.loc[m, a], key.loc[m, b])
                if n:
                    kap.append(dict(corpus=name, pair=f"{a} vs {b}", subset=subset, n=n,
                                    observed=round(po, 3), kappa=round(k, 3)))
    res = []
    for ref in [c for c in ("human", "file_label", "auto_blind", "auto_codebook") if c in key.columns]:
        m = key[ref].notna()
        if not m.any():
            continue
        y = key.loc[m, ref].astype(int).to_numpy()
        w = None
        if name in POP and "file_label" in key.columns:
            fl = key.loc[m, "file_label"].astype(int).to_numpy()
            npos, nneg = int((fl == 1).sum()), int((fl == 0).sum())   # strata sizes among the scored units
            w = np.where(fl == 1, POP[name][0] / max(npos, 1), POP[name][1] / max(nneg, 1))
        for sid, *_ in SYSTEMS:
            p = key.loc[m, sid].to_numpy()
            pr, rc, f1 = prf(y, p)
            row = dict(corpus=name, reference=ref, reference_kind="human" if ref == "human" else
                       ("automatic (LLM, blind)" if ref.startswith("auto") else "file"),
                       system=sid, n=int(m.sum()), precision=pr, recall=rc, f1=f1)
            if w is not None:
                row.update(zip(("precision_weighted", "recall_weighted", "f1_weighted"), prf(y, p, w)))
            res.append(row)
    key.insert(0, "corpus", name)
    return pd.DataFrame(kap), pd.DataFrame(res), key


def main():
    coord, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    files = {"Battambang": "Battambang_gold996_and_kappa_coordinator.xlsx",
             "VAAS": "VAAS_gold11493_and_kappa_coordinator.xlsx",
             "YouTube": "YouTube_agreement_sample_coordinator.xlsx"}
    K, R, S = [], [], []
    for name, fn in files.items():
        if not (coord / fn).exists():
            print(f"[skip] {fn} not found")
            continue
        k, r, s = corpus(name, coord / fn)
        K.append(k); R.append(r); S.append(s)
        print(f"{name}: {len(s)} units; human labels: "
              f"{int(s.get('human', pd.Series(dtype=float)).notna().sum()) if 'human' in s else 0}")
    pd.concat(K).to_csv(out / "agreement_kappa.csv", index=False)
    pd.concat(R).round(3).to_csv(out / "system_vs_reference.csv", index=False)
    keep = ["corpus", "sample_id", "set"] + [c for c in pd.concat(S).columns if c in (
        "unit_doc_id", "unit_id", "stratum", "file_label", "auto_blind", "auto_codebook", "annotator_1", "annotator_2",
        "human", "needs_adjudication", "R0", "R1", "R0+open", "R1+open")]
    pd.concat(S)[keep].to_csv(out / "sample_predictions.csv", index=False)
    print(pd.concat(K).to_string(index=False))
    print(pd.concat(R).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
