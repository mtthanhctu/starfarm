"""Smoke test of research/benchmark_ner_lexicon.py with the keyword stand-in for GLiNER2."""
import tempfile
from pathlib import Path

import pandas as pd

from research import benchmark_ner_lexicon as exp


def test_fake_run_writes_all_solutions():
    out = Path(tempfile.mkdtemp())
    assert exp.main(["--fake", "--limit", "80", "--folds", "3", "--out", str(out)]) == 0
    res = pd.read_csv(next(out.glob("ner_lexicon_results_fake_80.csv")))
    assert set(res.id) == {"R0", "R1", "N1", "N1-cf", "N2"}
    assert res.loc[res.id == "N1", "f1_minus_R1"].iloc[0].startswith(("+", "-"))


def test_clean_rejects_generic_terms():
    assert exp.clean("rice") is None and exp.clean("12,5 %") is None
    assert exp.clean(" Sen Kro Ob, ") == "Sen Kro Ob"
