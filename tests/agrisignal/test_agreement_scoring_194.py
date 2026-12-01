"""1.9.4: research/agreement_sample/score_agreement.py helpers."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("score_agreement", ROOT / "research/agreement_sample/score_agreement.py")
SA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SA)


def test_kappa_and_labels():
    a = SA.as01(pd.Series([1, "1", 0, "0", None, "x"]))
    assert a.tolist()[:4] == [1, 1, 0, 0] and a.iloc[4:].isna().all()
    n, po, k = SA.kappa(pd.Series([1, 1, 0, 0]), pd.Series([1, 1, 0, 0]))
    assert (n, po, k) == (4, 1.0, 1.0)
    n, po, k = SA.kappa(pd.Series([1, 0, 1, 0]), pd.Series([1, 1, 0, 0]))
    assert n == 4 and abs(k) < 1e-9


def test_weighted_prf_reweights_strata():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([1, 0, 1, 0, 0, 0])
    assert SA.prf(y, p)[0] == 0.5
    w = np.array([1, 1, 10, 10, 10, 10])        # negatives under-sampled 10x
    pr, rc, f1 = SA.prf(y, p, w)
    assert abs(pr - 1 / 11) < 1e-9 and rc == 0.5
