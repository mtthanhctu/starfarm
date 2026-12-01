"""Starfarm 1.9.3: corpus-wide neighbour search no longer needs n x n memory."""
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

from agrisignal.agri_signal_engine import Embedder, knn_mean_cosine_distance, story_novelty_map


def _sklearn_reference(x, k):
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(x)
    dist, _ = nn.kneighbors(x)
    return dist[:, 1:].mean(axis=1)


def test_blockwise_knn_matches_sklearn_dense_and_sparse():
    rng = np.random.default_rng(0)
    dense = rng.random((300, 40)).astype(np.float32)
    dense[5] = dense[6]                       # exact duplicates: self tie
    sparse = sp.random(300, 500, density=0.03, random_state=1, format="csr", dtype=np.float32)
    for x in (dense, sparse):
        ref = _sklearn_reference(x.toarray() if sp.issparse(x) else x, 16)
        got = knn_mean_cosine_distance(x, 16, block=37)   # block not dividing n
        assert np.allclose(got, ref, atol=1e-5)


def test_small_inputs():
    x = np.eye(3, dtype=np.float32)
    assert np.allclose(knn_mean_cosine_distance(x, 3), _sklearn_reference(x, 3))
    assert knn_mean_cosine_distance(x, 1).tolist() == [0.0, 0.0, 0.0]


def test_tfidf_novelty_stays_sparse_and_unchanged():
    rng = np.random.default_rng(3)
    words = "rice drone compost pond mango durian shrimp net house drip sprinkler seed variety".split()
    texts = [" ".join(rng.choice(words, 12)) + f" plot {i}" for i in range(200)]
    emb = Embedder(use_st=False, log=lambda *_: None)
    emb.ensure_fit(texts)
    assert sp.issparse(emb.encode_matrix(texts[:3]))
    raw = knn_mean_cosine_distance(emb.encode_matrix(texts), 16)
    assert np.allclose(raw, _sklearn_reference(emb.encode(texts), 16), atol=1e-5)
    got = story_novelty_map(texts, np.arange(len(texts)), emb)
    assert len(got) == len(texts) and all(0.0 <= v <= 1.0 for v in got.values())


def test_day_first_dates_are_not_read_month_first():
    import pandas as pd
    from agrisignal.agri_signal_engine import parse_dates
    vi = parse_dates(pd.Series(["01/02/2024", "27/06/2025", None, "bad"]))
    assert vi.iloc[0] == pd.Timestamp(2024, 2, 1) and vi.iloc[1] == pd.Timestamp(2025, 6, 27)
    assert vi.iloc[2:].isna().all()
    us = parse_dates(pd.Series(["02/27/2025", "01/02/2024"]))
    assert us.iloc[1] == pd.Timestamp(2024, 1, 2)
    iso = parse_dates(pd.Series(["2024-02-01", "2025-06-27"]))
    assert iso.iloc[0] == pd.Timestamp(2024, 2, 1)
