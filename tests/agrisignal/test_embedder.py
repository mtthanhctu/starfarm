"""Tests for the embedding-model plumbing.

These use a FAKE `sentence_transformers` module, so they verify our code
(model selection, input prefixes, prototype filtering, failure reporting), not
the quality of any real BERT model. Real-model quality can only be judged by
running the dashboard on your own corpus.
"""
import hashlib
import sys
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

# mock.patch.dict(sys.modules) below removes every module first imported inside the
# patch when it exits. NumPy >= 2.3 C extensions refuse to load twice per process, so
# import the lazily-loaded scientific modules up front (test-harness fix only).
import numpy.fft  # noqa: F401
import scipy.stats  # noqa: F401
import sklearn.feature_extraction.text  # noqa: F401
import sklearn.neighbors  # noqa: F401

from agrisignal.agri_signal_engine import (DEFAULT_ST_MODEL, EMBEDDING_MODELS, Embedder, Settings,
                                mine)


def _fake_module(record: dict, fail_with: Exception = None):
    class FakeST:
        device = "cpu"

        def __init__(self, name):
            if fail_with is not None:
                raise fail_with
            record["model"] = name

        def encode(self, texts, **kw):
            record.setdefault("batches", []).append(list(texts))
            out = []
            for t in texts:
                seed = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
                v = np.random.default_rng(seed).normal(size=16)
                out.append(v / np.linalg.norm(v))
            return np.array(out)

    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = FakeST
    return mod


class EmbedderTests(unittest.TestCase):
    def test_registry_is_consistent(self):
        self.assertIn(DEFAULT_ST_MODEL, EMBEDDING_MODELS)
        for mid, m in EMBEDDING_MODELS.items():
            self.assertTrue({"label", "prefix", "multilingual", "size", "note"} <= set(m), mid)
        # E5 models must carry their prefix; BGE/MPNet must not.
        self.assertEqual(EMBEDDING_MODELS["intfloat/e5-base-v2"]["prefix"], "query: ")
        self.assertEqual(EMBEDDING_MODELS["BAAI/bge-base-en-v1.5"]["prefix"], "")

    def test_selected_model_is_loaded_and_prefix_applied(self):
        rec = {}
        with mock.patch.dict(sys.modules, {"sentence_transformers": _fake_module(rec)}):
            e = Embedder(True, log=lambda _: None, model_name="intfloat/e5-base-v2")
            e.encode(["drip irrigation"])
        self.assertEqual(rec["model"], "intfloat/e5-base-v2")
        self.assertEqual(rec["batches"][-1], ["query: drip irrigation"])
        self.assertEqual(e.kind, "sentence-transformers")
        self.assertIn("intfloat/e5-base-v2", e.description)

    def test_no_prefix_for_bge(self):
        rec = {}
        with mock.patch.dict(sys.modules, {"sentence_transformers": _fake_module(rec)}):
            e = Embedder(True, log=lambda _: None, model_name="BAAI/bge-base-en-v1.5")
            e.encode(["drip irrigation"])
        self.assertEqual(rec["batches"][-1], ["drip irrigation"])

    def test_failure_is_reported_not_swallowed(self):
        rec = {}
        mod = _fake_module(rec, fail_with=OSError("offline"))
        with mock.patch.dict(sys.modules, {"sentence_transformers": mod}):
            e = Embedder(True, log=lambda _: None, model_name="BAAI/bge-base-en-v1.5")
        self.assertEqual(e.kind, "tfidf")
        self.assertIn("offline", e.error)
        self.assertEqual(e.description, "TF-IDF character n-grams")

    def test_missing_package_falls_back_with_reason(self):
        with mock.patch.dict(sys.modules, {"sentence_transformers": None}):
            e = Embedder(True, log=lambda _: None)
        self.assertEqual(e.kind, "tfidf")
        self.assertTrue(e.error)

    def test_english_only_model_gets_english_prototype_only(self):
        rec = {}
        data = pd.DataFrame({"text": [
            "The cooperative adopted a new method on its farms after the flood.",
            "Farmers implemented a novel approach across the district.",
        ]})
        with mock.patch.dict(sys.modules, {"sentence_transformers": _fake_module(rec)}):
            mine(data, "text", Settings(use_st=True, semantic_budget=0.5,
                                        embed_model="BAAI/bge-base-en-v1.5"),
                 log=lambda _: None)
        proto_batches = [b for b in rec["batches"] if len(b) > 30]  # the practice list
        self.assertTrue(proto_batches, "prototype batch was not encoded")
        self.assertTrue(all(t.isascii() for t in proto_batches[0]),
                        "Vietnamese terms leaked into an English-only prototype")

    def test_multilingual_model_keeps_all_terms(self):
        rec = {}
        data = pd.DataFrame({"text": ["The cooperative adopted a new method on its farms."]})
        with mock.patch.dict(sys.modules, {"sentence_transformers": _fake_module(rec)}):
            mine(data, "text", Settings(use_st=True, semantic_budget=0.5,
                                        embed_model="BAAI/bge-m3"), log=lambda _: None)
        proto = [b for b in rec["batches"] if len(b) > 30][0]
        self.assertTrue(any(not t.isascii() for t in proto))

    def test_run_metadata_names_the_model(self):
        rec = {}
        data = pd.DataFrame({"text": ["Farmers have used drip irrigation since 2024."]})
        with mock.patch.dict(sys.modules, {"sentence_transformers": _fake_module(rec)}):
            info = mine(data, "text", Settings(use_st=True, embed_model="BAAI/bge-small-en-v1.5"),
                        log=lambda _: None)[4]
        self.assertIn("BAAI/bge-small-en-v1.5", info["embedder"])

    def test_verify_does_not_depend_on_the_embedding_backend(self):
        """The safety property: VERIFY comes from lexicon + cues, not from BERT."""
        data = pd.DataFrame({"text": [
            "Farmers in Pursat have installed solar water pumps, cutting costs by 40% versus diesel.",
            "The ministry plans to roll out drip irrigation next year.",
            "The cooperative has implemented zero tillage on 200 hectares since last season.",
        ]})
        base = mine(data, "text", Settings(use_st=False), log=lambda _: None)[0]
        with mock.patch.dict(sys.modules, {"sentence_transformers": _fake_module({})}):
            bert = mine(data, "text", Settings(use_st=True, embed_model="BAAI/bge-base-en-v1.5"),
                        log=lambda _: None)[0]
        self.assertEqual(sorted(base["doc"]), sorted(bert["doc"]))


if __name__ == "__main__":
    unittest.main()
