"""Tests for the optional transformer features of evaluate_battambang.py.

A FAKE sentence_transformers module is used, so these check our plumbing (files,
flags, failure handling, the VERIFY-invariance safety property), not the quality
of any real BERT model.
"""
import hashlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from research import evaluate_battambang as eb


def fake_st(fail=None):
    class FakeST:
        device = "cpu"

        def __init__(self, name):
            if fail:
                raise fail

        def encode(self, texts, **kw):
            out = []
            for t in texts:
                seed = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
                v = np.random.default_rng(seed).normal(size=24)
                out.append(v / np.linalg.norm(v))
            return np.array(out)
    m = types.ModuleType("sentence_transformers")
    m.SentenceTransformer = FakeST
    return m


def make_csv(path: Path, n_interviews=6, per=14):
    rows = []
    for i in range(n_interviews):
        for j in range(per):
            pos = j % 2 == 0
            text = (f"In 2024 he grew rice using variety number {j} on plot {i}."
                    if pos else f"She felt happy about her family and the village {i}-{j}.")
            if j == 5:
                text = "Farmers adopted a strange new thing near the canal."   # cue, no practice
            if j == 7:
                text = "The cooperative has used solar-powered pumps to irrigate 20 hectares."
            rows.append(dict(
                sentence_id=f"s{i}_{j}", document_id=str(i), source_file=f"int{i}.docx",
                text=text, gold_label="",
                innovation_binary_silver="1" if pos else ("0" if j % 4 == 1 else ""),
                review_priority="low", agricultural_domain_cue="1" if pos else "0",
                previous_sentence="", next_sentence=""))
    pd.DataFrame(rows).to_csv(path, index=False)


class BattambangTransformerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.csv = self.tmp / "in.csv"
        make_csv(self.csv)

    def test_default_run_has_no_transformer_outputs(self):
        out = self.tmp / "d"
        r = eb.run(self.csv, out)
        self.assertFalse((out / "semantic_candidates.csv").exists())
        self.assertFalse((out / "priority_report.csv").exists())
        self.assertNotIn("priority_score", pd.read_csv(out / "sentence_audit.csv").columns)
        self.assertIn("predicted_positive", r)

    def test_embed_model_writes_semantic_files(self):
        with mock.patch.dict(sys.modules, {"sentence_transformers": fake_st()}):
            r = eb.run(self.csv, self.tmp / "s", embed_model="BAAI/bge-base-en-v1.5",
                       semantic_budget=0.5)
        self.assertTrue((self.tmp / "s" / "semantic_candidates.csv").exists())
        self.assertIn("semantic_candidates", r)

    def test_unloadable_model_stops_instead_of_falling_back(self):
        with mock.patch.dict(sys.modules, {"sentence_transformers": fake_st(OSError("offline"))}):
            with self.assertRaises(SystemExit) as cm:
                eb.run(self.csv, self.tmp / "f", embed_model="BAAI/bge-base-en-v1.5")
        self.assertIn("offline", str(cm.exception))

    def test_verify_positives_do_not_depend_on_the_transformer(self):
        base = eb.run(self.csv, self.tmp / "a")
        with mock.patch.dict(sys.modules, {"sentence_transformers": fake_st()}):
            bert = eb.run(self.csv, self.tmp / "b", embed_model="BAAI/bge-base-en-v1.5",
                          semantic_budget=0.5)
        self.assertEqual(base["predicted_positive"], bert["predicted_positive"])
        self.assertEqual(base["interviews_predicted_positive"],
                         bert["interviews_predicted_positive"])
        self.assertGreater(base["predicted_positive"], 0)   # the solar-pump rows

    def test_priority_scores_and_queue(self):
        with mock.patch.dict(sys.modules, {"sentence_transformers": fake_st()}):
            r = eb.run(self.csv, self.tmp / "p", embed_model="BAAI/bge-small-en-v1.5",
                       priority=True, queue_size=20)
        audit = pd.read_csv(self.tmp / "p" / "sentence_audit.csv")
        self.assertTrue(audit.priority_score.between(0, 1).all())
        labelled = audit.innovation_binary_silver.isin([0, 1, "0", "1"]).sum()
        self.assertEqual((audit.priority_score_kind == "out_of_fold_vs_silver").sum(), labelled)
        queue = pd.read_csv(self.tmp / "p" / "annotation_queue.csv")
        self.assertLessEqual(len(queue), 20)
        self.assertTrue(queue.priority_score.is_monotonic_decreasing)
        self.assertNotIn("out_of_fold", " ".join(queue.columns))
        rep = pd.read_csv(self.tmp / "p" / "priority_report.csv").iloc[0]
        self.assertIn("bge-small-en-v1.5", rep.backend)
        self.assertIn("cue_only_baseline_auc", rep.index)
        self.assertIn("priority_grouped_cv_auc_vs_silver", r)

    def test_priority_without_model_uses_labelled_tfidf_baseline(self):
        r = eb.run(self.csv, self.tmp / "t", priority=True)
        self.assertIn("no transformer", r["priority_backend"])

    def test_priority_refuses_when_silver_labels_are_too_few(self):
        d = pd.read_csv(self.csv, dtype=str, keep_default_na=False)
        d["innovation_binary_silver"] = ""
        d.to_csv(self.csv, index=False)
        with self.assertRaises(ValueError):
            eb.run(self.csv, self.tmp / "x", priority=True)


if __name__ == "__main__":
    unittest.main()
