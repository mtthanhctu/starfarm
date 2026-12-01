"""v3.5 tests: torch-free transformer backend, learned screen, benchmark input checks."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "research"


def tiny_bert(folder: Path, seed=0):
    """A random 2-layer BERT with a word-level tokenizer: exercises the NumPy forward pass."""
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + [f"w{i}" for i in range(40)] + \
        ["farmer", "grew", "rice", "water", "pumped", "happy"]
    vocab = {w: i for i, w in enumerate(words)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    folder.mkdir(parents=True, exist_ok=True)
    tok.save(str(folder / "tokenizer.json"))
    H, I, L, V = 16, 32, 2, len(words)
    r = np.random.default_rng(seed)
    w = {"embeddings.word_embeddings.weight": r.normal(size=(V, H)),
         "embeddings.position_embeddings.weight": r.normal(size=(64, H)),
         "embeddings.token_type_embeddings.weight": r.normal(size=(2, H)),
         "embeddings.LayerNorm.weight": np.ones(H), "embeddings.LayerNorm.bias": np.zeros(H)}
    for i in range(L):
        p = f"encoder.layer.{i}."
        for n, shape in [("attention.self.query", (H, H)), ("attention.self.key", (H, H)),
                         ("attention.self.value", (H, H)), ("attention.output.dense", (H, H)),
                         ("intermediate.dense", (I, H)), ("output.dense", (H, I))]:
            w[p + n + ".weight"] = r.normal(scale=.2, size=shape)
            w[p + n + ".bias"] = np.zeros(shape[0])
        for n in ("attention.output.LayerNorm", "output.LayerNorm"):
            w[p + n + ".weight"] = np.ones(H); w[p + n + ".bias"] = np.zeros(H)
    save_file({k: v.astype(np.float32) for k, v in w.items()}, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(dict(
        num_attention_heads=2, num_hidden_layers=L, hidden_size=H, layer_norm_eps=1e-12)))
    return folder


class LocalEncoderTests(unittest.TestCase):
    def setUp(self):
        self.dir = tiny_bert(Path(tempfile.mkdtemp()) / "tiny-bert")

    def test_numpy_backend_shapes_and_norm(self):
        from agrisignal.transformer_backend import LocalEncoder, is_local_model
        self.assertTrue(is_local_model(str(self.dir)))
        enc = LocalEncoder(str(self.dir))
        self.assertEqual(enc.backend, "numpy")
        self.assertEqual(enc.pooling, "mean")
        v = enc.encode(["farmer grew rice", "happy"])
        self.assertEqual(v.shape, (2, 16))
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)

    def test_padding_does_not_change_an_embedding(self):
        """Attention masking check: a short text must embed identically alone or batched."""
        from agrisignal.transformer_backend import LocalEncoder
        enc = LocalEncoder(str(self.dir), batch_size=8)
        alone = enc.encode(["farmer grew rice"])[0]
        batched = enc.encode(["farmer grew rice",
                              " ".join(f"w{i}" for i in range(30))], batch_size=8)[0]
        np.testing.assert_allclose(alone, batched, atol=1e-5)

    def test_order_is_preserved_with_length_sorting(self):
        from agrisignal.transformer_backend import LocalEncoder
        enc = LocalEncoder(str(self.dir), batch_size=2)
        texts = ["w1 w2 w3 w4 w5 w6", "rice", "farmer grew", "water pumped rice happy"]
        together = enc.encode(texts)
        for t, v in zip(texts, together):
            np.testing.assert_allclose(enc.encode([t])[0], v, atol=1e-5)

    def test_embedder_uses_local_folder(self):
        from agrisignal.agri_signal_engine import Embedder
        e = Embedder(True, log=lambda _: None, model_name=str(self.dir))
        self.assertEqual(e.kind, "local-transformer")
        self.assertTrue(e.is_dense)
        self.assertEqual(e.encode(["farmer grew rice"]).shape, (1, 16))

    @unittest.skipUnless((ROOT / "models" / "all-MiniLM-L6-v2" / "model.safetensors").exists(),
                         "run download_models.py to enable")
    def test_minilm_matches_published_sentence_transformers_output(self):
        from agrisignal.transformer_backend import LocalEncoder
        v = LocalEncoder(str(ROOT / "models" / "all-MiniLM-L6-v2")).encode(["This is an example sentence"])
        np.testing.assert_allclose(v[0, :5], [0.0676569, 0.0634960, 0.0487131, 0.0793050, 0.0374481],
                                   atol=2e-6)


class FakeDense:
    is_dense, model_name, description = True, "fake-model", "fake dense encoder"

    def encode(self, texts):
        out = []
        for t in texts:
            v = np.array([t.count("grew"), t.count("pump"), t.count("happy"), len(t) / 100, 1.0])
            out.append(v / np.linalg.norm(v))
        return np.array(out)


class ClassifierTests(unittest.TestCase):
    def data(self):
        pos = [f"He grew rice and pumped water {i}" for i in range(20)]
        neg = [f"She felt happy about her family {i}" for i in range(20)]
        return pos + neg, np.array([1] * 20 + [0] * 20)

    def test_train_score_save_load_roundtrip(self):
        from agrisignal.semantic_classifier import load, save, score, train
        texts, y = self.data()
        clf = train(texts, y, FakeDense(), None, use_rule_features=True, hashes=["h"] * 40)
        p = score(clf, texts, FakeDense(), None)
        self.assertGreater(((p >= .5) == y).mean(), .9)
        f = Path(tempfile.mkdtemp()) / "c.joblib"
        save(clf, f)
        np.testing.assert_allclose(score(load(f), texts, FakeDense(), None), p)

    def test_rejects_tfidf_embedder_and_wrong_dimension(self):
        from agrisignal.agri_signal_engine import Embedder
        from agrisignal.semantic_classifier import score, train
        texts, y = self.data()
        with self.assertRaises(ValueError):
            train(texts, y, Embedder(False, log=lambda _: None))
        clf = train(texts, y, FakeDense(), None, use_rule_features=False)

        class Other(FakeDense):
            def encode(self, texts):
                return np.ones((len(texts), 7)) / np.sqrt(7)
        with self.assertRaises(ValueError):
            score(clf, texts, Other(), None)

    def test_rule_features_from_real_engine(self):
        from agrisignal.agri_signal_engine import Settings, mine
        from agrisignal.semantic_classifier import RULE_FEATURES, rule_features
        d = pd.DataFrame({"t": ["Farmers have installed solar water pumps.", "She felt happy."]})
        feats = mine(d, "t", Settings(use_st=False), log=lambda _: None)[4]["_feats"]
        F = rule_features(feats, 2)
        self.assertEqual(F.shape, (2, len(RULE_FEATURES)))
        self.assertEqual(F[0, 9], 1)      # rule VERIFY
        self.assertEqual(F[1].sum(), 0)


class EvaluatorAndBenchmarkTests(unittest.TestCase):
    def test_external_predictions_are_scored(self):
        from agrisignal.evaluation import evaluate_document_gold, gold_template
        corpus = pd.DataFrame({"text": ["A", "B", "C", "D"]})
        gold = gold_template(corpus, "text")
        gold["gold_verify"] = [1, 0, 1, 0]
        r = evaluate_document_gold(gold, corpus, "text", pd.DataFrame(), 2, pred=np.array([1, 1, 0, 0]))
        self.assertEqual((r.tp, r.fp, r.fn, r.tn), (1, 1, 1, 1))
        with self.assertRaises(ValueError):
            evaluate_document_gold(gold, corpus, "text", pd.DataFrame(), 2, pred=np.array([1, 0]))

    def test_benchmark_rejects_labels_from_another_corpus(self):
        from research.benchmark_v35 import load
        from agrisignal.evaluation import gold_template
        tmp = Path(tempfile.mkdtemp())
        pool = pd.DataFrame({"Content": ["one", "two"], "Source": ["a", "b"], "unit_id": ["u1", "u2"],
                             "review_group": ["g", "g"]})
        pool.to_csv(tmp / "pool.csv", index=False)
        gold = gold_template(pd.DataFrame({"Content": ["one", "CHANGED"]}), "Content")
        gold["gold_verify"] = [1, 0]
        gold.to_csv(tmp / "gold.csv", index=False)
        with self.assertRaisesRegex(ValueError, "hashes differ"):
            load(tmp / "pool.csv", tmp / "gold.csv")

    def test_bundled_pool_and_labels_align(self):
        from research.benchmark_v35 import load
        d = load(ROOT / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv",
                 ROOT / "data" / "STARFARM_gold_verify_semantic_996.csv")
        self.assertEqual(len(d), 996)
        self.assertEqual(int(d.y.sum()), 504)


if __name__ == "__main__":
    unittest.main()
