import unittest

import pandas as pd

from agrisignal.agri_signal_engine import Settings, mine
from agrisignal.evaluation import evaluate_document_gold, gold_template
from agrisignal.international_export import english_table


class GoldEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.corpus = pd.DataFrame({"text": ["A", "B", "C"]})
        self.gold = gold_template(self.corpus, "text")
        self.gold["gold_verify"] = [1, 0, 1]
        self.feats = pd.DataFrame({"doc": [0, 1, 2], "adoption": [2, 3, 3],
                                   "practice_src": ["lex", "sem", "lex"]})

    def test_all_documents_counted_semantic_only_not_verified(self):
        result = evaluate_document_gold(self.gold, self.corpus, "text", self.feats, 2)
        self.assertEqual((result.tp, result.fp, result.fn, result.tn), (2, 0, 0, 1))
        self.assertEqual(result.f1, 1)

    def test_partial_gold_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "each current corpus"):
            evaluate_document_gold(self.gold.iloc[:2], self.corpus, "text", self.feats, 2)

    def test_stale_gold_is_rejected(self):
        altered = self.corpus.copy()
        altered.loc[0, "text"] = "A changed"
        with self.assertRaisesRegex(ValueError, "does not match"):
            evaluate_document_gold(self.gold, altered, "text", self.feats, 2)

    def test_blank_gold_is_rejected(self):
        self.gold["gold_verify"] = self.gold["gold_verify"].astype(object)
        self.gold.loc[0, "gold_verify"] = ""
        with self.assertRaisesRegex(ValueError, "Label every"):
            evaluate_document_gold(self.gold, self.corpus, "text", self.feats, 2)

    def test_english_sample_keeps_label(self):
        table = english_table(pd.DataFrame({"label": [1], "signal_class": ["thảo luận / nhiễu"],
                                            "stratum": ["thảo luận / nhiễu"]}))
        self.assertEqual(table.loc[0, "stratum"], "Discussion / unverified")
        self.assertEqual(table.loc[0, "label"], 1)

    def test_workbook_text_is_not_an_excel_formula(self):
        table = english_table(pd.DataFrame({"sentence": ["=HYPERLINK(\"x\")"]}))
        self.assertTrue(table.loc[0, "sentence"].startswith("'="))

    def test_semantic_candidates_never_enter_verify(self):
        data = pd.DataFrame({"text": ["The farmers implemented solar irrigation to save water."]})
        _, _, _, _, info = mine(data, "text", Settings(use_st=False, semantic_budget=0.05),
                                log=lambda _: None)
        features = info["_feats"]
        if not features.empty:
            semantic = features[features["practice_src"] == "sem"]
            self.assertTrue(semantic["verify_eligible"].eq(0).all())


if __name__ == "__main__":
    unittest.main()
