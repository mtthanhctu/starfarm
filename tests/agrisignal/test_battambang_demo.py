import json
import unittest
from pathlib import Path

from agrisignal.agri_signal_engine import LEXICON, Settings, discover


class InterviewEnglishCues(unittest.TestCase):
    def test_real_planned_stopped_and_training_cases(self):
        p = Path(__file__).resolve().parents[2] / 'agrisignal' / 'lexicons' / 'battambang.json'
        extra = json.loads(p.read_text(encoding='utf-8'))
        lex = {k: list(v) + extra.get(k, []) for k, v in LEXICON.items()}
        items = ['He planted Sra Ngae variety in 2024.',
                 'She wants to use natural pesticide next year.',
                 'He stopped planting cover crops due to drought.',
                 'He grew cover crops after the rice harvest.',
                 'The training introduced cover crops to villagers.']
        hits = discover(items, lex, Settings(use_st=False, semantic_budget=0), None)
        self.assertEqual({h.doc: h.adoption for h in hits},
                         {0: 3, 1: 1, 2: -1, 3: 3, 4: 0})


if __name__ == '__main__':
    unittest.main()
