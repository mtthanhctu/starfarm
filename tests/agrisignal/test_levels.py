import itertools
import unittest

import numpy as np
import pandas as pd

from agrisignal.agri_signal_engine import (SIGNAL_LEVELS, Settings, add_template_scores, mine,
                                signal_level)
from agrisignal.international_export import english_table


def grid(gate=2):
    rows = [dict(who_where=w, has_problem=h, practice="p", implemented_cue="" if a == 0 else "c",
                 evidence=e, adoption=a, emergence_pct=m)
            for a, e, w, h, m in itertools.product(range(-1, 5), range(4), (0, 1), (0, 1),
                                                   (0.0, .25, .5, .75, 1.0))]
    return add_template_scores(pd.DataFrame(rows), gate=gate)


class SignalLevelTests(unittest.TestCase):
    def test_level_table(self):
        expect = {(-1, e): 0 for e in range(4)}
        expect.update({(a, e): 1 for a in (0, 1) for e in range(4)})
        expect.update({(2, 0): 2, (2, 1): 2, (2, 2): 3, (2, 3): 3})
        expect.update({(a, e): (4 if e >= 2 else 3) for a in (3, 4) for e in range(4)})
        for (a, e), lvl in expect.items():
            self.assertEqual(signal_level(a, e), lvl, (a, e))
        self.assertEqual(set(SIGNAL_LEVELS), {0, 1, 2, 3, 4})

    def test_level_ignores_emergence_and_template(self):
        g = grid()
        self.assertEqual(g.groupby(["adoption", "evidence"]).signal_level.nunique().max(), 1)

    def test_level_is_monotonic_in_stage_and_evidence(self):
        for e in range(4):
            lv = [signal_level(a, e) for a in range(-1, 5)]
            self.assertEqual(lv, sorted(lv))
        for a in range(-1, 5):
            lv = [signal_level(a, e) for e in range(4)]
            self.assertEqual(lv, sorted(lv))

    def test_cap_applies_only_below_the_gate(self):
        for gate in (2, 3):
            g = grid(gate)
            below = g.adoption < gate
            ceiling = 100 * (g.adoption + 1) / 5
            self.assertTrue((g.signal_score[below] <= ceiling[below] + 0.051).all())
            self.assertTrue((g.signal_score[~below] == g.signal_score_raw[~below]).all())
            self.assertTrue((g.signal_score <= g.signal_score_raw + 1e-9).all())
            self.assertTrue(((g.score_capped == 1) <= below).all())

    def test_negated_never_outscores_a_pilot_with_a_quantified_outcome(self):
        g = grid()
        neg_max = g[g.adoption == -1].signal_score.max()
        pilot_q_min = g[(g.adoption == 2) & (g.evidence >= 2)].signal_score.min()
        self.assertEqual(neg_max, 0.0)
        self.assertGreater(pilot_q_min, neg_max)

    def test_contradictions_with_adoption_first_order_fall(self):
        def rate(col):
            g = grid()
            A, E, S = g.adoption.to_numpy(), g.evidence.to_numpy(), g[col].to_numpy()
            h, l = np.where((A[:, None] > A[None, :]) & (E[:, None] >= E[None, :]))
            return float((S[h] < S[l]).mean())
        self.assertLess(rate("signal_score"), rate("signal_score_raw"))

    def test_real_sentences(self):
        t = pd.DataFrame({"content": [
            "A farmer group in Siem Reap has not yet adopted biofertilizer because of high input costs, and yields fell by 10% compared with last season.",
            "A cooperative in Kampong Thom piloted solar-powered irrigation pumps for 60 households, cutting diesel costs.",
            "Farmers in Battambang province have adopted drought-tolerant rice varieties on 450 hectares, reducing crop losses by 30% compared to the previous season."]})
        f = mine(t, "content", Settings(use_st=False), log=lambda _: None)[4]["_feats"]
        by = dict(zip(f.practice, f.signal_level))
        self.assertEqual(by["biofertilizer"], 0)
        self.assertEqual(by["solar-powered irrigation pump"], 3)
        self.assertEqual(by["drought-tolerant rice variety"], 4)
        sc = dict(zip(f.practice, f.signal_score))
        self.assertLess(sc["biofertilizer"], sc["solar-powered irrigation pump"])

    def test_export_carries_levels_and_raw_score(self):
        t = pd.DataFrame({"content": ["Farmers have used drip irrigation since 2024, cutting costs by 20% versus before."]})
        r = mine(t, "content", Settings(use_st=False), log=lambda _: None)
        cols = set(english_table(r[4]["_feats"]).columns)
        self.assertTrue({"signal_level", "signal_level_name", "signal_score_raw", "score_capped"} <= cols)

    def test_levels_do_not_change_verify_membership(self):
        t = pd.DataFrame({"content": [
            "Farmers have installed solar water pumps, cutting costs by 40% versus diesel.",
            "The ministry plans to roll out drip irrigation next year.",
            "The cooperative has implemented zero tillage on 200 hectares."]})
        v = mine(t, "content", Settings(use_st=False), log=lambda _: None)[0]
        self.assertEqual(sorted(v["doc"]), [0, 2])


if __name__ == "__main__":
    unittest.main()
