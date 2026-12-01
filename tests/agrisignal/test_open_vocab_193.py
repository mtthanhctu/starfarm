"""Starfarm 1.9.3: English open-vocabulary practices (Settings.open_vocab)."""
import pandas as pd
import pytest

from agrisignal.agri_signal_engine import (A_IMPL, A_MENTION, A_NEGATED, A_PLANNED, Settings,
                                          find_open_english, mine)


def _best(text, open_vocab=True):
    df = pd.DataFrame({"Content": [text], "Source": ["s"]})
    _, _, _, _, info = mine(df, "Content", Settings(top_n=100, use_st=False, semantic_budget=0,
                                                   open_vocab=open_vocab), src_col="Source",
                            log=lambda _: None)
    f = info.get("_feats", pd.DataFrame())
    if f.empty:
        return None, None
    r = f.sort_values("adoption", ascending=False).iloc[0]
    return r.practice, int(r.adoption)


@pytest.mark.parametrize("text, practice", [
    ("The cooperative has invested in dryers to serve farmers in the commune.", "dryers"),
    ("Many new lotus varieties have been put into production by the people of Ha Tinh city.",
     "new lotus varieties"),
    ("Households in Tuy Phong apply mesh bags to prevent fruit flies.", "mesh bags"),
    ("Last year the farm converted to organic durian.", "organic durian"),
])
def test_open_practices_are_found_and_implemented(text, practice):
    p, a = _best(text)
    assert p == practice and a == A_IMPL


def test_off_by_default_reproduces_lexicon_only():
    p, _ = _best("The cooperative has invested in dryers to serve farmers.", open_vocab=False)
    assert p is None


@pytest.mark.parametrize("text, level", [
    ("The province creates favourable conditions to attract businesses to invest in dryers.", A_PLANNED),
    ("Some intercropping measures still need to be implemented.", A_PLANNED),
    ("By the end of 2024 there are no orchards certified organic.", A_NEGATED),
    ("He described the process of applying mesh bags.", A_MENTION),
])
def test_irrealis_negation_and_gerunds_are_not_verified(text, level):
    _, a = _best(text)
    assert a == level


def test_generic_objects_and_noun_gerunds_are_not_practices():
    assert find_open_english("Businesses are encouraged to invest in agriculture.") == []
    assert find_open_english("Applying science to production is a barrier.") == []
    assert all(p != "area code" for p, *_ in find_open_english("The growing area code was granted."))


# 1.9.4: advisory speech (YouTube) -- conditions, degree words and measures are not practices
@pytest.mark.parametrize("text", [
    "Under normal conditions, if fertiliser is applied fully, orchard owners will have stable yield.",
    "The fruit grows too fast and cracks.",
    "It keeps longer in storage and raises commercial value.",
])
def test_advisory_speech_is_not_verified(text):
    p, a = _best(text)
    assert p is None or a < 2 or p not in {"if fertiliser", "too fast", "commercial value"}
