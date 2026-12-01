"""LIME / Kernel SHAP explanations: mathematical properties, predictors and the web endpoint."""
import importlib.util
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agrisignal import explain as X


def toy(texts):
    """Non-linear word model: an interaction, a negative cue and a length term."""
    out = []
    for t in texts:
        w = set(X.WORD_RX.findall(t.lower()))
        out.append(0.1 + 0.5 * ("farmers" in w and "adopted" in w) + 0.2 * ("new" in w)
                   - 0.15 * ("plan" in w) + 0.01 * len(w))
    return np.array(out)


SHORT = "Farmers adopted the new rice variety, but some plan to wait."            # 11 distinct words
LONG = SHORT + " Last year the village tried drip irrigation and yields improved."   # 21


def test_masking_removes_every_occurrence_and_keeps_punctuation():
    tf = X.text_features("Rice, rice and RICE: we grew rice.")
    assert tf.words == ["rice", "and", "we", "grew"]
    keep = np.array([0, 1, 1, 1])
    assert X.masked_text(tf, keep) == ", and : we grew ."
    assert X.masked_text(tf, np.ones(4, int)) == tf.text


def test_kernel_shap_is_exact_shapley_up_to_11_words():
    r = X.kernel_shap_explain(SHORT, toy)
    assert r["exact"] and len(r["words"]) == 11
    np.testing.assert_allclose(r["weights"], X.exact_shapley(SHORT, toy), atol=1e-12)
    assert r["additivity_gap"] < 1e-12


def test_sampled_kernel_shap_is_close_and_additive():
    text = "Farmers adopted the new seed, but some plan to wait and see later."   # 13 distinct words
    exact = X.exact_shapley(text, toy)
    r = X.kernel_shap_explain(text, toy, n_samples=2000, exact_max=0)
    assert not r["exact"] and r["additivity_gap"] < 1e-9
    assert np.abs(np.asarray(r["weights"]) - exact).max() < 0.02


def test_linear_model_shap_equals_coefficients_and_lime_recovers_them():
    coef = {"adopted": 0.3, "plan": -0.2, "new": 0.1}

    def linear(texts):
        return np.array([0.4 + sum(c for w, c in coef.items() if w in set(X.WORD_RX.findall(t.lower())))
                         for t in texts])
    s = X.kernel_shap_explain(LONG, linear, n_samples=800)
    l = X.lime_explain(LONG, linear, n_samples=800)
    for w, c in coef.items():
        assert s["weights"][s["words"].index(w)] == pytest.approx(c, abs=1e-6)
        assert l["weights"][l["words"].index(w)] == pytest.approx(c, abs=0.03)
    assert l["local_r2"] > 0.95


def test_faithfulness_beats_random_and_explain_is_deterministic():
    a = X.explain(LONG, toy, n_samples=400, seed=3)
    b = X.explain(LONG, toy, n_samples=400, seed=3)
    assert a["results"]["shap"]["weights"] == b["results"]["shap"]["weights"]
    f = a["results"]["shap"]["faithfulness"]
    assert f["comprehensiveness"] > f["comprehensiveness_random"]
    assert f["sufficiency"] < f["sufficiency_random"]
    assert a["agreement"]["topk_overlap"] >= 0.6
    with pytest.raises(ValueError):
        X.explain(" ".join(f"w{i}" for i in range(X.MAX_WORDS + 1)), toy)


def test_rule_predictor_scores_each_text_independently():
    from src.services import signals as S
    lex = S.load_named_lexicon("battambang")
    texts = ["Last year we started to grow mung bean after rice, and the income increased.",
             "We plan to grow mung bean next year.", "The plot is near the canal."]
    batch = X.rule_predictor(lex)(texts)
    alone = [X.rule_predictor(lex)([t])[0] for t in texts]
    assert batch.tolist() == alone == [1.0, 0.0, 0.0]


def test_tfidf_model_ships_with_its_grouped_cv():
    from src.services import explain as XP
    st = XP.model_status()["tfidf"]
    assert st["available"] and st["cv"]["f1"] > 0.75 and st["cv"]["grouping"].startswith("interview")
    g = XP.tfidf_global(5)
    assert len(g["positive"]) == 5 and g["positive"][0][1] > 0 > g["negative"][0][1]


@pytest.mark.skipif(importlib.util.find_spec("shap") is None, reason="pip install shap")
def test_kernel_shap_matches_the_shap_package():
    import shap
    tf = X.text_features(SHORT)

    def g(Z):
        return toy([X.masked_text(tf, z) for z in np.asarray(Z).round().astype(int)])
    ref = np.asarray(shap.KernelExplainer(g, np.zeros((1, tf.m)))
                     .shap_values(np.ones((1, tf.m)), nsamples=2 ** tf.m, l1_reg=False, silent=True)).reshape(-1)
    np.testing.assert_allclose(X.kernel_shap_explain(SHORT, toy)["weights"], ref, atol=1e-9)


@pytest.fixture(scope="module")
def client():
    import main
    with TestClient(main.app) as c:
        yield c


def test_explain_endpoint(client):
    client.cookies.clear()
    assert client.post("/api/signals/explain", json={"text": "x"}).status_code == 401
    assert client.post("/login", data={"username": "admin", "password": "adminpassword"},
                       follow_redirects=False).status_code == 303
    text = "Last year we started to grow mung bean after rice, and the income increased."
    d = client.post("/api/signals/explain", json={"text": text, "model": "tfidf", "n_samples": 200}).json()
    assert d["success"], d
    assert set(d["results"]) == {"lime", "shap"} and d["spans"] and d["n_words"] == len(d["words"])
    shap_r = d["results"]["shap"]
    assert math.isclose(shap_r["base"] + sum(shap_r["weights"]), shap_r["score"], abs_tol=1e-9)
    r = client.post("/api/signals/explain", json={"text": text, "model": "rules", "methods": ["shap"],
                                                  "lexicon": "battambang", "n_samples": 200}).json()
    assert r["success"] and r["score"] == 1.0
    top = r["words"][int(np.argmax(r["results"]["shap"]["weights"]))]
    assert top in {"mung", "bean", "started", "grow", "to"}
    vi = client.post("/api/signals/explain", json={"text": "Nông dân đã áp dụng giống lúa mới.", "model": "tfidf",
                                                   "n_samples": 100}).json()
    assert vi["success"] and any("trained on English" in n for n in vi["notes"])
    assert client.post("/api/signals/explain", json={"text": text, "model": "bert"}).status_code == 422
    page = client.get("/signals").text
    assert 'data-tab="explain"' in page and "What the TF-IDF model learned" in page
