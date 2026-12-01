"""Starfarm must apply AgriSignal 3.5 as published: same engine results, same evaluation rules,
and the 3.5 recommendations (learned screen, two-annotator agreement, lexicon upload,
publication date / independent source semantics)."""
import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.services import signals as S


def test_rules_reproduce_the_35_benchmark_r1():
    """BENCHMARK_REPORT.md (3.5): R1 = rules + Battambang lexicon, F1 0.832, P 0.912, R 0.764."""
    from research.benchmark_v35 import load, metrics, rule_predictions, HERE
    data = load(HERE / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv",
                HERE / "data" / "STARFARM_gold_verify_semantic_996.csv")
    lex = S.load_named_lexicon("battambang")
    pred, _, _ = rule_predictions(data, lex)
    m = metrics(data.y.to_numpy(), pred)
    assert (round(m["f1"], 3), round(m["precision"], 3), round(m["recall"], 3)) == (0.832, 0.912, 0.764)


def test_engine_selftest_passes(capsys):
    from agrisignal.agri_signal_engine import selftest
    assert selftest(use_st=False) == 0


def test_corpus_uses_publication_date_and_publisher_only():
    import datetime
    now = datetime.datetime(2026, 11, 10, tzinfo=datetime.timezone.utc)
    docs = [{"_id": "a", "title": "A", "text": "x", "created_at": now, "author": "admin"},
            {"_id": "b", "title": "B", "text": "y", "created_at": now, "author": "admin",
             "published_at": datetime.datetime(2026, 8, 1, tzinfo=datetime.timezone.utc), "source": "Mekong Times"}]
    df = S.corpus_frame(docs)
    row_a = df[df.space_id == "a"].iloc[0]
    assert pd.isna(row_a["date"]) and row_a["source"] == ""          # no saved-time / username stand-ins
    cov = S.metadata_coverage(df)
    assert cov["dated"] == 1 and cov["with_source"] == 1 and len(cov["warnings"]) == 2


def test_annotator_agreement_kappa():
    gold = pd.DataFrame({"doc": [0, 1, 2, 3], "annotator_1": [1, 0, 1, 0], "annotator_2": [1, 0, 0, 0]})
    a = S.annotator_agreement(gold)
    assert a["complete"] and a["raw_agreement"] == 0.75 and a["disagreement_docs"] == [2]
    assert 0.0 < a["cohen_kappa"] < 1.0
    gold.loc[3, "annotator_2"] = None
    assert S.annotator_agreement(gold)["complete"] is False


def test_lexicon_validation_matches_dashboard_contract():
    assert S.validate_lexicon({"practice": ["Chế phẩm Trichomix", " "], "place": ["Hậu Giang"]}) == \
        {"practice": ["Chế phẩm Trichomix"], "place": ["Hậu Giang"]}
    for bad in ({}, {"crop": ["lúa"]}, {"practice": "AWD"}, {"practice": [1, 2]}):
        with pytest.raises(ValueError):
            S.validate_lexicon(bad)


def test_learned_screen_reports_why_it_is_unavailable():
    st = S.learned_screen_status()
    if st["available"]:
        pytest.skip("transformer model present")
    assert st["reason"]


@pytest.fixture(scope="module")
def client():
    import main
    with TestClient(main.app) as c:
        yield c


def _login(c, user, pw):
    c.cookies.clear()
    assert c.post("/login", data={"username": user, "password": pw}, follow_redirects=False).status_code == 303


def test_uploaded_lexicon_changes_the_analysis_and_is_admin_only(client):
    text = "Nông dân Hậu Giang đã sử dụng chế phẩm Trichomix trên 50 ha, năng suất tăng 12% so với vụ trước."
    _login(client, "admin", "adminpassword")
    before = client.post("/api/signals/analyze", json={"text": text}).json()
    assert not any(c["practice"] == "chế phẩm Trichomix" for c in before["candidates"])
    lex = json.dumps({"practice": ["chế phẩm Trichomix"]}).encode()
    r = client.post("/api/signals/lexicons", data={"name": "hau-giang"},
                    files={"file": ("lex.json", lex, "application/json")}).json()
    assert r["success"], r
    after = client.post("/api/signals/analyze", json={"text": text, "lexicon": "hau-giang"}).json()
    hit = [c for c in after["candidates"] if c["practice"] == "chế phẩm Trichomix"]
    assert hit and hit[0]["verify"] and hit[0]["evidence_tier"] == 3
    assert "hau-giang" in client.get("/signals").text
    bad = client.post("/api/signals/lexicons", data={"name": "bad"},
                      files={"file": ("x.json", b'{"crop": ["x"]}', "application/json")}).json()
    assert bad["success"] is False and "Unknown key" in bad["error"]
    client.post("/create-user", data={"username": "carol", "password": "secret123"}, follow_redirects=False)
    _login(client, "carol", "secret123")
    assert client.post("/api/signals/lexicons", data={"name": "x2"},
                       files={"file": ("lex.json", lex, "application/json")}).status_code == 403


def test_gold_evaluation_with_two_annotators_and_learned_modes(client, monkeypatch):
    _login(client, "admin", "adminpassword")
    for title, text in [("Có áp dụng", "Hợp tác xã đã áp dụng tưới ngập khô xen kẽ trên 120 ha, giảm 21% lượng nước so với vụ trước."),
                        ("Kế hoạch", "Tỉnh dự kiến triển khai bẫy pheromone thông minh trong vụ tới.")]:
        client.post("/spaces/save", json={"title": title, "text": text, "entities": {}, "labels": [], "model": "x"})
    tpl = pd.read_csv(io.BytesIO(client.get("/api/signals/corpus-gold-template.csv").content), encoding="utf-8-sig")
    assert {"annotator_1", "annotator_2", "gold_verify"} <= set(tpl.columns)
    tpl["gold_verify"] = [1 if "đã áp dụng" in t else 0 for t in tpl["text_for_annotation"]]
    tpl["annotator_1"] = tpl["gold_verify"]
    tpl["annotator_2"] = tpl["gold_verify"]
    buf = io.BytesIO(); tpl.to_csv(buf, index=False)
    ev = client.post("/api/signals/corpus/evaluate", data={"semantic": "false"},
                     files={"gold_file": ("g.csv", buf.getvalue(), "text/csv")}).json()
    assert ev["success"] and ev["agreement"]["complete"] and ev["agreement"]["cohen_kappa"] == 1.0
    # learned modes: unavailable -> clear error; with a (fake) classifier -> evaluated like the 3.5 dashboard
    ev = client.post("/api/signals/corpus/evaluate", data={"semantic": "false", "predictions": "learned"},
                     files={"gold_file": ("g.csv", buf.getvalue(), "text/csv")}).json()
    if not S.learned_screen_status()["available"]:
        assert ev["success"] is False and "learned screen" in ev["error"]
    n = len(tpl)
    monkeypatch.setattr(S, "run_learned_screen", lambda df, feats: {
        "available": True, "prob": [0.9] * n, "threshold": 0.5, "in_training": [False] * n})
    ev = client.post("/api/signals/corpus/evaluate", data={"semantic": "false", "predictions": "rules_or_learned"},
                     files={"gold_file": ("g.csv", buf.getvalue(), "text/csv")}).json()
    assert ev["success"] and ev["predictions"] == "rules_or_learned" and ev["recall"] == 1.0


def test_corpus_report_carries_metadata_warnings_and_learned_status(client):
    _login(client, "admin", "adminpassword")
    d = client.post("/api/signals/corpus", json={"semantic": False}).json()
    assert d["success"] and d["metadata"]["warnings"]          # NER-page documents have no publication date
    assert "available" in d["learned"]
