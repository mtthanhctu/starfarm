"""End-to-end tests of the Starfarm web app in demo mode (TestClient, no network)."""
import io
import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

DOC_TEXT = ("Tại Sóc Trăng, nông dân đã áp dụng giống lúa ST25 trên 300 ha để ứng phó xâm nhập mặn, "
            "năng suất tăng 15% so với vụ trước. Sở Nông nghiệp dự kiến triển khai chế phẩm Trichoderma "
            "trong vụ tới để phòng bệnh đạo ôn. Nhiều hộ chưa áp dụng tưới nhỏ giọt do thiếu vốn.")
ENTITIES = {"variety": [{"text": "ST25", "start": 37, "end": 41, "confidence": 0.9}],
            "location": [{"text": "Sóc Trăng", "start": 4, "end": 13, "confidence": 0.9}]}


@pytest.fixture(scope="module")
def client():
    import main
    with TestClient(main.app) as c:
        yield c


def login(c, user="admin", pw="adminpassword"):
    c.cookies.clear()
    r = c.post("/login", data={"username": user, "password": pw}, follow_redirects=False)
    assert r.status_code == 303, r.text
    return r


def save_doc(c, title="Doc A", text=DOC_TEXT):
    r = c.post("/spaces/save", json={"title": title, "text": text, "entities": ENTITIES,
                                     "labels": ["variety", "location"], "model": "gliner2-multi-v1"})
    assert r.json()["success"], r.text


def doc_id_by_title(c, title):
    page = c.get("/spaces").text
    import re
    for m in re.finditer(r'href="/spaces/([0-9a-f]{24})"', page):
        if title in c.get(f"/spaces/{m.group(1)}").text:
            return m.group(1)
    raise AssertionError("document not found")


def test_health_and_capabilities(client):
    assert client.get("/healthz").json()["status"] == "ok"
    caps = client.get("/api/capabilities").json()
    assert caps["env"] == "demo" and caps["features"]["agrisignal"]["ok"]


def test_login_page_and_demo_hint(client):
    r = client.get("/")
    assert r.status_code == 200 and "Demo mode" in r.text


def test_bad_login_shows_error(client):
    client.cookies.clear()
    r = client.post("/login", data={"username": "admin", "password": "nope"})
    assert "Incorrect username or password" in r.text


def test_pages_render_for_admin(client):
    login(client)
    for path in ("/dashboard", "/dashboard?view=apps", "/signals", "/spaces", "/settings", "/ner", "/extract"):
        r = client.get(path)
        assert r.status_code == 200, (path, r.status_code)
    assert "Innovation Signals" in client.get("/dashboard?view=apps").text


def test_api_requires_login(client):
    client.cookies.clear()
    assert client.post("/api/signals/analyze", json={"text": "x"}).status_code == 401


def test_analyze_text(client):
    login(client)
    d = client.post("/api/signals/analyze", json={"text": DOC_TEXT}).json()
    assert d["success"]
    stages = {c["practice"]: c["adoption_stage"] for c in d["candidates"]}
    assert stages["tưới nhỏ giọt"] == "Negated / discontinued"
    assert "<script" not in "".join(c["marked_html"] for c in d["candidates"])


def test_marked_html_escapes_untrusted_text(client):
    login(client)
    d = client.post("/api/signals/analyze",
                    json={"text": "Nông dân <script>alert(1)</script> đã áp dụng tưới nhỏ giọt trên 2 ha."}).json()
    html = "".join(c["marked_html"] for c in d["candidates"])
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_space_signals_prai_and_authz(client):
    login(client)
    save_doc(client, "Doc A")
    did = doc_id_by_title(client, "Doc A")
    assert "Adoption &amp; Evidence" in client.get(f"/spaces/{did}").text

    d = client.post(f"/spaces/{did}/signals/analyze", json={"use_ner": True, "use_prai": True}).json()
    assert d["success"] and d["saved"]
    st25 = [c for c in d["candidates"] if c["practice"] == "ST25"][0]
    assert st25["verify"] and st25["adoption_stage"] == "Implemented" and st25["evidence_tier"] == 3

    # No PRAI yet -> helpful message
    g = client.post(f"/spaces/{did}/prai/ground").json()
    assert not g["success"] and "PRAI" in g["error"]

    # Simulate PRAI output (LLM + GLiNER2) and ground it
    import asyncio
    from bson import ObjectId
    from src.core.database import get_db
    prai = {"ai": {"Practice": ["chế phẩm Trichoderma", "phun thuốc bằng drone"]},
            "gliner": {"Practice": [{"text": "ST25", "confidence": 0.8}]}}
    asyncio.run(get_db().spaces_documents.update_one({"_id": ObjectId(did)}, {"$set": {"prai": prai}}))
    g = client.post(f"/spaces/{did}/prai/ground").json()
    by = {p["practice"]: p for p in g["practices"]}
    assert by["phun thuốc bằng drone"]["status"] == "not_in_text"
    assert by["chế phẩm Trichoderma"]["adoption_stage"] == "Planned / recommended"
    assert by["ST25"]["verify"] is True
    page = client.get(f"/spaces/{did}").text
    assert "savedGrounding" in page

    # A relation with quotes must not break out of the HTML attribute
    evil = "x\" onmouseover=\"alert(1)"
    assert client.post(f"/spaces/{did}/relations/add",
                       json={"subject": evil, "predicate": "affected_by", "object": "o'); alert(2);//"}).json()["success"]
    page = client.get(f"/spaces/{did}").text
    assert 'onmouseover="alert(1)' not in page

    # Second (non-admin) user: can read and analyze (not saved), cannot modify
    assert client.post("/create-user", data={"username": "bob", "password": "secret123"},
                       follow_redirects=False).status_code == 303
    login(client, "bob", "secret123")
    assert client.get(f"/spaces/{did}").status_code == 200
    d = client.post(f"/spaces/{did}/signals/analyze").json()
    assert d["success"] and not d["saved"]
    for path, body in ((f"/spaces/{did}/relations/delete-all", None),
                       (f"/spaces/{did}/relations/add", {"subject": "a", "predicate": "b", "object": "c"}),
                       (f"/spaces/{did}/prai/clear", None)):
        r = client.post(path, json=body) if body else client.post(path)
        assert r.json()["success"] is False and "author" in r.json()["error"], path
    assert client.post("/settings/predicates/add_auto", json={"predicate": "x"}).json()["success"] is False


def test_search_with_regex_metacharacters(client):
    login(client)
    assert client.get("/spaces", params={"q": "((("}).status_code == 200


def test_corpus_excel_and_gold_evaluation(client):
    login(client)
    save_doc(client, "Doc B", "Hội thảo tại Cần Thơ giới thiệu nhiều công nghệ như cảm biến, IoT và drone trong nông nghiệp.")
    d = client.post("/api/signals/corpus", json={"semantic": False}).json()
    assert d["success"] and d["documents"] >= 2 and d["verify"]

    x = client.get("/api/signals/corpus.xlsx", params={"semantic": False})
    assert x.headers["content-type"].startswith("application/vnd.openxmlformats")
    sheets = pd.ExcelFile(io.BytesIO(x.content)).sheet_names
    assert "VERIFY" in sheets and "Run Metadata" in sheets

    tpl = pd.read_csv(io.BytesIO(client.get("/api/signals/corpus-gold-template.csv").content), encoding="utf-8-sig")
    tpl["gold_verify"] = [1 if "ST25" in t else 0 for t in tpl["text_for_annotation"]]
    buf = io.BytesIO(); tpl.to_csv(buf, index=False)
    ev = client.post("/api/signals/corpus/evaluate", data={"semantic": "false"},
                     files={"gold_file": ("gold.csv", buf.getvalue(), "text/csv")}).json()
    assert ev["success"], ev
    assert ev["recall"] == 1.0 and ev["tp"] >= 1 and ev["fp"] == 0

    # Partial Gold must be refused (no recall without every document labelled)
    tpl.loc[0, "gold_verify"] = None
    buf = io.BytesIO(); tpl.to_csv(buf, index=False)
    ev = client.post("/api/signals/corpus/evaluate",
                     files={"gold_file": ("gold.csv", buf.getvalue(), "text/csv")}).json()
    assert ev["success"] is False


def test_upload_corpus(client):
    login(client)
    csv = open(os.path.join(os.path.dirname(__file__), "..", "..", "research", "sample_data_en.csv"), "rb").read()
    d = client.post("/api/signals/upload", files={"file": ("s.csv", csv, "text/csv")}).json()
    assert d["success"] and d["documents"] == 5 and d["columns"]["text"] == "content"
    x = client.post("/api/signals/upload", data={"output": "xlsx"}, files={"file": ("s.csv", csv, "text/csv")})
    assert x.headers["content-type"].startswith("application/vnd.openxmlformats")


def test_ner_without_extra_is_graceful(client):
    from src.services import ner
    if ner.is_available():
        pytest.skip("GLiNER2 installed")
    login(client)
    r = client.post("/ner", data={"text": "ST25 rice", "labels": "variety"})
    assert r.status_code == 200 and "uv sync --inexact --extra ner" in r.text


def test_llm_offline_is_graceful(client):
    login(client)
    d = client.post("/settings/labels/suggest-definition", json={"name": "crop"}).json()
    assert d["success"] is False
