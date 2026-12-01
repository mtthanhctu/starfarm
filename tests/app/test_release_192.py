"""1.9.2: many links from one file (web + YouTube), and the AgriSignal 3.5 dashboard options on Upload corpus."""
import io
import os
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.services import links as LK

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
EN_CSV = open(os.path.join(ROOT, "research", "sample_data_en.csv"), "rb").read()


@pytest.fixture(scope="module")
def client():
    import main
    with TestClient(main.app) as c:
        c.post("/login", data={"username": "admin", "password": "adminpassword"}, follow_redirects=False)
        yield c


# ------------------------------------------------------------------ link parsing (pure)
def test_classify_and_normalise_youtube_forms():
    v = "https://www.youtube.com/watch?v=msHdoDc5M5s"
    for u in ("https://youtu.be/msHdoDc5M5s", "https://www.youtube.com/watch?v=msHdoDc5M5s&t=95s",
              "https://m.youtube.com/watch?v=msHdoDc5M5s&list=PLx", "https://www.youtube.com/shorts/msHdoDc5M5s",
              "https://www.youtube.com/embed/msHdoDc5M5s"):
        assert LK.classify(u) == ("youtube", v), u
    assert LK.classify("https://www.youtube.com/playlist?list=PL123")[0] == "youtube_list"
    assert LK.classify("https://www.youtube.com/@DJIAgriculture")[1] == "https://www.youtube.com/@DJIAgriculture/videos"
    assert LK.classify("https://www.irri.org/news")[0] == "web"
    assert LK.classify("ftp://x.org/a")[0] == "invalid"


def test_find_links_in_csv_xlsx_and_text():
    csv = ("title,link\nAWD,https://news.mongabay.com/a-b/\nVideo,youtu.be/vVma1ftZIdg\n"
           "Both,\"see https://www.irri.org/x, and www.cgiar.org/y.\"\n").encode()
    found = LK.find_links(csv, "links.csv")
    assert found == ["https://news.mongabay.com/a-b/", "https://youtu.be/vVma1ftZIdg",
                     "https://www.irri.org/x", "https://www.cgiar.org/y"]
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["note", "url"])
    ws.append(["a", "https://www.irri.org/news"])
    ws.append(["b", '=HYPERLINK("https://www.youtube.com/watch?v=yekM9ENQb7E","video")'])
    buf = io.BytesIO()
    wb.save(buf)
    assert LK.find_links(buf.getvalue(), "l.xlsx") == ["https://www.irri.org/news",
                                                       "https://www.youtube.com/watch?v=yekM9ENQb7E"]
    md = b"- [Article](https://www.weforum.org/stories/x/) and <https://youtu.be/msHdoDc5M5s>\n"
    assert LK.find_links(md, "list.md") == ["https://www.weforum.org/stories/x/", "https://youtu.be/msHdoDc5M5s"]


def test_sort_links_dedupes_and_expands_lists():
    calls = []

    def fake_expander(url, limit):
        calls.append((url, limit))
        return ["https://www.youtube.com/watch?v=AAAAAAAAAAA", "https://www.youtube.com/watch?v=msHdoDc5M5s"]

    res = LK.sort_links(["https://www.irri.org/n", "https://www.irri.org/n/", "https://youtu.be/msHdoDc5M5s",
                         "https://www.youtube.com/playlist?list=PL1", "not a link://", "https://www.youtube.com/feed"],
                        expand_lists=True, max_per_list=7, expander=fake_expander)
    assert res["web"] == ["https://www.irri.org/n"]
    assert res["youtube"] == ["https://www.youtube.com/watch?v=msHdoDc5M5s", "https://www.youtube.com/watch?v=AAAAAAAAAAA"]
    assert res["lists"][0]["videos"] == 1 and calls == [("https://www.youtube.com/playlist?list=PL1", 7)]
    assert res["duplicates"] == 2 and res["n_invalid"] == 2


def test_example_link_file_is_english_and_parses():
    raw = LK.example_csv()
    text = raw.decode("utf-8-sig")
    assert "url,type,note" in text
    res = LK.sort_links(LK.find_links(raw, "example.csv"), expand_lists=False)
    assert len(res["web"]) >= 5 and len(res["youtube"]) >= 3 and not res["n_invalid"]


# ------------------------------------------------------------------ pipeline endpoints
def test_import_endpoint_and_page(client, monkeypatch):
    assert "Import many links from a file" in client.get("/pipeline").text
    ex = client.get("/api/pipeline/links/example.csv")
    assert ex.status_code == 200 and b"mongabay" in ex.content
    monkeypatch.setattr(LK, "expand_youtube_list", lambda u, n: ["https://www.youtube.com/watch?v=BBBBBBBBBBB"])
    body = b"url\nhttps://www.irri.org/a\nhttps://www.youtube.com/playlist?list=PL9\nhttps://youtu.be/msHdoDc5M5s\n"
    d = client.post("/api/pipeline/links/import", files={"file": ("l.csv", body, "text/csv")},
                    data={"expand_lists": "true", "max_per_list": "5"}).json()
    assert d["success"] and d["web"] == ["https://www.irri.org/a"]
    assert set(d["youtube"]) == {"https://www.youtube.com/watch?v=BBBBBBBBBBB", "https://www.youtube.com/watch?v=msHdoDc5M5s"}
    assert client.post("/api/pipeline/links/import", files={"file": ("e.txt", b"no links here", "text/plain")}).json()["success"] is False


def test_youtube_link_in_web_box_is_moved_and_many_web_links_run_in_parallel(client, monkeypatch):
    from src.services import extractor
    from src.services import pipeline as P
    seen = []

    def fake_extract(url):
        seen.append(url)
        time.sleep(0.2)
        return {"text": f"In Soc Trang, the cooperative has adopted alternate wetting and drying on 120 hectares ({url}).",
                "metadata": {"title": url, "sitename": "Example News", "date": "2026-05-01"}}
    monkeypatch.setattr(extractor, "extract_url_content", fake_extract)
    urls = [f"https://news.example.org/{i}" for i in range(8)]
    r = client.post("/api/pipeline/jobs", json={"urls": urls + ["https://youtu.be/msHdoDc5M5s"]}).json()
    assert r["success"], r
    t0 = time.time()
    while True:
        job = client.get(f"/api/pipeline/jobs/{r['job_id']}").json()["job"]
        if job["status"] != "running":
            break
        assert time.time() - t0 < 60
        time.sleep(0.2)
    kinds = [it["kind"] for it in job["items"]]
    assert kinds.count("url") == 8 and kinds.count("youtube") == 1      # moved to YouTube, not fetched as a web page
    assert sorted(seen) == sorted(urls)
    assert P.CONCURRENCY["url"] >= 2
    assert sum(1 for it in job["items"] if it["status"] == "done") == 8


def test_limit_is_raised_to_200():
    from src.services import pipeline as P
    assert P.MAX_ITEMS >= 200


# ------------------------------------------------------------------ Upload corpus = 3.5 dashboard
def test_upload_columns_and_full_options(client):
    d = client.post("/api/signals/upload/columns", files={"file": ("s.csv", EN_CSV, "text/csv")}).json()
    assert d["success"] and d["guess"] == {"text": "content", "date": "date", "source": "source"} and d["rows"] == 5
    form = {"min_adoption": "3", "recent_months": "9", "semantic_budget": "0.05", "allow_next": "false",
            "backend": "tfidf", "sensitivity": "true", "learned": "true", "semantic": "true"}
    d = client.post("/api/signals/upload", files={"file": ("s.csv", EN_CSV, "text/csv")}, data=form).json()
    assert d["success"], d
    s = d["settings"]
    assert s["minimum_stage"] == "Implemented" and s["recent_months"] == 9 and s["semantic_budget"] == 0.05
    assert s["next_sentence"] is False and "TF-IDF" in s["text_representation"]
    assert all(r["adoption_stage"] in ("Implemented", "Scaled") for r in d["verify"])
    L = d["landscape"]
    assert L["points"] and {"practice", "adoption", "emergence", "stage"} <= set(L["points"][0])
    assert "sensitivity" in d and "recent_window" in d["sensitivity"]
    assert "learned" in d and "available" in d["learned"]


def test_upload_rejects_bad_options(client):
    for bad in ({"recent_months": "5"}, {"semantic_budget": "0.3"}, {"backend": "no-such-model"}, {"min_adoption": "1"}):
        d = client.post("/api/signals/upload", files={"file": ("s.csv", EN_CSV, "text/csv")}, data=bad).json()
        assert d["success"] is False, bad


def test_upload_gold_template_and_evaluation_on_the_uploaded_file(client):
    tpl = client.post("/api/signals/upload/gold-template", files={"file": ("s.csv", EN_CSV, "text/csv")})
    assert tpl.status_code == 200 and tpl.headers["content-type"].startswith("text/csv")
    gold = pd.read_csv(io.BytesIO(tpl.content), encoding="utf-8-sig")
    assert {"annotator_1", "annotator_2", "gold_verify"} <= set(gold.columns) and len(gold) == 5
    labels = [1, 1, 1, 0, 1]
    gold["annotator_1"], gold["annotator_2"], gold["gold_verify"] = labels, labels, labels
    buf = io.StringIO()
    gold.to_csv(buf, index=False)
    d = client.post("/api/signals/upload/evaluate",
                    files={"file": ("s.csv", EN_CSV, "text/csv"), "gold_file": ("g.csv", buf.getvalue().encode(), "text/csv")},
                    data={"predictions": "rules"}).json()
    assert d["success"], d
    assert d["n"] == 5 and d["agreement"]["complete"] and d["agreement"]["cohen_kappa"] == 1.0
    assert 0 <= d["f1"] <= 1


def test_signals_page_has_dashboard_controls_and_english_examples(client):
    html = client.get("/signals").text
    for s in ("Minimum verified adoption", "Recent window (months)", "Text representation", "Semantic candidate budget",
              "Resolve adoption in the next sentence", "Landscape", "Sensitivity", "Gold evaluation",
              "Benchmark of the AgriSignal 3.5 solutions", "Download an English example corpus"):
        assert s in html, s
    assert "Tại Sóc Trăng" not in html and "In Soc Trang, the Tan Phu cooperative" in html
    assert client.get("/api/signals/examples/corpus.csv").status_code == 200
    lex = client.get("/api/signals/examples/lexicon.json").json()
    assert "alternate wetting and drying" in lex["practice"]
