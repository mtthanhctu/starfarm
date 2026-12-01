"""Innovation Pipeline: steps chain into each other and always end in innovation signals."""
import time

import pytest
from fastapi.testclient import TestClient

VI = ("Tại Sóc Trăng, Hợp tác xã Tân Phú đã áp dụng tưới ngập khô xen kẽ trên 120 ha để ứng phó xâm nhập mặn, "
      "giúp giảm 21% lượng nước so với vụ trước. Sở Nông nghiệp dự kiến triển khai bẫy pheromone thông minh trong vụ tới.")
EN = ("In Battambang, farmers have adopted drought-tolerant rice varieties on 120 hectares, cutting crop losses by 21% "
      "compared with the previous season.")


@pytest.fixture(scope="module")
def client():
    import main
    with TestClient(main.app) as c:
        c.post("/login", data={"username": "admin", "password": "adminpassword"}, follow_redirects=False)
        yield c


def wait(client, job_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/api/pipeline/jobs/{job_id}").json()["job"]
        if job["status"] != "running":
            return job
        time.sleep(0.3)
    raise AssertionError("pipeline did not finish")


def test_page_renders(client):
    r = client.get("/pipeline")
    assert r.status_code == 200 and "Innovation Pipeline" in r.text


def test_text_sources_run_end_to_end(client):
    r = client.post("/api/pipeline/jobs", json={"texts": [{"title": "Sóc Trăng", "text": VI}, {"title": "Battambang", "text": EN}],
                                               "final_scope": "batch"}).json()
    assert r["success"], r
    job = wait(client, r["job_id"])
    assert job["status"] == "done", job
    for it in job["items"]:
        st = {k: v["status"] for k, v in it["steps"].items()}
        assert st["ingest"] == "ok" and st["save"] == "ok" and st["signals"] == "ok"
        assert st["translate"] == "skipped"                    # not requested
        assert it["doc_id"]
    practices = {row["practice"] for row in job["result"]["verify"]}
    assert "tưới ngập khô xen kẽ" in practices and "drought-tolerant rice variety" in practices
    assert all(row["space_id"] for row in job["result"]["verify"])
    discover = {row["practice"]: row["adoption_stage"] for row in job["result"]["discover"]}
    assert discover.get("bẫy pheromone thông minh") == "Planned / recommended"
    # the Space document carries the analysis for the next steps / UI
    doc_page = client.get(f"/spaces/{job['items'][0]['doc_id']}").text
    assert "savedSignals" in doc_page
    x = client.get(f"/api/pipeline/jobs/{job['id']}/signals.xlsx")
    assert x.headers["content-type"].startswith("application/vnd.openxmlformats")


def test_url_source_with_mocked_extractor_and_failed_source(client, monkeypatch):
    from src.services import extractor

    def fake(url):
        if "bad" in url:
            raise ValueError("Failed to retrieve any content from the URL.")
        return {"text": EN, "markdown": EN, "metadata": {"title": "Mekong Times", "sitename": "mekong.example",
                                                         "date": "2026-08-12"}}
    monkeypatch.setattr(extractor, "extract_url_content", fake)
    r = client.post("/api/pipeline/jobs", json={"urls": ["https://news.example/a", "https://bad.example/b"],
                                               "translate_to": "vi"}).json()
    job = wait(client, r["job_id"])
    ok, bad = job["items"]
    assert ok["steps"]["ingest"]["status"] == "ok" and "mekong.example" in ok["steps"]["ingest"]["detail"]
    # no translator reachable in tests: the step is skipped and the chain continues with the original
    assert ok["steps"]["translate"]["status"] == "skipped" and ok["steps"]["signals"]["status"] == "ok"
    assert bad["status"] == "failed" and bad["steps"]["signals"]["status"] == "skipped"
    assert job["status"] == "done" and job["result"]["verify"]


def test_validation(client):
    assert client.post("/api/pipeline/jobs", json={}).json()["success"] is False
    assert client.post("/api/pipeline/jobs", json={"youtube": ["https://example.com/x"]}).json()["success"] is False
    assert client.get("/api/pipeline/jobs/000000000000000000000000").status_code == 404


def test_ner_and_prai_outputs_feed_the_signals(client, monkeypatch):
    """With (fake) GLiNER2 installed, NER entities and PRAI practices flow into steps 5-7."""
    from src.services import ner
    text = ("Nông dân ở Hậu Giang đã sử dụng chế phẩm Trichomix trên 50 ha, năng suất tăng 12% so với vụ trước. "
            "Huyện dự kiến thí điểm máy cấy lúa Kubota vào năm sau.")

    def fake_extract(t, labels, model_id="x"):
        keys = list(labels) if isinstance(labels, dict) else labels
        if "Practice" in keys:   # PRAI schema
            return {"entities": {"Practice": [{"text": "chế phẩm Trichomix", "confidence": 0.9},
                                              {"text": "phun thuốc bằng drone", "confidence": 0.6}],
                                 "Actor": [{"text": "Nông dân", "confidence": 0.8}]}}
        return {"entities": {"pesticide": [{"text": "chế phẩm Trichomix", "start": 31, "end": 49, "confidence": 0.9}],
                             "location": [{"text": "Hậu Giang", "start": 11, "end": 20, "confidence": 0.9}]}}

    monkeypatch.setattr(ner, "is_available", lambda: True)
    monkeypatch.setattr(ner, "extract_entities", fake_extract)
    monkeypatch.setattr(ner, "extract_with_schema",
                        lambda t, l, r, m="x": {"relation_extraction": {"cultivated_in": [("chế phẩm Trichomix", "Hậu Giang")]}})
    r = client.post("/api/pipeline/jobs", json={"texts": [{"title": "Hậu Giang", "text": text}], "relations": True}).json()
    job = wait(client, r["job_id"])
    it = job["items"][0]
    assert it["steps"]["ner"]["status"] == "ok" and "lexicon" in it["steps"]["ner"]["detail"]
    assert it["steps"]["prai"]["status"] == "ok" and it["steps"]["relations"]["status"] == "ok"
    assert "PRAI-A" in it["steps"]["signals"]["detail"] and "1 not in text" in it["steps"]["signals"]["detail"]
    # 'chế phẩm Trichomix' is not in the bundled lexicon: only the NER/PRAI output makes it a VERIFY signal
    assert any(row["practice"] == "chế phẩm Trichomix" for row in job["result"]["verify"])
