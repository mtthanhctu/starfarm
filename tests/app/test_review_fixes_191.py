"""Regression tests for the 1.9.1 review fixes (each test failed on 1.9.0)."""
import datetime
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agrisignal.agri_signal_engine import emergence_classes, magnitude, num, sentences
from src.core.utils import detect_text_language
from src.services import signals as S


# ----------------------------------------------------------------- emergence
def test_tied_emergence_is_undetermined_not_high():
    """1.9.0: three undated one-story practices were ALL 'cao' -> 'emerging innovation'."""
    texts = ["Hợp tác xã đã áp dụng tưới ngập khô xen kẽ trên 50 ha.",
             "In Battambang, farmers have adopted drought-tolerant rice varieties on 120 hectares.",
             "A cooperative piloted solar-powered irrigation pumps for 60 households."]
    df = pd.DataFrame({"space_id": list("abc"), "title": list("abc"), "Content": texts,
                       "date": [None] * 3, "source": [""] * 3})
    _, _, emerge, _, info = S.run_corpus(df, {}, 2, True)
    assert set(emerge["emergence_class"]) == {"chưa xác định"}
    classes = set(info["_feats"]["signal_class"])
    assert not any("ĐANG NỔI" in c or "emerging" in c for c in classes), classes
    report = S.corpus_report(S.run_corpus(df, {}, 2, True), df)
    assert all("undetermined" in r["signal_class"] for r in report["discover"])


def test_emergence_terciles_unchanged_when_values_differ():
    assert emergence_classes(np.array([0.0, 0.5, 1.0])) == ["thấp", "trung bình", "cao"]
    # ties at the minimum are never promoted
    assert emergence_classes(np.array([1 / 3, 1 / 3, 1 / 3, 1.0])) == ["thấp", "thấp", "thấp", "cao"]
    assert emergence_classes(np.array([0.0, 1.0])) == ["thấp", "cao"]


# ----------------------------------------------------------------- numbers and sentences
def test_english_thousands_separator():
    assert num("1,200") == 1200 and num("12,500") == 12500 and num("1,200.5") == 1200.5
    assert num("2,5") == 2.5 and num("1.200") == 1200 and num("1.200,5") == 1200.5     # Vietnamese kept
    assert magnitude("Income rose from 950 to 1,200 dollars per season.") == \
        magnitude("Income rose from 950 to 1200 dollars per season.")


def test_khmer_sentence_marks_split():
    s = sentences("កសិករបានប្រើប្រព័ន្ធស្រោចស្រពដោយតំណក់។ទិន្នផលកើនឡើងម្ភៃភាគរយក្នុងរដូវនេះ។")
    assert len(s) == 2


# ----------------------------------------------------------------- adoption cues
def stages(text):
    return {c["practice"]: c["adoption_stage"] for c in S.analyze_text(text)["candidates"]}


def test_noun_use_is_not_adoption():
    st = stages("The use of drones is still rare; few farmers have heard about drip irrigation.")
    assert st.get("drone") != "Implemented" and st.get("drip irrigation") != "Implemented", st
    assert stages("Farmers in Battambang use drones to spray rice.").get("drone") == "Implemented"


def test_vietnamese_bare_use_verbs():
    assert stages("Nông dân không sử dụng drone vì chi phí quá cao.").get("drone") == "Negated / discontinued"
    assert stages("Bà con ở Cần Thơ đã bắt đầu dùng drone phun thuốc từ năm ngoái.").get("drone phun thuốc") \
        == "Implemented"


def test_prai_grounding_needs_whole_words():
    r = S.ground_prai("The price of fertilizer rose sharply this season.", {"ai": {"Practice": ["rice"]}})
    assert r["practices"][0]["status"] == "not_in_text"


# ----------------------------------------------------------------- language detection
@pytest.mark.parametrize("text,lang", [
    ("เกษตรกรในจังหวัดพระตะบองได้ใช้ระบบน้ำหยดแล้ว ผลผลิตเพิ่มขึ้น 20%", "th"),
    ("កសិករនៅខេត្តបាត់ដំបងបានប្រើប្រព័ន្ធស្រោចស្រពដោយតំណក់", "km"),
    ("农民采用了滴灌技术", "zh"),
    ("Farmers adopted AWD.", "en"),
    ("Farmers in Cần Thơ and Đồng Tháp adopted alternate wetting and drying on 300 hectares last season.", "en"),
    ("Nông dân Cần Thơ đã áp dụng tưới ngập khô xen kẽ.", "vi"),
])
def test_language_detection(text, lang):
    assert detect_text_language(text) == lang


# ----------------------------------------------------------------- YouTube, transcription, URLs
def test_youtube_metadata_gives_date_and_channel():
    from src.services.transcribe import youtube_metadata
    m = youtube_metadata({"upload_date": "20250314", "channel": "VTC16", "duration": 600})
    assert m["published_at"] == datetime.datetime(2025, 3, 14, tzinfo=datetime.timezone.utc)
    assert m["channel"] == "VTC16"
    assert youtube_metadata({})["published_at"] is None


def test_whisper_model_size_is_validated():
    from src.services.transcribe import transcribe_audio
    with pytest.raises(ValueError):
        transcribe_audio("x.m4a", "someone/arbitrary-repo", "cpu")


@pytest.mark.parametrize("url", ["http://127.0.0.1:6379/", "http://localhost:27017", "http://169.254.169.254/latest/",
                                 "http://10.0.0.5/", "file:///etc/passwd"])
def test_extractor_refuses_local_addresses(url):
    from src.services.extractor import check_public_url
    with pytest.raises(ValueError):
        check_public_url(url)


def test_transcribe_template_escapes_video_title():
    from src.core.templates import templates
    evil = '"</script><script>alert(1)</script>'
    html = templates.env.get_template("transcribe.html").render(
        username="u", is_admin=False, devices=["cpu"], video_title=evil, transcript_text="x",
        active_page="transcribe", url="", model_size="base", device="cpu")
    assert "<script>alert(1)</script>" not in html


# ----------------------------------------------------------------- pipeline
@pytest.fixture(scope="module")
def client():
    import main
    with TestClient(main.app) as c:
        c.post("/login", data={"username": "admin", "password": "adminpassword"}, follow_redirects=False)
        yield c


def _wait(client, job_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/api/pipeline/jobs/{job_id}").json()["job"]
        if job["status"] != "running":
            return job
        time.sleep(0.3)
    raise AssertionError("pipeline did not finish")


def test_pipeline_translates_khmer_automatically(client, monkeypatch):
    from src.services import translate
    calls = []

    async def fake_translate(text, src, tgt):
        calls.append((src, tgt))
        return {"translated_text": "In Battambang, farmers have adopted drip irrigation on 40 hectares.",
                "model_used": "fake"}
    monkeypatch.setattr(translate, "translate_any", fake_translate)
    khmer = "កសិករនៅខេត្តបាត់ដំបងបានប្រើប្រព័ន្ធស្រោចស្រពដោយតំណក់លើផ្ទៃដី៤០ហិកតា។"
    r = client.post("/api/pipeline/jobs", json={"texts": [{"title": "Battambang (km)", "text": khmer}]}).json()
    job = _wait(client, r["job_id"])
    it = job["items"][0]
    assert calls == [("km", "en")]
    assert it["steps"]["translate"]["status"] == "ok" and "automatic" in it["steps"]["translate"]["detail"]
    assert any(row["practice"] == "drip irrigation" for row in job["result"]["verify"])


def test_pipeline_youtube_keeps_date_and_channel(client, monkeypatch):
    from src.services import transcribe as tr

    def fake_download(url, out_dir, meta=None):
        import os
        path = os.path.join(out_dir, "vid.m4a")
        open(path, "wb").close()
        if meta is not None:
            meta.update(tr.youtube_metadata({"upload_date": "20260105", "channel": "Nông nghiệp TV"}))
        return path, "Video"
    monkeypatch.setattr(tr, "is_available", lambda: True)
    monkeypatch.setattr(tr, "download_audio_from_youtube", fake_download)
    monkeypatch.setattr(tr, "transcribe_audio", lambda a, s, d: {"text": "Hợp tác xã đã áp dụng tưới ngập khô xen kẽ."})
    r = client.post("/api/pipeline/jobs", json={"youtube": ["https://www.youtube.com/watch?v=abcdefghijk"]}).json()
    job = _wait(client, r["job_id"])
    doc = client.get(f"/spaces/{job['items'][0]['doc_id']}").text
    assert "YouTube: Nông nghiệp TV" in doc and "05/01/2026" in doc


def test_language_detection_vietnamese_with_english_terms():
    assert detect_text_language("Mô hình IoT và drone tại HTX Tân Phú") == "vi"
    from research.benchmark_v35 import HERE
    pool = pd.read_csv(HERE / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv")
    langs = pd.Series([detect_text_language(t) for t in pool["Content"]]).value_counts()
    assert langs.get("en", 0) / len(pool) > 0.99          # the Battambang interviews are English
