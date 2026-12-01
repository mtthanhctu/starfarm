import pytest

from src.routes.spaces import is_similar_triple
from src.services import signals as S


def test_is_similar_triple_returns_bool():
    assert is_similar_triple(("lúa st25", "trồng ở", "sóc trăng"), ("lúa st25", "trồng ở", "sóc trăng")) is True
    assert is_similar_triple(("lúa", "bị bệnh", "đạo ôn"), ("xoài", "bị bệnh", "thán thư")) is False
    assert is_similar_triple(("a", "x", "b"), ("a", "totally different", "b")) is False


def test_lexicon_from_entities_maps_slots_and_skips_numbers():
    lex = S.lexicon_from_entities({"variety": [{"text": "ST25"}], "quantity": [{"text": "300 ha"}],
                                   "disease": ["đạo ôn"], "crop": ["lúa"], "location": [{"text": "12"}]})
    assert lex == {"practice": ["ST25"], "problem": ["đạo ôn"]}


def test_merge_lexicons_dedupes_case_insensitively():
    assert S.merge_lexicons({"practice": ["IPM"]}, {"practice": ["ipm", "AWD"]}) == {"practice": ["IPM", "AWD"]}


def test_named_lexicon():
    assert "battambang" in S.available_lexicons()
    assert S.load_named_lexicon("battambang")["practice"]
    with pytest.raises(ValueError):
        S.load_named_lexicon("../../etc/passwd")


def test_production_config_refuses_defaults(monkeypatch):
    from src.core import appconfig
    monkeypatch.setenv("STARFARM_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", "starfarm-super-secret-key-123456")
    with pytest.raises(appconfig.ConfigError):
        appconfig.load_config()
    monkeypatch.setenv("SECRET_KEY", "x" * 40)
    monkeypatch.setenv("ADMIN_PASSWORD", "adminpassword")
    with pytest.raises(appconfig.ConfigError):
        appconfig.load_config()
    monkeypatch.setenv("ADMIN_PASSWORD", "a-strong-password!")
    cfg = appconfig.load_config()
    assert cfg.cookie_secure and cfg.storage == "mongo"
    monkeypatch.setenv("STARFARM_STORAGE", "memory")
    with pytest.raises(appconfig.ConfigError):
        appconfig.load_config()


def test_marked_html_handles_nested_markers_and_escapes():
    assert S.marked_html("a ⟦⟦IoT⟧⟧ b") == 'a <mark class="sig-mark">IoT</mark> b'
    assert S.marked_html("⟦<b>x</b>⟧") == '<mark class="sig-mark">&lt;b&gt;x&lt;/b&gt;</mark>'


def test_translate_falls_back_to_llm(monkeypatch):
    import asyncio
    from src.services import translate as T

    async def offline():
        return False, "timed out", []

    async def llm(text, s, t):
        return {"translated_text": "xin chào", "model_used": "LLM fallback (fake)", "usage": {}}

    monkeypatch.setattr(T, "check_connection", offline)
    monkeypatch.setattr(T, "translate_with_llm", llm)
    assert asyncio.run(T.translate_any("hello", "en", "vi"))["model_used"].startswith("LLM fallback")


def test_llm_chunking_keeps_all_text():
    from src.services.translate import _split_for_llm
    text = "\n".join(f"Đoạn {i}. " + "câu dài " * 80 for i in range(20))
    chunks = _split_for_llm(text, max_chars=1500)
    assert all(len(c) <= 1500 for c in chunks)
    assert "".join(chunks).replace("\n", "").replace(" ", "") == text.replace("\n", "").replace(" ", "")
