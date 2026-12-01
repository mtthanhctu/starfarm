"""Configuration of the LLM HTTP client for OpenAI-compatible gateways (e.g. vilao.ai).

These run without dspy and without network: they cover the parts that decide *what*
is sent (base URL, bearer token, model id, sampling fields), which is where a hosted
provider differs from the project's own vLLM server.
"""
import asyncio

import pytest

from src.services import llm
from src.services import translate as T


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("CONDUCTOR_API_BASE", "CONDUCTOR_API_KEY", "CONDUCTOR_MODEL",
              "CONDUCTOR_TEMPERATURE", "CONDUCTOR_TOP_P", "CONDUCTOR_TOP_K",
              "CONDUCTOR_MIN_P", "CONDUCTOR_SEND_VLLM_PARAMS", "CONDUCTOR_FALLBACKS",
              "TRANSLATE_API_KEY", "TRANSLATE_API_BASE"):
        monkeypatch.delenv(k, raising=False)
    llm.reset_state()


def test_api_base_strips_trailing_slash(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_API_BASE", "https://api.vilao.ai/v1/")
    assert llm.api_base() == "https://api.vilao.ai/v1"


def test_bearer_header_only_when_key_is_set(monkeypatch):
    assert llm.auth_headers() == {}
    assert llm.masked_key() == ""

    monkeypatch.setenv("CONDUCTOR_API_KEY", "sk-abcdefghijklmnop")
    assert llm.auth_headers() == {"Authorization": "Bearer sk-abcdefghijklmnop"}

    masked = llm.masked_key()
    assert masked == "sk-abc...mnop"
    assert "abcdefghij" not in masked          # not enough of the key to reuse it


def test_masking_a_short_key_hides_all_of_it(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_API_KEY", "short")
    assert llm.masked_key() == "*****"


def test_vllm_only_sampling_params_are_opt_in(monkeypatch):
    # Nothing configured: send nothing and let the server use its own defaults.
    assert llm._sampling_params() == {}

    monkeypatch.setenv("CONDUCTOR_TEMPERATURE", "0.3")
    monkeypatch.setenv("CONDUCTOR_TOP_P", "0.9")
    monkeypatch.setenv("CONDUCTOR_TOP_K", "20")
    monkeypatch.setenv("CONDUCTOR_MIN_P", "0.05")
    # temperature/top_p are plain OpenAI fields; top_k/min_p are vLLM extensions that a
    # gateway such as vilao.ai may reject with HTTP 400, so they stay out by default.
    assert llm._sampling_params() == {"temperature": 0.3, "top_p": 0.9}

    monkeypatch.setenv("CONDUCTOR_SEND_VLLM_PARAMS", "1")
    assert llm._sampling_params() == {"temperature": 0.3, "top_p": 0.9,
                                      "top_k": 20, "min_p": 0.05}


def test_a_non_numeric_setting_is_ignored_not_fatal(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_TEMPERATURE", "warm")
    assert llm._sampling_params() == {}


def test_model_id_keeps_its_vendor_prefix(monkeypatch):
    # vilao ids look like "chib/deepseek-v4.1-flash"; the slash must survive or the
    # request goes to the wrong model.
    monkeypatch.setenv("CONDUCTOR_MODEL", "chib/deepseek-v4.1-flash")
    assert asyncio.run(llm.get_conductor_model()) == "chib/deepseek-v4.1-flash"


def test_translate_server_uses_the_shared_key(monkeypatch):
    assert T._auth_headers() == {}
    monkeypatch.setenv("CONDUCTOR_API_KEY", "sk-shared")
    assert T._auth_headers() == {"Authorization": "Bearer sk-shared"}
    # A translation server on its own key overrides the shared one.
    monkeypatch.setenv("TRANSLATE_API_KEY", "sk-translate-only")
    assert T._auth_headers() == {"Authorization": "Bearer sk-translate-only"}


def test_401_without_a_key_says_what_to_set(monkeypatch):
    """A gateway that requires auth answers 401 on /models; the message must say so."""
    httpx = pytest.importorskip("httpx")

    class Resp:
        status_code = 401
        text = '{"error":{"message":"Missing authentication"}}'

        def json(self):
            return {"error": {"message": "Missing authentication"}}

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            return Resp()

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    monkeypatch.setenv("CONDUCTOR_API_BASE", "https://api.vilao.ai/v1")

    with pytest.raises(llm.LLMConnectionError) as e:
        asyncio.run(llm.get_conductor_model())
    assert "CONDUCTOR_API_KEY" in str(e.value)


def test_401_with_a_key_says_the_key_was_rejected(monkeypatch):
    httpx = pytest.importorskip("httpx")

    class Resp:
        status_code = 401
        text = "{}"

        def json(self):
            return {}

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            return Resp()

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    monkeypatch.setenv("CONDUCTOR_API_KEY", "sk-abcdefghijklmnop")

    with pytest.raises(llm.LLMConnectionError) as e:
        asyncio.run(llm.get_conductor_model())
    assert "rejected" in str(e.value)
    assert "sk-abcdefghijklmnop" not in str(e.value)   # the raw key is never in a message


# --- fallback chain -------------------------------------------------------------------

def test_a_fallback_entry_is_base_model_key(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_API_BASE", "https://primary.example/v1/")
    monkeypatch.setenv("CONDUCTOR_FALLBACKS",
                       "https://api.vilao.ai/v1|chib/deepseek-v4.1-flash|sk-one"
                       "; https://second.example/v1 || ")
    ps = llm.providers()
    assert [(p.base, p.model, p.key) for p in ps] == [
        ("https://primary.example/v1", "", ""),
        ("https://api.vilao.ai/v1", "chib/deepseek-v4.1-flash", "sk-one"),
        ("https://second.example/v1", "", ""),        # model and key both optional
    ]
    assert [p.label for p in ps] == ["primary", "fallback 1", "fallback 2"]


def test_an_unusable_fallback_entry_is_skipped_not_fatal(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_FALLBACKS",
                       "api.vilao.ai/v1|no-scheme|sk-x;"        # no http(s)://
                       "https://ok.example/v1|m1|sk-1|extra;"   # too many fields
                       "https://good.example/v1|m2|sk-2")
    assert [p.base for p in llm.providers()] == [
        "https://www-conductor.quockhang.io.vn/v1", "https://good.example/v1"]


def test_the_same_endpoint_is_only_tried_once(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_API_BASE", "https://api.vilao.ai/v1")
    monkeypatch.setenv("CONDUCTOR_MODEL", "chib/deepseek-v4.1-flash")
    monkeypatch.setenv("CONDUCTOR_FALLBACKS", "https://api.vilao.ai/v1|chib/deepseek-v4.1-flash|sk")
    assert len(llm.providers()) == 1


def test_a_failed_provider_moves_behind_the_healthy_one(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_FALLBACKS", "https://api.vilao.ai/v1|m|sk")
    primary, fallback = llm.providers()
    assert [p.label for p in llm.order()] == ["primary", "fallback 1"]

    llm._fail(primary, "connection refused")
    # Still listed — just last, so a recovered primary is used again after the window.
    assert [p.label for p in llm.order()] == ["fallback 1", "primary"]

    llm.reset_state()
    assert [p.label for p in llm.order()] == ["primary", "fallback 1"]


def test_only_provider_failures_are_retried_elsewhere():
    class APIConnectionError(Exception):
        pass

    class BadRequestError(Exception):
        pass

    class Status(Exception):
        status_code = 503

    assert llm._is_provider_failure(APIConnectionError("connection error"))
    assert llm._is_provider_failure(Status("boom"))
    assert llm._is_provider_failure(TimeoutError("timed out"))
    # 400/422 are about our request: the next provider would reject it identically.
    assert not llm._is_provider_failure(BadRequestError("bad body"))
    assert not llm._is_provider_failure(ValueError("could not parse output"))


def test_check_connection_reports_the_provider_that_answered(monkeypatch):
    httpx = pytest.importorskip("httpx")

    class Resp:
        def __init__(self, code, body):
            self.status_code, self._body = code, body
            self.text = str(body)

        def json(self):
            return self._body

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, **k):
            if "primary" in url:
                raise httpx.ConnectError("connection refused")
            # A reasoning model on a small budget: content empty, reasoning present.
            return Resp(200, {"choices": [{"message": {"content": "",
                                                       "reasoning_content": "We need say ok."}}]})

        async def get(self, *a, **k):     # /models, used when CONDUCTOR_MODEL is unset
            return Resp(200, {"data": [{"id": "some-model"}]})

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    monkeypatch.setenv("CONDUCTOR_API_BASE", "https://primary.example/v1")
    monkeypatch.setenv("CONDUCTOR_FALLBACKS", "https://api.vilao.ai/v1|m|sk-k")

    r = asyncio.run(llm.check_connection())
    assert r["ok"] and r["provider"] == "fallback 1" and r["api_base"] == "https://api.vilao.ai/v1"
    assert r["reply"] == "We need say ok."                 # never an empty 'reply'
    assert [a["ok"] for a in r["attempts"]] == [False, True]
    assert "sk-k" not in str(r)                            # the key is masked everywhere ok

