"""OpenAI-compatible LLM access for every DSPy feature (optional ``llm`` extra).

Point ``CONDUCTOR_API_BASE`` at any OpenAI-compatible server:

* the project's vLLM server (scripts/serve_gemma4b.sh),
* Ollama on a Mac:  ``CONDUCTOR_API_BASE=http://localhost:11434/v1``,
  ``CONDUCTOR_MODEL=qwen3:8b``,
* a hosted provider such as vilao.ai (https://api.vilao.ai/v1): also set
  ``CONDUCTOR_API_KEY`` and ``CONDUCTOR_MODEL``.

A hosted provider needs a bearer token; ``CONDUCTOR_API_KEY`` is sent as
``Authorization: Bearer ...`` on every call, so switching from a local vLLM to a
remote gateway is just those three lines in ``.env``. The key is never logged.

Fallback providers
------------------
``CONDUCTOR_FALLBACKS`` lists more providers, tried in order when the primary cannot
answer, so a dead server degrades the AI buttons instead of breaking them::

    CONDUCTOR_FALLBACKS=https://api.vilao.ai/v1|chib/deepseek-v4.1-flash|sk-abc...
    CONDUCTOR_FALLBACKS=https://a.example/v1|model-a|key-a;https://b.example/v1|model-b|key-b

One entry per provider: ``base|model|key``, entries separated by ``;``. ``model`` may be
left empty (discovered from ``/models``) and ``key`` may be left empty (a server that
needs none), so ``base`` alone is valid. ``|`` and ``;`` cannot appear in a key.

A provider that just failed is skipped for ``BREAKER_SECONDS`` and then tried again, so a
short outage does not pin the app to the fallback (and its bill) forever.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import re
import time
from dataclasses import dataclass

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("starfarm.llm")

DEFAULT_API_BASE = "https://www-conductor.quockhang.io.vn/v1"
BREAKER_SECONDS = 15.0

# A reasoning model (deepseek-v4.1-flash, Qwen3 thinking, ...) spends its first tokens on
# hidden reasoning and only then writes `content`. With a budget of 8 the whole request can
# be reasoning, `content` comes back empty and `finish_reason` is "length"; 64 leaves room
# for both.
PROBE_MAX_TOKENS = 64

LLM_INSTALL_HINT = "LLM features need the optional extra: `uv sync --inexact --extra llm`."


class LLMConnectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible endpoint: ``base_url`` + ``model`` + ``api_key``."""

    index: int
    base: str
    model: str = ""
    key: str = ""

    @property
    def label(self) -> str:
        return "primary" if self.index == 0 else f"fallback {self.index}"

    def describe(self) -> str:
        return f"{self.label} ({self.base})"

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    def masked_key(self) -> str:
        """Enough of the key to tell two keys apart in a log, never enough to use it."""
        if not self.key:
            return ""
        if len(self.key) <= 12:
            return "*" * len(self.key)
        return f"{self.key[:6]}...{self.key[-4:]}"


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _clean_base(value: str | None) -> str:
    return _clean(value).rstrip("/")


# Per-provider circuit breaker: "base|model" -> (monotonic time of the failure, reason).
# Keyed by endpoint rather than by index so editing CONDUCTOR_FALLBACKS reorders without
# leaving a stale mark on whatever now sits at that index.
_failures: dict[str, tuple[float, str]] = {}


def _pkey(p: Provider) -> str:
    return f"{p.base}|{p.model}"


def reset_state() -> None:
    """Forget every failure mark (used by tests and by `starfarm llm-check`)."""
    _failures.clear()


def providers() -> list[Provider]:
    """Every configured provider, primary first, as written in the environment."""
    out = [Provider(0,
                    _clean_base(os.getenv("CONDUCTOR_API_BASE", DEFAULT_API_BASE)),
                    _clean(os.getenv("CONDUCTOR_MODEL")),
                    _clean(os.getenv("CONDUCTOR_API_KEY")))]
    for n, entry in enumerate(_clean(os.getenv("CONDUCTOR_FALLBACKS")).split(";"), start=1):
        entry = entry.strip()
        if not entry:
            continue
        parts = [p.strip() for p in entry.split("|")]
        if len(parts) > 3 or not parts[0].lower().startswith(("http://", "https://")):
            logger.warning("Ignoring CONDUCTOR_FALLBACKS entry #%d: expected base|model|key, "
                           "starting with http:// or https://", n)
            continue
        base = _clean_base(parts[0])
        model = parts[1] if len(parts) > 1 else ""
        key = parts[2] if len(parts) > 2 else ""
        if (base, model) in {(p.base, p.model) for p in out}:
            continue                                    # listed twice: keep the first one
        out.append(Provider(len(out), base, model, key))
    return out


def _cooling(p: Provider) -> str:
    """The failure reason while the breaker is open for this provider, else ""."""
    record = _failures.get(_pkey(p))
    if not record:
        return ""
    when, reason = record
    return reason if time.monotonic() - when < BREAKER_SECONDS else ""


def _fail(p: Provider, reason: str) -> None:
    if _pkey(p) not in _failures:
        logger.warning("%s marked offline for %.0fs: %s", p.describe(), BREAKER_SECONDS, reason)
    _failures[_pkey(p)] = (time.monotonic(), reason)


def _ok(p: Provider) -> None:
    if _failures.pop(_pkey(p), None):
        logger.info("%s is answering again", p.describe())


def order() -> list[Provider]:
    """Providers to try, healthiest first: working ones in configured order, then the
    ones whose breaker is still open (a last chance that also lets them recover)."""
    ps = providers()
    return ([p for p in ps if not _cooling(p)] + [p for p in ps if _cooling(p)])


# --- the primary provider, for anything that just wants the configured values ----------

def api_base() -> str:
    return providers()[0].base


def api_key() -> str:
    """The bearer token, or "" when the server needs none (local Ollama/vLLM)."""
    return providers()[0].key


def auth_headers() -> dict:
    """Headers for the OpenAI-compatible HTTP calls; empty when no key is configured."""
    return providers()[0].headers()


def masked_key() -> str:
    return providers()[0].masked_key()


def is_installed() -> bool:
    return importlib.util.find_spec("dspy") is not None


def status() -> dict:
    ps = providers()
    return {"installed": is_installed(), "api_base": api_base(),
            "auth": bool(api_key()), "api_key": masked_key(),
            "providers": [{"provider": p.label, "api_base": p.base, "model": p.model,
                           "auth": bool(p.key), "key": p.masked_key(),
                           "cooling": bool(_cooling(p)), "reason": _cooling(p)} for p in ps],
            "online": any(not _cooling(p) for p in ps),
            "offline_reason": " | ".join(f"{p.describe()}: {_cooling(p)}"
                                         for p in ps if _cooling(p))}


# --- HTTP helpers ----------------------------------------------------------------------

def _auth_hint(p: Provider, code: int) -> str:
    if p.key:
        return (f"HTTP {code}: the key for {p.describe()} was rejected "
                f"({p.masked_key()}). Check the key.")
    if p.index == 0:
        return f"HTTP {code}: {p.describe()} needs an API key. Set CONDUCTOR_API_KEY in .env."
    return (f"HTTP {code}: {p.describe()} needs an API key. Add it as the third field of "
            "that CONDUCTOR_FALLBACKS entry.")


def _error_detail(resp) -> str:
    detail = (getattr(resp, "text", "") or "")[:300]
    try:
        data = resp.json()
    except Exception:
        return detail
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"])
    if isinstance(err, str) and err:
        return err
    if isinstance(data, dict) and data.get("message"):
        return str(data["message"])
    return detail


def _all_failed(errors: list[str]) -> LLMConnectionError:
    if not errors:
        return LLMConnectionError("No LLM provider is configured.")
    return LLMConnectionError("No LLM provider could answer. " + " | ".join(errors))


async def _probe_model(p: Provider) -> str:
    """Ask ``/models`` which model this provider serves (when CONDUCTOR_MODEL is unset)."""
    import httpx
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{p.base}/models", timeout=5.0, headers=p.headers())
    if resp.status_code == 200:
        data = resp.json()
        if data.get("data"):
            return str(data["data"][0]["id"])
        raise LLMConnectionError(f"{p.describe()} returned no model in /models")
    if resp.status_code in (401, 403):
        raise LLMConnectionError(_auth_hint(p, resp.status_code))
    raise LLMConnectionError(f"{p.describe()} returned HTTP {resp.status_code} on /models")


async def _model_for(p: Provider) -> str:
    """The model to ask this provider for; ``/models`` when none is configured."""
    return p.model or await _probe_model(p)


async def resolve() -> tuple[Provider, str]:
    """The first provider that can serve a request and the model to ask it for.

    When ``CONDUCTOR_MODEL`` names a model, nothing is probed — generation itself is the
    health check (``run_predictor``/``chat_completion`` move on to the next provider).
    """
    errors: list[str] = []
    for p in order():
        if p.model:
            return p, p.model
        try:
            model = await _probe_model(p)
        except LLMConnectionError as e:
            _fail(p, str(e))
            errors.append(str(e))
            continue
        except Exception as e:  # noqa: BLE001 - reported to the operator verbatim
            reason = f"{p.describe()}: {type(e).__name__}: {e}"
            _fail(p, reason)
            errors.append(reason)
            continue
        _ok(p)
        logger.info("Discovered model %s on %s", model, p.describe())
        return p, model
    raise _all_failed(errors)


async def get_conductor_model() -> str:
    """The model id to use, or a raise naming why no provider answered."""
    _provider, model = await resolve()
    return model


# --- DSPy ------------------------------------------------------------------------------

def _sampling_params() -> dict:
    """Sampling options for the request body.

    ``temperature`` and ``top_p`` are plain OpenAI fields that every compatible server
    accepts. ``top_k`` and ``min_p`` are vLLM/llama.cpp extras: a hosted gateway may reject
    an unknown field with HTTP 400, so they are only sent when they are set in the
    environment. An empty value means "let the server decide".
    """
    params: dict = {}
    for env, cast, kind in (("CONDUCTOR_TEMPERATURE", float, "plain"),
                            ("CONDUCTOR_TOP_P", float, "plain"),
                            ("CONDUCTOR_TOP_K", int, "extra"),
                            ("CONDUCTOR_MIN_P", float, "extra")):
        raw = os.getenv(env, "").strip()
        if raw == "":
            continue
        if kind == "extra" and not os.getenv("CONDUCTOR_SEND_VLLM_PARAMS", "").strip():
            continue
        try:
            params[env.split("_", 1)[1].lower()] = cast(raw)
        except ValueError:
            logger.warning(f"Ignoring {env}={raw!r}: not a valid number")
    return params


def _lm_for(p: Provider, model: str):
    """A DSPy LM bound to one provider. The provider is attached so ``run_predictor``
    knows which endpoint to move away from when a call fails."""
    import dspy
    # litellm retries a refused connection 3 times with backoff before giving up (~10 s of
    # waiting on a server we already know is dead). The fallback chain below does the
    # retrying instead, so the default is one attempt; set CONDUCTOR_NUM_RETRIES to keep
    # litellm's own backoff for a flaky-but-alive provider.
    retries = os.getenv("CONDUCTOR_NUM_RETRIES", "").strip()
    lm = dspy.LM(
        model=f"openai/{model}",
        api_base=p.base,
        # DSPy's openai/ provider insists on a key even when the server ignores it.
        api_key=p.key or "dummy",
        num_retries=int(retries) if retries.isdigit() else 0,
        **_sampling_params(),
    )
    try:
        lm._sf_provider = p
    except AttributeError:                      # pragma: no cover - defensive
        pass
    return lm


async def get_dspy_lm():
    if not is_installed():
        raise LLMConnectionError(LLM_INSTALL_HINT)
    provider, model = await resolve()
    return _lm_for(provider, model)


# litellm (used by DSPy) wraps HTTP problems in these classes. Matching by name keeps
# litellm an optional dependency of this module.
_PROVIDER_FAILURES = {
    "APIConnectionError", "APIConnectionTimeoutError", "APIError", "APIStatusError",
    "Timeout", "TimeoutError", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
    "ConnectError", "ReadError", "RemoteProtocolError", "ProxyError", "NetworkError",
    "AuthenticationError", "PermissionDeniedError", "RateLimitError",
    "ServiceUnavailableError", "InternalServerError", "NotFoundError", "BadGatewayError",
    # raised by _model_for() when a provider has no usable model: try the next one
    "LLMConnectionError",
}
# ...but these describe *our* request, which would fail the same way on any provider.
_NOT_PROVIDER_FAILURES = {
    "BadRequestError", "UnprocessableEntityError", "ContextWindowExceededError",
    "ContentPolicyViolationError", "JSONDecodeError", "ValidationError",
}
_FAILOVER_STATUSES = {401, 403, 404, 408, 409, 425, 429}


def _is_provider_failure(exc: BaseException) -> bool:
    """True when retrying the same request on another provider could succeed."""
    names = {c.__name__ for c in type(exc).__mro__}
    if names & _NOT_PROVIDER_FAILURES:
        return False
    if names & _PROVIDER_FAILURES:
        return True
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(code, int):
        return code in _FAILOVER_STATUSES or code >= 500
    text = f"{type(exc).__name__} {exc}".lower()
    return any(s in text for s in (
        "connection error", "connection refused", "timed out", "timeout", "rate limit",
        "service unavailable", "overloaded", "invalid api key", "authentication",
        "insufficient_quota"))


async def run_predictor(lm, predictor, **inputs):
    """Run a DSPy predictor in a worker thread, falling back to the next provider when the
    one behind ``lm`` cannot answer.

    ``dspy.context`` is entered inside the worker thread because DSPy settings are
    thread-local. A failure that is about the request (a bad signature, a parse error) is
    raised as-is: another provider would only fail again.
    """
    import dspy

    def _call(active_lm):
        with dspy.context(lm=active_lm):
            return predictor(**inputs)

    first = getattr(lm, "_sf_provider", None)
    seen = {_pkey(first)} if first else set()
    attempts: list[tuple[Provider | None, object]] = [(first, lm)]
    for p in order():
        if _pkey(p) in seen:
            continue
        seen.add(_pkey(p))
        attempts.append((p, None))

    errors: list[str] = []
    for p, active_lm in attempts:
        try:
            if active_lm is None:
                active_lm = _lm_for(p, await _model_for(p))
            result = await run_in_threadpool(_call, active_lm)
        except Exception as e:
            if not _is_provider_failure(e):
                raise
            reason = f"{type(e).__name__}: {e}"
            if p is None:
                errors.append(f"the given LM: {reason}")
            else:
                _fail(p, reason)
                errors.append(f"{p.describe()}: {reason}")
            logger.warning("Predictor failed on %s, trying the next provider: %s",
                           p.describe() if p else "the given LM", reason)
            continue
        if p is not None:
            _ok(p)
        if errors:
            logger.info("Predictor answered on %s after %d failed provider(s)",
                        p.describe() if p else "the given LM", len(errors))
        return result
    raise _all_failed(errors)


async def chat_completion(payload: dict, *, timeout: float = 60.0) -> tuple[dict, Provider]:
    """POST a ``/chat/completions`` body to the first provider that answers.

    ``payload["model"]`` may be empty; it is filled from the provider. Returns the decoded
    JSON and the provider that served it, so callers can name the model in their own logs.
    """
    import httpx

    errors: list[str] = []
    for p in order():
        body = dict(payload)
        try:
            if not body.get("model"):
                body["model"] = await _model_for(p)
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{p.base}/chat/completions", headers=p.headers(),
                                         json=body)
        except LLMConnectionError as e:
            _fail(p, str(e))
            errors.append(str(e))
            continue
        except (httpx.TimeoutException, httpx.RequestError) as e:
            reason = f"{p.describe()}: {type(e).__name__}: {e}"
            _fail(p, reason)
            errors.append(reason)
            continue
        if resp.status_code == 200:
            _ok(p)
            return resp.json(), p
        reason = f"HTTP {resp.status_code}: {_error_detail(resp)}"
        if resp.status_code in (401, 403):
            reason = _auth_hint(p, resp.status_code)
        if resp.status_code in _FAILOVER_STATUSES or resp.status_code >= 500:
            _fail(p, reason)
            errors.append(f"{p.describe()}: {reason}")
            continue
        # The request itself is wrong; every provider would reject it the same way.
        raise ValueError(f"{p.describe()}: {reason}")
    raise _all_failed(errors)


# --- diagnostics -----------------------------------------------------------------------

def log_dspy_prompt(signature, inputs: dict, action_name: str):
    """Logs DSPy ChatAdapter system message and formatted prompt (DEBUG level)."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    try:
        import dspy
        adapter = dspy.ChatAdapter()
        sys_msg = adapter.format_system_message(signature=signature)
        formatted_msgs = adapter.format(signature=signature, demos=[], inputs=inputs)
        logger.debug(f"=== [DSPy System Message - {action_name}] ===\n{sys_msg}")
        logger.debug(f"=== [DSPy Formatted Messages - {action_name}] ===\n{formatted_msgs}")
    except Exception as e:
        logger.debug(f"Could not log DSPy adapter prompt for '{action_name}': {e}")


async def check_connection() -> dict:
    """Probe every configured provider for real: /models (when needed), then one tiny
    completion. Returns a dict rather than raising so callers can show it as-is::

        {"ok": bool, "provider": str, "api_base": str, "auth": bool, "model": str,
         "error": str, "reply": str, "latency_ms": int, "attempts": [ {...}, ... ]}

    The completion step is what proves the key works for generation; some gateways list
    models anonymously but reject completions. Nothing here is logged with the key.
    """
    import httpx

    started_total = time.monotonic()
    result = {"ok": False, "provider": "", "api_base": api_base(), "auth": bool(api_key()),
              "model": _clean(os.getenv("CONDUCTOR_MODEL")), "error": "", "reply": "",
              "latency_ms": 0, "attempts": []}

    for p in order():
        started = time.monotonic()
        attempt = {"provider": p.label, "api_base": p.base, "auth": bool(p.key),
                   "key": p.masked_key(), "model": p.model, "ok": False, "error": "",
                   "reply": "", "note": "", "latency_ms": 0}
        try:
            model = await _model_for(p)
            attempt["model"] = model
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{p.base}/chat/completions",
                    headers=p.headers(),
                    json={"model": model, "max_tokens": PROBE_MAX_TOKENS,
                          "messages": [{"role": "user", "content": "Reply with the single word: ok"}]},
                )
            if resp.status_code != 200:
                reason = f"HTTP {resp.status_code}: {_error_detail(resp)}"
                attempt["error"] = (_auth_hint(p, resp.status_code)
                                    if resp.status_code in (401, 403) else reason)
                raise LLMConnectionError(attempt["error"])
            data = resp.json()
            message = (data.get("choices") or [{}])[0].get("message") or {}
            content = message.get("content") or ""
            if not content.strip() and message.get("reasoning_content"):
                # A reasoning model can fill the whole budget with hidden reasoning; the
                # provider still answered, so report that instead of an empty reply.
                content = message["reasoning_content"]
                attempt["note"] = "reasoning model: reply read from reasoning_content"
            attempt["reply"] = clean_dspy_output(content)[:120]
            attempt["ok"] = True
            _ok(p)
        except Exception as e:  # noqa: BLE001 - reported to the operator verbatim
            attempt["error"] = attempt["error"] or str(e)
            if not attempt["reply"]:
                _fail(p, attempt["error"])
        attempt["latency_ms"] = int((time.monotonic() - started) * 1000)
        result["attempts"].append(attempt)
        if attempt["ok"]:
            result.update(ok=True, provider=p.label, api_base=p.base, auth=bool(p.key),
                          model=attempt["model"], reply=attempt["reply"], error="")
            break

    if not result["ok"]:
        result["error"] = " | ".join(f"{a['provider']}: {a['error']}" for a in result["attempts"])
    result["latency_ms"] = int((time.monotonic() - started_total) * 1000)
    return result


def clean_dspy_output(text: str) -> str:
    """Removes DSPy internal tags like [[ ## completed ]], markdown fences, etc."""
    if not text:
        return ""
    text = re.sub(r'\[\[\s*##.*?\s*\]\]', '', str(text))
    text = re.sub(r'\[\[.*?\]\]', '', text)
    text = re.sub(r'```[a-zA-Z]*', '', text)
    text = text.replace('```', '')
    return text.strip()
