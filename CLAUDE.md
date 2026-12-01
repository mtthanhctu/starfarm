# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Package manager is `uv` (dependencies in `pyproject.toml`, locked in `uv.lock`; heavy features are extras).

```bash
uv sync --extra llm --extra translate --extra research   # standard (no torch)
uv sync --all-extras                 # + GLiNER2/torch (ner) and Whisper (transcribe)

uv run starfarm demo                 # no Docker: in-memory Mongo/Redis (STARFARM_ENV=demo)
docker compose up -d mongodb redis && uv run starfarm serve   # development, hot reload
python3 src/cli.py env && docker compose up -d --build        # production stack
uv run starfarm check                # which optional features are installed
uv run starfarm research             # AgriSignal Streamlit research dashboard

uv run pytest                        # tests run in demo mode, no services needed
uv run ruff check .
make help                            # shortcuts (macOS/Linux)
./scripts/export_requirements.sh     # after `uv lock`: refresh requirements*.txt for pip users
```

Supported Python: 3.11-3.14 (`.python-version` = 3.12 for uv). `src/core/preflight.py` (stdlib only) runs first in `main.py` and the CLI: it reports missing dependencies, unsupported Python, and the unrelated PyPI `bson` package shadowing pymongo's `bson` (never add `bson` as a dependency).

ffmpeg is needed only for transcription. `scripts/serve_*.sh` run the external LLM/translation servers the app calls over HTTP.

## Environment

Configuration is via `.env` (loaded with `python-dotenv`; template `.env.example`; `starfarm env` generates secrets). `src/core/appconfig.py` validates it: `STARFARM_ENV` = `demo` (in-memory storage) | `development` | `production` (refuses default SECRET_KEY/admin password). Key variables:

- `MONGO_URI`, `REDIS_HOST`/`REDIS_PORT` — datastore connections (`src/core/database.py`)
- `QDRANT_HOST`/`QDRANT_PORT`/`QDRANT_GRPC_PORT`/`QDRANT_PREFER_GRPC` — vector DB (`src/services/qdrant.py`)
- `CONDUCTOR_API_BASE` — OpenAI-compatible LLM endpoint used for all DSPy-based generation features (default `https://www-conductor.quockhang.io.vn/v1`)
- `TRANSLATE_API_BASE` — OpenAI-compatible endpoint for the TranslateGemma model (default `https://www-translate.quockhang.io.vn/v1`)
- `ADMIN_USERNAME`/`ADMIN_PASSWORD` — seeded on first boot if no admin user exists
- `SECRET_KEY` — JWT signing key (>= 32 chars; required in production), `COOKIE_SECURE`, `SESSION_TTL_SECONDS`
- `CONDUCTOR_MODEL`, `CONDUCTOR_API_KEY` — optional; any OpenAI-compatible server (e.g. Ollama `http://localhost:11434/v1`, or a hosted gateway such as `https://api.vilao.ai/v1` with `CONDUCTOR_MODEL=chib/deepseek-v4.1-flash`). The key is sent as `Authorization: Bearer`; `starfarm llm-check` probes every configured endpoint and key from `.env`
- `CONDUCTOR_FALLBACKS` — optional; further providers tried in order when the one above cannot answer. Entries `base|model|key` separated by `;` (`model` and `key` may be empty). A provider that just failed is skipped for 15s and then retried; `CONDUCTOR_NUM_RETRIES` overrides litellm's own per-provider retries (default 0 so the chain takes over at once)
- `NER_PRELOAD` — load GLiNER2 at startup (default true outside demo)
- `HF_TOKEN`, `DEEPSEEK_API_KEY`, `NVIDIA_API_KEY`, `OPENROUTER_API_KEY` — provider keys for optional model backends

## Architecture

Starfarm is a FastAPI server-rendered (Jinja2, no SPA/JS framework) admin console for building an agricultural knowledge graph from unstructured text. There is no separate frontend build step — templates in `src/templates/` are rendered directly by FastAPI routes, styled via `src/static/style.css` per the design language in `DESIGN.md`.

**Entry point (`main.py`)**: constructs the `FastAPI` app, runs `lifespan` startup logic (init Mongo/Redis, seed the default admin user, backfill `DEFAULT_SETTINGS` onto any user missing them or running an old settings shape, pre-load the NER model), and wires up the routers from `src/routes/`. `/` (login) and `/dashboard` are defined directly in `main.py`; every other page/action lives in a router module.

**Two code bases**: the STAR-FRAM web platform (`main.py`, `src/`) and the vendored AgriSignal 3.5 engine (`agrisignal/`, pure pandas/sklearn, deterministic rule engine: adoption ladder −1..4, evidence tier 0–3, emergence, Gold evaluation). `src/services/signals.py` is the bridge (NER/PRAI → lexicon, admin-uploaded lexicons in `db.lexicons`, PRAI-A grounding, Spaces corpus runs, Gold F1 with two-annotator Cohen κ, the optional 3.5 H1 learned screen from `research/models/verify_classifier.joblib`). `corpus_frame` uses only real `published_at`/`source` metadata (never save time or username); `tests/app/test_agrisignal_35_conformance.py` guards conformance with 3.5; `agrisignal/explain.py` implements word-level LIME and Kernel SHAP (exact Shapley values up to 11 distinct words, ERASER faithfulness) for three predictors (rules, `research/models/tfidf_verify.joblib`, H1), bridged by `src/services/explain.py` and `POST /api/signals/explain` (Signals → Explain tab); `research/explain_eval.py` evaluates them; `src/routes/signals.py` serves `/signals` and the Space "Adoption & Evidence" tab. `research/` holds the Streamlit dashboard, benchmarks and Battambang data (scripts add the repo root to `sys.path`). Optional dependencies (torch, gliner2, dspy, whisper) are imported lazily; `src/services/capabilities.py` reports what is installed.

**Innovation Pipeline (`src/services/pipeline.py`, `src/routes/pipeline.py`, `/pipeline`)**: background job (asyncio task; state in `db.pipeline_jobs`, interrupted jobs marked failed at startup) chaining ingest → translate (`translate_any`: TranslateGemma, else LLM) → NER → save Space doc (with `source`, `source_url`, `published_at`) → PRAI (`src/services/prai.py`, shared with Spaces routes) → relations → AgriSignal signals + PRAI-A → batch-level corpus report. Optional steps are skipped with a reason, never block the chain.

**Layering**: `src/routes/*` (HTTP handlers, session/auth checks, Jinja2 `TemplateResponse` rendering) → `src/services/*` (stateless business logic: model inference, HTTP calls to external LLM servers, vector DB client) → `src/core/*` (cross-cutting: db connections, auth/session primitives, shared config/templates/utils). Routes talk to Mongo/Redis directly via `get_db()`/`get_redis()` rather than through a repository layer.

**Auth**: `src/core/auth.py` issues a JWT (HS256) on login, storing a mirror record in Redis keyed `session:{username}:{jti}` with a TTL; `get_session()` requires both a valid signature *and* a live Redis key, so `delete_session()` (logout) revokes instantly by deleting the Redis key regardless of JWT expiry. The `session_id` cookie carries the JWT. Older routes read the `session_id` cookie and call `get_session()` manually; new code uses the dependencies in `src/core/deps.py` (`require_user`, `require_admin`, `load_space_doc`, `can_edit`). Space documents can be modified only by their author or an admin. A global HTTPException handler returns `{success: false, error, detail}`, which the front-end expects.

**User settings / entity schema (`src/core/config.py`, `src/routes/settings.py`)**: each user document in Mongo has a `settings` sub-document with `language` (`en`/`vi`) and `labels` (the NER entity schema: name + bilingual `desc_en`/`desc_vi`, optionally cached `queries_en`/`queries_vi` RAG queries). `DEFAULT_SETTINGS` in `config.py` is the agricultural entity schema (crop, disease, pest, pesticide, fertilizer, variety, symptom, pathogen, season, person, organization, location, date, quantity) and is what gets seeded/backfilled for users. Relationship predicates are stored in `db.predicates` (global, admin-managed) and seeded from `DEFAULT_PREDICATES` via `get_predicates(db)` in `config.py`.

**NER (`src/services/ner.py`, `src/routes/ner.py`)**: optional extra `ner`, GLiNER2 pinned to commit 8f3fc39 (the 2.x API differs); wraps `GLiNER2` (fastino) as a module-level singleton (`_model`/`_model_name`), auto-selecting device via `get_device()` (CUDA > MPS > CPU) and quantizing on GPU/MPS but not CPU. `load_model()` swaps/unloads the model if a different `model_id` is requested. `extract_entities()` uses `extract_entities_long` (chunked, with spans + confidence) so it works on long documents. Two models are registered in `AVAILABLE_MODELS` (multilingual vs. English-only). A monkeypatch replaces GLiNER2's internal DataLoader with a tqdm-wrapped version purely for progress logging.

**LLM generation via DSPy (`src/services/llm.py`, re-exported from `src/routes/settings.py`)**: all "AI suggest/generate" features (label definitions, predicate definitions, RAG query enhancement, KG relation suggestions in `spaces.py`) go through `get_dspy_lm()` and `run_predictor()` (runs the predictor in a threadpool with `dspy.context` inside the thread), which resolves a `dspy.LM` pointed at `CONDUCTOR_API_BASE` using the OpenAI-compatible `openai/<model_id>` provider prefix. It is addressed exactly like the OpenAI SDK (`base_url` → `CONDUCTOR_API_BASE`, `api_key` → `CONDUCTOR_API_KEY`, `model` → `CONDUCTOR_MODEL`, so hosted ids such as `chib/deepseek-v4.1-flash` pass through unchanged). `_sampling_params()` sends only `temperature`/`top_p` by default: `top_k`/`min_p` are vLLM extensions a hosted gateway may reject, so they are sent only with `CONDUCTOR_SEND_VLLM_PARAMS=1`. **Provider fallback**: `providers()` builds an ordered list (primary `CONDUCTOR_*` then each `CONDUCTOR_FALLBACKS` entry) and `order()` moves a provider that just failed to the back for `BREAKER_SECONDS=15` — that per-provider breaker replaces the old single global one. `get_dspy_lm()` binds the chosen `Provider` onto the LM as `_sf_provider`, and `run_predictor()` moves to the next provider when the call fails in a way that belongs to the provider (`_is_provider_failure()`: connection/timeout/401/429/5xx); errors about the request itself (400/422/parse) are raised as-is. `chat_completion()` is the same chain for raw HTTP callers (the translate LLM fallback). `check_connection()` (CLI: `starfarm llm-check`, `--keep-breaker` to keep existing marks) probes every provider and reports which one answered; a reasoning model's empty `content` is read from `reasoning_content` (probe budget `PROBE_MAX_TOKENS=64`, not 8). The raw key never appears in a message or log (only `Provider.masked_key()`, e.g. `sk-abc...wxyz`). `src/services/translate.py` implements the same circuit-breaker pattern independently for `TRANSLATE_API_BASE` (module-level `_translate_online`/`_translate_last_checked`/`_translate_offline_reason` globals) — that breaker and the LLM provider chain are not shared.

**Translation (`src/services/translate.py`)**: chunks input with Chonkie's `RecursiveChunker` (gpt2 tokenizer, 1500-token chunks) to stay under the TranslateGemma context window, then calls the OpenAI-compatible `/chat/completions` endpoint with a custom prompt format `<<<source>>>{lang}<<<target>>>{lang}<<<text>>>{chunk}`. `translate_text_stream()` streams the first `stream_limit` chunks token-by-token via SSE while translating the remaining chunks concurrently in the background with `asyncio.gather`, then flushes them in order once streaming finishes. Every call carries `_auth_headers()`, which sends `TRANSLATE_API_KEY` (falling back to `CONDUCTOR_API_KEY`), so a hosted translation server needs no separate wiring.

**Transcription (`src/services/transcribe.py`, `src/routes/transcribe.py`)**: downloads audio from a validated YouTube URL via `yt-dlp` into `src/data/audio/`, transcribes with faster-whisper/mlx-whisper depending on platform, and always deletes the temporary audio file in a `finally` block after the request completes (no persistent audio storage).

**Spaces / Knowledge Graph (`src/routes/spaces.py`)**: "Spaces" documents (`db.spaces_documents`) are saved NER extraction results (title, text, entities, labels, model) that a user can revisit to build a relationship graph on top of the previously extracted entities. Relations are stored as a `relations` array of `{subject, predicate, object}` triples embedded directly in the document (no separate edges collection). Two ways to populate relations: `auto-extract` runs GLiNER2's relation-extraction schema (`model.create_schema().relations(...)`) directly against the registered predicates; `suggest` instead prompts the LLM (via DSPy) for candidate triples as a text format (`Subject | Predicate | Object` per line) that the user must review/accept — these are two distinct extraction strategies living side by side. Mutations (relations, PRAI, delete) are limited to the author or an admin. GLiNER2 calls run in a threadpool (`extract_entities`, `extract_with_schema` in `src/services/ner.py`, guarded by a lock).

**Entity highlighting (`src/core/utils.py`)**: `build_highlighted_html()` is shared between the NER page and the Spaces detail page — it takes raw text plus a `{label: [entities]}` dict, resolves overlapping spans (keeping the longest at each start position), and wraps matches in `<span>` tags colored by a fixed palette of 8 CSS classes (`NER_TAG_CLASSES`) cycled by label index.

**Extraction from URLs (`src/services/extractor.py`)**: uses `trafilatura` to fetch and extract both markdown and plain-text content plus metadata from an arbitrary URL, feeding the same downstream NER/Spaces pipeline.

**Qdrant (`src/services/qdrant.py`)**: a thin `QdrantService` wrapper (collections, upsert, vector search) — present in the codebase but not yet wired into any route; likely intended as the retrieval backend for the cached bilingual RAG queries generated in `settings.py`.
