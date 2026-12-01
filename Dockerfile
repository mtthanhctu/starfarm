# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# Starfarm application image (CPU). Reproducible: installs exactly uv.lock.
#
#   docker compose build                         # full platform (NER + LLM + ...)
#   docker compose build --build-arg EXTRAS=llm,embeddings   # light image, no torch
#
# PyTorch comes from the official CPU wheel index, so the image does not pull
# ~3 GB of CUDA libraries. For NVIDIA GPUs use Dockerfile.gpu.
# ---------------------------------------------------------------------------
ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# same uv minor version that wrote uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*

ARG EXTRAS="ner,llm,translate,embeddings,transcribe"
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy VIRTUAL_ENV=/app/.venv PATH="/app/.venv/bin:$PATH"
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./

RUN uv venv /app/.venv
# 1) requirements exactly as locked, for the chosen extras. torch/triton/nvidia/cuda
#    are dropped here and re-installed from the CPU wheel index in step 2, so the
#    image never carries the ~5 GB CUDA stack.
RUN flags=""; for e in ${EXTRAS//,/ }; do flags+=" --extra $e"; done; \
    uv export --frozen --no-dev --no-emit-project --no-hashes $flags -o /tmp/req-all.txt; \
    grep -viE '^(torch|triton|nvidia-|cuda-)' /tmp/req-all.txt > /tmp/req.txt
# 2) CPU-only torch at the locked version (only when the ner extra is selected).
#    The version is taken from the Linux resolution marker: the first `torch==`
#    line is the macOS one, which is pinned lower.
ARG TORCH_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    if grep -qE '^torch==' /tmp/req-all.txt; then \
      v="${TORCH_VERSION:-$(grep -E '^torch==' /tmp/req-all.txt | grep -v "sys_platform == 'darwin'" | head -1 | sed -E 's/^torch==([^ ;]+).*/\1/')}"; \
      uv pip install --index-url https://download.pytorch.org/whl/cpu "torch==${v}"; \
    fi
# 3) everything else. --torch-backend=cpu stops uv from resolving `torch` (pulled in
#    by peft/accelerate through GLiNER2) against PyPI, which would re-add the CUDA
#    wheels next to the CPU torch installed in step 2.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --torch-backend=cpu -r /tmp/req.txt
# (application code is copied into the runtime stage; it is run from /app, not installed)

# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 starfarm
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/starfarm/.cache/huggingface STARFARM_ENV=production
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
# download_models.py is stdlib-only; it fetches the BGE weights a few lines below.
COPY --chown=starfarm:starfarm research/download_models.py ./research/
COPY --chown=starfarm:starfarm main.py ./
COPY --chown=starfarm:starfarm agrisignal ./agrisignal
COPY --chown=starfarm:starfarm src ./src
# research/ is not a package, but src/services/ reads these files at runtime:
# sample_data_en.csv (example corpus), models/*.joblib (Explain TF-IDF / learned
# screen) and benchmark_output/ (3.5 benchmark panel).
COPY --chown=starfarm:starfarm research/sample_data_en.csv ./research/
COPY --chown=starfarm:starfarm research/models ./research/models
COPY --chown=starfarm:starfarm research/benchmark_output ./research/benchmark_output
# BGE weights for the H1 learned screen / Explain "Hybrid" (int8 ONNX, ~34 MB). They are
# gitignored, so there is no host copy to COPY; the image pulls them itself with the repo's
# own research/download_models.py, which also verifies the SHA-256 against the file the
# benchmark was produced with. DOWNLOAD_MODELS=auto (default) downloads only when the
# embeddings extra is selected, so a lite build stays lean; 0/1 forces it off/on.
# Needs network at build time; DOWNLOAD_MODELS=0 builds offline and leaves Hybrid disabled.
ARG EXTRAS
ARG DOWNLOAD_MODELS=auto
RUN set -eu; want="${DOWNLOAD_MODELS}"; \
    if [ "$want" = "auto" ]; then \
      case ",${EXTRAS}," in *,embeddings,*) want=1 ;; *) want=0 ;; esac; \
    fi; \
    if [ "$want" = "1" ]; then \
      python research/download_models.py bge \
      || { echo "ERROR: could not download the BGE weights." >&2; \
           echo "       Build offline with --build-arg DOWNLOAD_MODELS=0 to skip them" >&2; \
           echo "       (Explain 'Hybrid' and Evaluate 'learned' then stay disabled)." >&2; \
           exit 1; }; \
      chown -R starfarm:starfarm /app/research/models/bge-small-en-v1.5; \
    else echo "DOWNLOAD_MODELS=${want}: skipping the BGE weights"; fi
RUN mkdir -p /app/src/data/audio /home/starfarm/.cache/huggingface \
    && chown -R starfarm:starfarm /app/src/data /home/starfarm/.cache
USER starfarm
EXPOSE 8081
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8081/healthz || exit 1
# WORKERS: each worker loads its own NER model; keep it small.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port 8081 --workers ${WORKERS:-1} --proxy-headers --forwarded-allow-ips='*'"]
