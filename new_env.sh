#!/usr/bin/env bash
# Create a brand-new, clean Python environment for Starfarm (starfarm/.venv).
#   ./new_env.sh           standard: web app + AgriSignal + LLM + translation + research
#   ./new_env.sh --full    + GLiNER2/PyTorch NER and Whisper transcription (~2-3 GB)
# Works on macOS 13+ (Apple silicon and Intel*), Linux. Windows: see README.
# (*) Intel Macs: NER is not available (PyTorch no longer ships Intel-Mac wheels).
set -euo pipefail
cd "$(dirname "$0")"
unset VIRTUAL_ENV CONDA_PREFIX 2>/dev/null || true      # ignore any other project's venv

if ! command -v uv >/dev/null 2>&1; then
  [ -x "$HOME/.local/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

EXTRAS=(--extra llm --extra translate --extra research)
if [ "${1:-}" = "--full" ]; then
  EXTRAS=(--all-extras)
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ]; then
    echo "Intel Mac: PyTorch/NER is unavailable; installing everything else."
    EXTRAS=(--extra llm --extra translate --extra research --extra embeddings --extra transcribe --extra vector)
  fi
fi

echo ">> Removing the old starfarm/.venv (if any)"
rm -rf .venv
echo ">> Creating a new environment with Python 3.12"
uv venv --python 3.12 .venv
echo ">> Installing packages (${EXTRAS[*]})"
uv sync "${EXTRAS[@]}"
echo
uv run starfarm check
cat <<'MSG'

Done. Start Starfarm with:
    source .venv/bin/activate
    starfarm demo
MSG
