#!/usr/bin/env bash
# Starfarm demo for macOS / Linux: no Docker, no database setup.
# Installs `uv` (Astral's Python manager) if missing, then the app, then opens the browser.
set -euo pipefail
cd "$(dirname "$0")"
# Ignore any other project's activated virtualenv: Starfarm uses its own starfarm/.venv.
unset VIRTUAL_ENV CONDA_PREFIX 2>/dev/null || true

if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo "uv is not installed. Installing it from https://astral.sh/uv (official installer)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

echo "Installing Starfarm (first run takes a few minutes; later runs are instant)..."
uv sync --extra llm --extra translate --extra research
exec uv run starfarm demo "$@"
