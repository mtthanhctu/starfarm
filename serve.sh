#!/usr/bin/env bash
# Development: MongoDB + Redis in Docker, app on the host with hot reload.
set -euo pipefail
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null 2>&1 || echo "note: ffmpeg not found - YouTube transcription will be unavailable."
[ -f .env ] || uv run starfarm env
docker compose up -d mongodb redis
exec uv run starfarm serve "$@"
