#!/usr/bin/env bash
# Production on the host (databases in Docker). Prefer `docker compose up -d --build` (run_docker.sh).
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || uv run starfarm env --mode production
docker compose up -d mongodb redis
exec uv run starfarm serve --prod --workers "${WORKERS:-1}"
