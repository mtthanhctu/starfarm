#!/usr/bin/env bash
# Full stack in Docker: app + MongoDB + Redis.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || python3 src/cli.py env   # stdlib only: works without uv
docker compose up -d --build
docker compose ps
echo "Starfarm: http://127.0.0.1:${STARFARM_PORT:-8081}   logs: docker compose logs -f app"
