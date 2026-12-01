# Starfarm — common tasks. Windows users: run the `uv run starfarm ...` commands
# shown on the right directly (see README), or use start_demo.bat.
.DEFAULT_GOAL := help
EXTRAS_STD  := --extra llm --extra translate --extra research
EXTRAS_FULL := --all-extras

help:            ## show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

install:         ## install core + LLM + embeddings + research (no torch)
	uv sync $(EXTRAS_STD)

install-full:    ## install everything incl. GLiNER2/torch and Whisper
	uv sync $(EXTRAS_FULL)

env:             ## create .env with random SECRET_KEY / admin password    = uv run starfarm env
	uv run starfarm env

demo: install    ## run without Docker (in-memory data)                     = uv run starfarm demo
	uv run starfarm demo

services:        ## start MongoDB + Redis in Docker for development
	docker compose up -d mongodb redis

dev: services    ## dev server with hot reload (databases in Docker)        = uv run starfarm serve
	uv run starfarm serve

up:              ## production stack in Docker (app + MongoDB + Redis)
	@test -f .env || uv run starfarm env
	docker compose up -d --build
	@echo "Starfarm is starting on http://localhost:$${STARFARM_PORT:-8081}  (docker compose logs -f app)"

up-lite:         ## Docker stack without torch/NER (small image)
	@test -f .env || uv run starfarm env
	STARFARM_EXTRAS=llm,translate,embeddings docker compose up -d --build

down:            ## stop the Docker stack (data volumes are kept)
	docker compose down

logs:            ## follow app logs
	docker compose logs -f app

research:        ## AgriSignal Streamlit research dashboard               = uv run starfarm research
	uv run starfarm research

benchmark:       ## AgriSignal Battambang benchmark (rules/TF-IDF; add models with ARGS=...)
	uv run python research/benchmark_v35.py $(ARGS)

test:            ## run all tests (demo mode, no network)
	uv run pytest

lint:            ## static checks
	uv run ruff check .

check:           ## list installed optional features
	uv run starfarm check

.PHONY: help install install-full env demo services dev up up-lite down logs research benchmark test lint check
