# Semantic Cache — developer tasks.
# Usage: `make <target>`. Requires Docker, Python venv, and requirements installed.
#
# On Windows without GNU Make, run the same commands manually, e.g.:
#   docker compose up --build -d
#   pytest -q
#   ruff check app tests scripts
#   python scripts/loadtest.py --n 2000 --concurrency 16
#   docker compose down

N ?= 2000
CONCURRENCY ?= 16

.PHONY: help up down build logs test lint fmt loadtest

help: ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-10s %s\n", $$1, $$2}'

up: ## Build and start the full stack (proxy, redis, prometheus, grafana)
	docker compose up --build -d

down: ## Stop and remove the stack
	docker compose down

build: ## Build the proxy image
	docker compose build

logs: ## Tail stack logs
	docker compose logs -f

test: ## Run the test suite
	pytest -q

lint: ## Lint with ruff
	ruff check app tests scripts

fmt: ## Auto-fix lint issues
	ruff check --fix app tests scripts

loadtest: ## Run the load test (override with N=... CONCURRENCY=...)
	python scripts/loadtest.py --n $(N) --concurrency $(CONCURRENCY)
