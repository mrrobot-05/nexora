# Nexora developer tasks. Run from the repository root.
#
# Recipes use a POSIX shell (Git Bash or MSYS on Windows, sh on Linux/macOS).
# PY is auto-detected but can always be overridden on the command line, e.g.
#   make PY=.venv/bin/python test        (Linux/macOS)
#   make PY=.venv/Scripts/python.exe test  (Windows)
# If your interpreter lives elsewhere, pass its path the same way.

ifeq ($(wildcard .venv/bin/python),)
PY ?= .venv/Scripts/python.exe
else
PY ?= .venv/bin/python
endif

PYTHONPATH ?= src
COMPOSE ?= docker compose

.DEFAULT_GOAL := help

.PHONY: help check-venv venv install dev ui web-install web-dev web-build \
	test test-fast cov lint fmt typecheck eval ablation demo samples golden \
	docker-build docker-up docker-down clean reset-data check doctor

help: ## Show this help (default target)
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check-venv: ## Verify that .venv exists and PY points at it
	@test -d .venv || (echo "ERROR: .venv is missing; run 'make venv' first."; exit 1)
	@test -x "$(PY)" || (echo "ERROR: PY='$(PY)' is not executable. Override it, e.g. make PY=.venv/bin/python help (Linux) or make PY=.venv/Scripts/python.exe help (Windows)."; exit 1)

venv: ## Create the uv venv and install the project with dev extras
	uv venv .venv
	uv pip install --python "$(PY)" -e ".[dev]"

install: check-venv ## Install the project with dev extras into PY
	uv pip install --python "$(PY)" -e ".[dev]"

dev: check-venv ## Run the API with auto-reload on 127.0.0.1:8000
	PYTHONPATH=$(PYTHONPATH) "$(PY)" -m uvicorn nexora.api.app:app --host 127.0.0.1 --port 8000 --reload

ui: check-venv ## Run the Streamlit UI on 127.0.0.1:8501
	PYTHONPATH=$(PYTHONPATH) "$(PY)" -m streamlit run frontend/app.py --server.port=8501 --server.address=127.0.0.1

web-install: ## Install the web SPA dependencies in web/
	cd web && npm install

web-dev: ## Run the Vite dev server on 127.0.0.1:5173 (proxies /api and /health to :8000)
	cd web && npm run dev

web-build: ## Build the web SPA into web/dist (served by FastAPI at /)
	cd web && npm run build

test: check-venv ## Run the full pytest suite
	PYTHONPATH=$(PYTHONPATH) "$(PY)" -m pytest -q

test-fast: check-venv ## Run pytest excluding slow tests
	PYTHONPATH=$(PYTHONPATH) "$(PY)" -m pytest -q -m "not slow"

cov: check-venv ## Run pytest with a terminal coverage report
	PYTHONPATH=$(PYTHONPATH) "$(PY)" -m pytest -q --cov=src/nexora --cov-report=term-missing

lint: check-venv ## Ruff lint and format check
	"$(PY)" -m ruff check src tests frontend scripts
	"$(PY)" -m ruff format --check src tests frontend scripts

fmt: check-venv ## Apply ruff formatting and safe lint fixes
	"$(PY)" -m ruff format src tests frontend scripts
	"$(PY)" -m ruff check --fix src tests frontend scripts

typecheck: check-venv ## Run mypy over src
	PYTHONPATH=$(PYTHONPATH) "$(PY)" -m mypy src

eval: check-venv ## Run the golden-set evaluation
	PYTHONPATH=$(PYTHONPATH) "$(PY)" scripts/run_eval.py

ablation: check-venv ## Run the retrieval ablation study
	PYTHONPATH=$(PYTHONPATH) "$(PY)" scripts/run_ablation.py

demo: check-venv ## Seed the bundled demo corpus (idempotent)
	PYTHONPATH=$(PYTHONPATH) "$(PY)" scripts/seed_demo.py

samples: check-venv ## Regenerate the deterministic sample corpus
	PYTHONPATH=$(PYTHONPATH) "$(PY)" scripts/generate_samples.py

golden: check-venv ## Rebuild the golden evaluation set from the real pipeline
	PYTHONPATH=$(PYTHONPATH) "$(PY)" scripts/build_golden.py

docker-build: ## Build the Docker image via compose
	$(COMPOSE) build

docker-up: ## Start the API and UI in the background
	$(COMPOSE) up -d

docker-down: ## Stop the compose stack
	$(COMPOSE) down

clean: ## Remove caches only (keeps data/)
	"$(PY)" -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('.ruff_cache'), pathlib.Path('.mypy_cache')]]"
	-find . -type d -name __pycache__ -prune -exec rm -rf {} +

reset-data: check-venv ## Delete runtime data (5-second grace period to abort)
	@echo "WARNING: about to delete data/uploads, data/index, data/cache, data/traces, data/*.db"
	@echo "Press Ctrl-C within 5 seconds to abort..."
	@sleep 5
	"$(PY)" -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('data/uploads'), pathlib.Path('data/index'), pathlib.Path('data/cache'), pathlib.Path('data/traces')]]; [p.unlink(missing_ok=True) for p in pathlib.Path('data').glob('*.db*')]"

check: lint typecheck test ## Run lint, typecheck and the full test suite

doctor: check-venv ## Report local environment health (no network calls)
	PYTHONPATH=$(PYTHONPATH) "$(PY)" scripts/dev_check.py
