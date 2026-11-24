PY ?= python
PYTHONPATH=src
COMPOSE ?= docker compose

.PHONY: install dev ui test lint fmt eval docker-build docker-up clean

install:
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

dev:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m uvicorn nexora.api.app:app --host 127.0.0.1 --port 8000 --reload

ui:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m streamlit run frontend/app.py --server.port 8501

test:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m pytest

lint:
	$(PY) -m ruff check src tests frontend scripts
	$(PY) -m mypy src

fmt:
	$(PY) -m ruff format src tests frontend scripts
	$(PY) -m ruff check --fix src tests frontend scripts

eval:
	PYTHONPATH=$(PYTHONPATH) $(PY) scripts/run_eval.py

docker-build:
	$(COMPOSE) build

docker-up:
	$(COMPOSE) up -d

clean:
	$(PY) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('.ruff_cache'), pathlib.Path('.mypy_cache'), pathlib.Path('data/index'), pathlib.Path('data/uploads'), pathlib.Path('data/cache')]]"
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
