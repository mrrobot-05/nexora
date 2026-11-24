# Contributing to Nexora

Thanks for helping. Nexora v1 is a local, single-user, offline-first agentic RAG
platform. Keep changes focused and respect the constraints below.

## Development setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"   # Windows: .venv\Scripts\python.exe
cp .env.example .env                                    # never commit real keys
python scripts/dev_check.py                             # or: make doctor
```

`make help` lists every task. The most useful ones:

```bash
make lint          # ruff check + ruff format --check
make fmt           # apply ruff formatting and safe fixes
make typecheck     # mypy src
make test-fast     # pytest -m "not slow"
make test          # full suite
make check         # lint + typecheck + full tests
```

Run these from the repository root. On Windows use Git Bash (or PowerShell with
GNU make installed); override the interpreter with `make PY=.venv/Scripts/python.exe <target>`
if auto-detection picks the wrong one.

## Architecture-doc-first rule

**Read and update `docs/ARCHITECTURE.md` before changing behaviour.** It is the
contract for data models, retrieval, LLM routing, evaluation and configuration.
If your change alters a setting, an API shape or a pipeline stage, update the
relevant section and `docs/DECISIONS.md` in the same commit. Do not change
`pyproject.toml` dependency lists without also regenerating
`requirements.txt` / `requirements-dev.txt` from the venv.

## Adding a golden evaluation case

1. Add the citable sentence to `V` / `FACTS` in `scripts/generate_samples.py` and
   include it verbatim in the relevant sample document generator. Run
   `make samples` — `_verify_facts()` fails if an anchor is missing.
2. Add a case to `CASES` in `scripts/build_golden.py` with `id`, `query`, `facts`,
   `files`, `expected_answer`, `difficulty`, `tags` and `notes`. Anchors must be
   verbatim substrings of the chosen sample files; cross-document cases list
   several anchors and restrict `files` to documents that actually support them.
   Use `must_contain` / `must_not_contain` to guard against distractor answers.
3. Run `make golden`, then `make test` (especially `tests/test_golden_dataset.py`
   and `tests/test_eval_dataset.py`). Chunk IDs are derived from the real
   ingestion pipeline — never hand-write them.

## Commit style

Use [Conventional Commits](https://www.conventionalcommits.org/):
`feat(indexing): add hybrid rerank`, `fix(api): validate upload size`,
`docs(arch): clarify trace path`, `chore: ci, container, pre-commit and developer tooling`.
Keep one logical change per commit and run `make check` before pushing.

## No paid API constraint

v1 must remain free to run. Use only free-tier providers (Gemini free tier,
OpenRouter `:free` models, OpenCode Zen free models, NVIDIA NIM free tier) or the
fully offline `mock` provider and `hash` embeddings. Never introduce a paid
embedding, rerank or LLM service as a default, and never make a network call in
unit tests (mark such tests `network` / `integration`). See `docs/ARCHITECTURE.md`
§11 for the full non-goals list.
