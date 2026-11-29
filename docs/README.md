# Documentation index

Start with the [project README](../README.md) for a 60-second tour. This index maps each document to its purpose; every link is relative to `docs/`.

## Architecture / Design

| File | Purpose |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Authoritative contract: data models, retrieval, workflow, validation, security and all `NEXORA_*` settings |
| [DECISIONS.md](DECISIONS.md) | Dated ADR log: why RRF, local embeddings, provider fallbacks, SQLite and no auth in v1 |

## Retrieval

| File | Purpose |
| --- | --- |
| [RETRIEVAL.md](RETRIEVAL.md) | Dense + sparse legs, RRF formula, hydration, fingerprint rebuilds and rerank details |

## Workflow & Validation

| File | Purpose |
| --- | --- |
| [WORKFLOW.md](WORKFLOW.md) | Compiled LangGraph nodes and edges, loop budgets, grading heuristic and abstention matrix |
| [VALIDATION.md](VALIDATION.md) | Citation/quote verification, injection redaction, exact thresholds and residual risks |

## Evaluation & Results

| File | Purpose |
| --- | --- |
| [EVALUATION.md](EVALUATION.md) | Golden-set format, metric formulas, CLI flags, `None` rules and verdict gates |
| [RESULTS.md](RESULTS.md) | Primary measurements: BGE/hash ablation, rerank delta and mock end-to-end harness |
| [RESULTS_RERANK.md](RESULTS_RERANK.md) | Cross-encoder study: quality deltas, regressions and controlled CPU latency windows |
| [RESULTS_LLM.md](RESULTS_LLM.md) | Real Gemini baseline, failure taxonomy, merged 41/48 run and honest caveats |
| [BENCHMARKS.md](BENCHMARKS.md) | Executive summary of the four measured tables with reproduction commands and limitations |

## Operations

| File | Purpose |
| --- | --- |
| [API.md](API.md) | HTTP endpoints, request/response shapes, error envelope and security headers |
| [UI.md](UI.md) | React SPA in `web/` and legacy Streamlit client: views, HTTP-client transport and theming risk |
| [FAQ.md](FAQ.md) | Short answers to reviewer questions with pointers to the owning document or code |
| [SECURITY.md](../SECURITY.md) | Vulnerability reporting policy |
| [CORPUS.md](CORPUS.md) | Deterministic five-document demo corpus and how the golden set is derived |
| [LLM_PROVIDERS.md](LLM_PROVIDERS.md) | Provider keys, models, free-tier limits and fallthrough order |
| [MCP_TESTING.md](MCP_TESTING.md) | Browser E2E validation: what was tested, evidence, what is not covered |

## Report

| File | Purpose |
| --- | --- |
| [report/Nexora-Technical-Report.pdf](report/Nexora-Technical-Report.pdf) | 26-page technical report |
| [report/report.html](report/report.html) | Its print-ready source |
