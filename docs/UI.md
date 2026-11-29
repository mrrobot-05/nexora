# Nexora UI (Streamlit)

The UI is a thin HTTP client of the FastAPI service. It never imports
`nexora.*`, never calls the graph directly and never shells out to `make` or a
seed script. The only entrypoint is `frontend/app.py`; the transport lives in
`frontend/api_client.py`; pure formatting helpers live in
`frontend/ui_helpers.py`.

## Web SPA (`web/`)

A React + Vite single-page app lives in `web/`. It has four pages — **Ask**,
**Documents**, **Evaluation** and **Traces** — and calls the same FastAPI HTTP
API; it never imports `nexora.*`.

- **Development:** run `make dev` (API on `:8000`) and `make web-dev` (Vite on
  `:5173`) in two terminals. Vite proxies `/api` and `/health` to
  `http://127.0.0.1:8000`, so no CORS setup is needed.
- **Build and serve:** run `make web-install` once, then `make web-build` to
  produce `web/dist`. `create_app()` mounts that directory at `/` only when it
  exists, so FastAPI serves the SPA and its assets on `:8000` alongside
  `/health`, `/docs`, `/openapi.json` and `/api/*`. With no `web/dist` the API
  starts normally and serves just the JSON endpoints.
- **Requirements:** Node.js 20+ and npm for the SPA; neither is needed for the
  Python API or its tests.

The Streamlit app in `frontend/` remains the legacy client and is still
supported. Everything below describes it.

## Running it

```bash
make dev     # terminal 1: FastAPI on 127.0.0.1:8000
make ui      # terminal 2: Streamlit on 127.0.0.1:8501
```

To point the UI at another backend, set `NEXORA_API_BASE_URL` in the
environment of the **Streamlit** process, for example:

```bash
NEXORA_API_BASE_URL=http://192.168.1.20:8000 make ui
```

An optional `NEXORA_API_KEY` is sent as `Authorization: Bearer …` (v1 has no
auth, but a reverse proxy in front of the API may require it). The client is
created once per process via `@st.cache_resource`; changing the environment
variable requires restarting Streamlit (or clearing its resource cache).
`frontend/.streamlit/config.toml` pins the port, address, dark theme and
disables usage telemetry.

## Walkthrough

### Sidebar

The brand row shows the version reported by `/health`. A health badge is green
when the API reports `status=ok`, orange for a degraded status and red when the
API cannot be reached; the badge's `help=` tooltip contains the real reason
(version, index counts, embedder and available LLM providers, or the exact
connection failure). Below it are document and chunk counters, a quick list of
up to eight indexed documents with status dots, and the provider list: green =
available **and** healthy, amber = cooling down or unhealthy, grey = no key.
"Clear conversation" resets only the chat history; uploads, filters and cached
chunks stay intact.

If the API is down, the app renders one error card with the exact command
(`make dev`) in a code block. Every API call goes through `safe_call()`, which
catches `ApiError` (and any unexpected exception), shows at most one card per
rerun and returns `None`, so no stack trace leaks into the UI.

### Ask tab

The header holds a persisted `top_k` slider and a document multiselect filter
(mapped to the `doc_ids` request field). The chat uses `st.chat_message` and
`st.chat_input`, with history kept in `st.session_state["nx_messages"]`.

Each assistant answer shows:

1. The answer text with `[n]` markers converted to styled citation chips.
2. A confidence meter (`st.progress`) with the numeric score and a
   low/medium/high label.
3. An abstention warning when the system refused to guess, and a separate warning when the backend marks the answer `degraded` (all real LLM providers failed, so the answer is a deterministic fallback).
4. A "Sources (n)" expander with `filename · page · section` and the verbatim
   quote in a blockquote.
5. A "Trace" expander: clicking "Load trace" fetches
   `GET /api/v1/traces/{trace_id}` on demand, plots node durations as a
   horizontal pandas bar chart and lists the human-readable validation
   reasons from `summarise_validation()`.

With no indexed documents the Ask/Empty onboarding card tells the user to run
`make demo` (shown as a copyable code block) — the UI never executes it.

### Documents tab

The upload limits (extension allow-list and maximum size) are read from
`/api/v1/system/info` and passed to `st.file_uploader`. Each selected file gets
its own progress indicator; a success, dedupe or failure toast reports the
outcome. A dataframe lists filename, status, pages, chunks, size and creation
time. Below it, each document has a status badge, a confirmation checkbox that
gates the delete button, and a "View chunks" expander whose "Load chunks"
button lazily fetches and renders chunks with page/section/token badges.

### Evaluation tab

"Run evaluation" optionally limits the case count, starts a run and polls it
with `wait_for_eval()` (1 s interval, 120 s deadline). A history table lists
all runs. Selecting one shows metric cards (recall@k, MRR, nDCG@k,
faithfulness, citation precision/recall and abstention accuracy), a per-case
dataframe with green PASS / red FAIL styling, and a JSON download of the full
run payload. With no runs, the tab explains `make eval`. In-flight runs live
only in memory: a backend restart discards them (completed runs stay in
history), so re-POST a run after a restart rather than polling its old id.

## State model

All session keys are prefixed `nx_`:

| Key | Purpose |
| --- | --- |
| `nx_messages` | serialized chat turns (`role` + text or query result) |
| `nx_top_k`, `nx_doc_filter` | persisted query controls |
| `nx_documents` | last document list, shared by sidebar and tabs |
| `nx_uploaded_seen` | `filename:size` markers, so a rerun never re-uploads |
| `nx_chunks_{doc_id}` | lazily loaded chunk list per document |
| `nx_trace_{trace_id}` | lazily loaded trace detail |
| `nx_eval_*`, `nx_confirm_delete_*` | widget state for evaluation and deletion |
| `nx_api_error_shown` | one-error-card-per-rerun guard |

`get_client()` is the only cached resource; everything else is intentionally
re-fetched per rerun so the UI reflects backend changes. `safe_call()` keeps a
failed call from invalidating the rest of the page.

## Theming and upgrade risk

`frontend/.streamlit/config.toml` sets Streamlit's native dark theme, while
`app.py` injects one `<style>` block per script run (Streamlit reruns replace
the DOM, so a session-level "injected once" flag would lose the CSS). The CSS
defines an "ink" palette — `#0b0f14` background, `#111823` panels, `#1e2a3a`
borders, `#5eead4`/`#38bdf8` accents, `#fbbf24` warning, `#f87171` error and
`#94a3b8` muted text — plus an Inter/system font stack and 12px rounded cards.
It styles `.stApp`, `[data-testid="stSidebar"]`, `[data-testid="stMetricValue"]`,
`.stButton > button`, tabs, expanders, chat messages and dataframes. The
selectors are defensive: an upstream DOM change degrades to Streamlit's own
dark theme rather than breaking layout. Internal `data-testid` hooks are the
main upgrade risk; re-check them after a Streamlit major upgrade. The app uses
only current APIs (`width="stretch"`, `st.badge`, `st.rerun`) and no
`st.experimental_*` calls (the smoke test in `tests/test_ui_helpers.py` enforces
this via `ast.parse`).

## Design decisions

- **Citations are escaped chips.** Model output and document text are
  untrusted. `render_markers_to_html()` calls `html.escape()` on the whole
  answer *before* replacing `[n]` markers, escapes citation titles, and leaves
  unknown markers as literal text. It never passes raw model HTML to
  `unsafe_allow_html=True`; only the small generated chip markup is injected.
- **The client is Streamlit-free.** `api_client.py` imports neither Streamlit
  nor `nexora.models`, so it can be tested with `respx`, reused by scripts and
  cannot accidentally couple the UI to backend internals. Domain shapes are
  mirrored as tolerant dataclasses with `from_dict()`; missing fields get
  defaults and extra fields are ignored.
- **Transport policy.** One persistent `httpx.Client`; GETs get one retry after
  0.3 s (injectable sleeper) on connect failures, POST/DELETE are never
  replayed, and connection failures become `ApiError(0, "connection_error", …)`
  with an actionable "is uvicorn running?" hint. `wait_for_eval()` has both a
  real clock and a virtual deadline based on injected sleeps, so an instant
  test sleeper cannot loop forever.
