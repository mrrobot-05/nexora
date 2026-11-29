# Browser E2E validation (not an MCP test suite)

This file records the real end-to-end validation of Nexora's UI with a locally installed browser; no MCP server was configured or used, so **this is not an MCP test suite** — the name only makes that distinction explicit and auditable.

## Tool evaluation

The first choice was an MCP browser/UI server that could be installed and relied on for driving the app and capturing frames. None was available:

- `~/.config/opencode/opencode.jsonc` exists but contains no `mcp` key, so no MCP server was configured there.
- `E:\Projects\Nexora\.opencode` does not exist.

With no MCP server to install-and-rely-on, OpenChamber's built-in browser panel was tried as the next option. It could not drive the app: it reported

> Blocked script execution … because the document's frame is sandboxed and the 'allow-scripts' permission is not set

The panel's sandboxed frame could not run the application's scripts, so it could neither drive the UI nor capture trustworthy frames. (This is the same class of failure as the CSP bug found during the E2E run, seen from the tool side.)

## Substitute chosen

Playwright (Node 24) driving the **locally installed Chrome** via `chromium.launch({ channel: 'chrome' })`, with `PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1`. No browser was downloaded and no paid service was used. The app under test is local throughout: FastAPI on `http://127.0.0.1:8000/` (serving the built SPA from `web/dist`) and, for the legacy client, Streamlit on `http://127.0.0.1:8501/`.

## Scripts

| Script | Target | Commands |
| --- | --- | --- |
| `tools/e2e/capture.mjs` | Legacy Streamlit client at `http://127.0.0.1:8501/` | `cd tools/e2e && npm install`, then `npm run capture` |
| `tools/e2e/capture-spa.mjs` | React SPA served by FastAPI at `http://127.0.0.1:8000/` | `cd tools/e2e && node capture-spa.mjs` |
| `tools/e2e/capture-gif.mjs` + `tools/e2e/gif.py` | React SPA served by FastAPI at `http://127.0.0.1:8000/` | `cd tools/e2e`, then `node capture-gif.mjs` then `..\..\.venv\Scripts\python.exe gif.py` |

All scripts need the API running on `:8000` (the legacy one also needs `:8501`), a local Chrome install and `PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1`. The legacy run writes `docs/assets/demo/01-landing.png` … `06-trace.png` and `demo.webm`; the SPA run writes `docs/assets/demo/spa/{ask-empty,ask-answer,ask-sources,documents,evaluation,traces}.png` and `spa-demo.webm`; the GIF run turns the SPA frames into `docs/assets/demo/spa/demo.gif` (65 frames, 1100×688, 180 ms/frame, 0.8 MB), plus the observed values in [CAPTIONS.md](assets/demo/CAPTIONS.md).

## Executed flow

Steps below are the ones actually exercised. "Legacy" means the Streamlit capture; "SPA" means the React capture. Values and selectors come from the scripts and the generated captions, not from a designed mockup.

| Step | Selector strategy | Observed result | Evidence |
| --- | --- | --- | --- |
| Landing | SPA: `role=heading` "Ask a question about your documents", text "Operational", `role=button` "All documents". Legacy: `role=tab` "Ask". | Empty conversation and example prompts; health Connected / Operational, 5 documents / 30 chunks, BGE embedder, providers gemini (primary) and mock, v0.1.0. No spinner or error banner. | [ask-empty.png](assets/demo/spa/ask-empty.png), [01-landing.png](assets/demo/01-landing.png) |
| Documents page | SPA: nav `role=button` "Documents", rows of `section[aria-labelledby="documents-heading"] table tbody tr`. Legacy: `role=tab` "Documents" and the sidebar's `span[title="ready"]` (the table itself is canvas-drawn). | "5 documents in the corpus"; all five ready, 30 chunks total; `pricing-faq.txt` present with 1 chunk. | [documents.png](assets/demo/spa/documents.png), [02-documents.png](assets/demo/02-documents.png) |
| Upload `data/samples/pricing-faq.txt` | Legacy: hidden file input reached with `setInputFiles`, toast polled in the DOM (`Uploaded\|Already indexed`); re-tried once after a Streamlit remount. | SHA-256 dedupe fired: notice "Already indexed: pricing-faq.txt". The corpus stayed at 5 documents / 30 chunks rather than gaining a duplicate. | [02-documents.png](assets/demo/02-documents.png) |
| Ask "What is the refund window?" | SPA: `role=textbox` named "Question", typed with `pressSequentially`, Enter; waited for `.answer-markdown` and the captured `POST /api/v1/query` response. Legacy: `stChatInputTextArea`, Enter. | Answer rendered without abstention or degradation; one verified citation; `degraded = false`, `abstained = false`, `validation.passed = true`. | [ask-answer.png](assets/demo/spa/ask-answer.png), [03-answer.png](assets/demo/03-answer.png) |
| Grounded answer | Assertions on the response payload plus rendered DOM: `/30 (calendar )?days/`, citations length > 0, `[role="meter"]` for confidence. | "Refunds are available within 30 calendar days of purchase [1] …"; **1 citation** from `pricing-faq.txt` with quote "within 30 calendar days of purchase"; confidence **≈66%** (Medium); provider **gemini**; 126.4 ms. | [ask-answer.png](assets/demo/spa/ask-answer.png), [CAPTIONS.md](assets/demo/CAPTIONS.md) |
| Sources drawer | SPA: `role=button` name `/^Sources \(\d+\)$/` → `role=dialog` name "Sources", articles `article[data-index]`. Legacy: native `<summary>`/`Sources (\d+)` filtered by text. | Drawer opened with "1 passage cited in this answer"; citation 1 = `pricing-faq.txt` and the verbatim quote. Closed with Escape. | [ask-sources.png](assets/demo/spa/ask-sources.png), [04-citations.png](assets/demo/04-citations.png) |
| Ask "What is the capital of Mongolia?" | Legacy: same chat input; waited for a fourth chat message and the fixed abstention text. SPA: same out-of-scope question, captured in the GIF (no PNG frame). | The out-of-scope question produced the app's fixed abstention message with no citations — a genuine evidence-based abstention, not a degraded/fallback answer. The SPA run also abstained: "No grounded answer — Nexora could not find enough evidence and chose not to guess." with "I don't have enough reliable evidence in the provided documents to answer that." | [05-abstention.png](assets/demo/05-abstention.png), [demo.gif](assets/demo/spa/demo.gif) |
| Traces page | SPA: nav button "Traces", `role=heading` "Query traces", rows of `section[aria-labelledby="traces-heading"] table tbody tr`. Legacy: `<summary>` "Trace" + "Load trace" button, re-expanded after rerun. | Newest row is the refund question: trace `tr_061fcb2c62e34a25b56303cf380fb4aa`, outcome answered, provider gemini, confidence 0.6568, latency 92.9 ms, created Nov 30, 2026, 01:30 AM; validation detail and node durations reachable. | [traces.png](assets/demo/spa/traces.png), [06-trace.png](assets/demo/06-trace.png) |

The SPA walkthrough video is [spa-demo.webm](assets/demo/spa/spa-demo.webm); the legacy one is [demo.webm](assets/demo/demo.webm).

## Bugs the E2E run exposed

Both were found by the E2E run, not by the unit or API test suites:

1. **SPA blank page from a sandbox CSP.** `SecurityHeadersMiddleware` sent the strict API policy (`default-src 'none'; … sandbox`) on the SPA document too, so the browser blocked the app's own module script and stylesheet and the page rendered blank. **Fix status: fixed.** `src/nexora/api/middleware.py` now emits a separate document policy (`_CSP_DOCUMENT`) for HTML documents — same-origin scripts, styles, images, fonts and `connect-src`, no `sandbox` — while JSON API responses keep the strict sandboxed policy. The capture script drives the SPA under the API's real headers; the verified run recorded **0 `securitypolicyviolation` events**, `#root` populated, and only a `favicon.ico` 404 (since fixed by `web/public/favicon.svg`).
2. **Retired Gemini model pinned in local `.env`.** `.env` set `NEXORA_GEMINI_MODEL=gemini-2.0-flash`, an id that returns HTTP 404. Every answer then fell through the real providers and was degraded to the deterministic mock fallback — the UI shows such answers as untrustworthy. **Fix status: configure a current model id.** The demo run used a runtime override (`NEXORA_GEMINI_MODEL=gemini-3.1-flash-lite`, also the code default and the `.env.example` value), which is why the captured answer reports provider gemini and `degraded = false`. The local `.env` is git-ignored and still carries the retired id; set a current one before relying on real inference.

## Not covered

- Cross-browser testing: Chrome only (`channel: 'chrome'`); no Firefox, WebKit or Edge run.
- Mobile viewports and responsive layout: the SPA capture used a single 1440×900 desktop viewport (legacy: 1280×800).
- Authenticated deployments: v1 has no authentication, authorization or multi-tenancy, so no auth path was exercised.
- Delete and re-ingest assertions in the SPA run: upload dedupe was observed in the legacy run, but SPA delete/re-ingest was not asserted.
- Load or concurrency testing: one browser, one user, sequential requests.
- Automated accessibility audit: no axe/Lighthouse-style audit was run; only accessible names used by the selectors were checked.
- No MCP server was used at any point, so this is not an MCP test suite and must not be reported as one.
