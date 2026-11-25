# LLM providers (Stage 2B)

Nexora talks to every provider over plain HTTP with `httpx.AsyncClient` — no vendor
SDKs. Keys are read **only** from `Settings` (`NEXORA_*` environment variables or
`.env`) and are never logged. The deterministic `mock` provider needs no key and
makes the whole system runnable offline.

| Provider | Key env var / model env var | Free-tier notes | Free model IDs (defaults; verify before use) |
| --- | --- | --- | --- |
| Gemini | `NEXORA_GEMINI_API_KEY`, `NEXORA_GEMINI_MODEL` | Google AI Studio key; generous free tier with per-minute/per-day quotas. `429` responses carry a `retryDelay` which we honour as a cooldown. | `gemini-3.1-flash-lite` (default; verified on 2026-11-24 to complete a full 48-case run inside the free tier) |
| OpenRouter | `NEXORA_OPENROUTER_API_KEY`, `NEXORA_OPENROUTER_MODEL`, `NEXORA_OPENROUTER_BASE_URL` | Only `:free` models are used by default; free models can change or disappear without notice. Requests send `HTTP-Referer`/`X-Title` for free-tier attribution. | `meta-llama/llama-3.3-70b-instruct:free` (default) |
| OpenCode Zen | `NEXORA_OPENCODE_API_KEY`, `NEXORA_OPENCODE_MODEL`, `NEXORA_OPENCODE_BASE_URL` | Zen account/key required; free models rotate. | `grok-code` (default) |
| NVIDIA NIM | `NEXORA_NVIDIA_API_KEY`, `NEXORA_NVIDIA_MODEL`, `NEXORA_NVIDIA_BASE_URL` | NVIDIA developer key; many NIM endpoints offer a free credit allowance, not unlimited free use. | `meta/llama-3.1-70b-instruct` (default, **EOL since 2026-08-26**, returns HTTP 410 — no verified replacement, the user must override it) |

Model availability, free-tier quotas and pricing change frequently. Every model ID
above is **configurable** through its `NEXORA_*_MODEL` variable; check the provider's
current model catalogue and swap the ID if a model is retired or rate-limited.
`gemini-2.0-flash` returned 404 on 2026-11-24; `gemini-3.5-flash-lite` was faster
but hit HTTP 429 at case 21 of 48 under the free tier, so the default is the
slower but complete `gemini-3.1-flash-lite`. The NVIDIA default is EOL (410) and
**must** be changed by the user before that provider can be used — no working
replacement has been verified here. Run
`$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/dev_check.py`
to verify which providers/models currently work before a real-provider run.
No paid API is required: with no keys configured, the router automatically falls
back to `mock`.

## Fallback and degradation semantics (exact)

1. Call order is `[NEXORA_LLM_PRIMARY] + NEXORA_LLM_FALLBACK` (defaults:
   `gemini → openrouter → opencode → nvidia → mock`), with duplicates removed and
   `mock` forced last. Providers without a key are omitted. `prefer=` moves a
   provider (or list) to the front of a single call. A per-provider
   `asyncio.Semaphore(4)` limits concurrency; cached hits consume no capacity.
2. `ProviderServerError` (5xx/network) and `ProviderTimeoutError` are retried
   up to `NEXORA_LLM_MAX_RETRIES` times with capped exponential backoff + jitter.
3. `ProviderRateLimitError` (429, or an in-body `error.code == 429`) sets a
   cooldown for that provider — `Retry-After`/`retryDelay` when supplied, otherwise
   60 s — and the router moves to the next provider immediately.
4. `ProviderAuthError` (401/403, 402, invalid-key bodies) marks the provider
   unhealthy for the process and moves on. `ProviderResponseError` (malformed or
   blocked output) moves on. Neither is retried blindly.
5. The first success wins; `LLMResponse.provider`/`.model` identify the responder.
   Successful responses are cached in memory (LRU, 256 entries, TTL 15 min,
   SHA-256 key) when `NEXORA_LLM_CACHE_ENABLED=true`; hits have `cached=True`.
6. `NEXORA_LLM_TIMEOUT_S` bounds each HTTP call. `deadline_s=` bounds a whole
   `router.complete()` call. If every provider fails or is cooling down, the
   router returns the deterministic `MockProvider` answer with
   `raw["degraded"] = True`, logs a WARNING and records `last_error`. **The app
   never returns a 500 because of an LLM outage.** `router.health()` and
   `router.stats()` expose cooldowns, health and counters.

`degraded=True` means **a real provider was requested but `mock` produced the
result** — whether from an upstream outage, a cooldown, or the router's own
token-bucket throttle. A mock-only chain is never degraded. The machine-readable
cause is in `response.raw["reason"]`: `rate_limited_local` when the local
bucket skipped the real provider (no upstream error), and `all providers failed`
when a real provider failed or was skipped after an outage. The two are reported
separately so a quota/throughput decision is not confused with an outage. A
cached mock response served to a real-provider chain is also marked degraded.

`router.complete_json()` asks for `response_format="json"`, strips ```json fences,
parses the object, and makes exactly one repair attempt with the parse error
appended before raising `ProviderResponseError`.

## Adding a provider (~20 lines)

```python
# src/nexora/llm/providers.py
from nexora.llm.base import BaseHTTPProvider

class MyProvider(BaseHTTPProvider):
    name = "myprovider"
    supports_json = True

    def __init__(self, settings=None, *, client=None):
        super().__init__(settings, client=client)
        self.model = self.settings.myprovider_model

    @property
    def api_key(self):
        return self.settings.myprovider_api_key

    def _build_request(self, messages, *, temperature, max_tokens, response_format):
        body = {"model": self.model, "messages": [m.model_dump() for m in messages]}
        return f"{self.settings.myprovider_base_url}/chat/completions", body, {
            "Authorization": f"Bearer {self.api_key}"
        }

    def _parse_response(self, body):
        return body["choices"][0]["message"]["content"]
```
Then add the key/model/base fields to `Settings`, map `"myprovider"` in
`PROVIDER_CLASSES` (`llm/registry.py`), and list it in `NEXORA_LLM_FALLBACK`.
Override `_extract_usage()` / `_parse_response()` for non-OpenAI shapes.
