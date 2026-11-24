"""Concrete :class:`ChatProvider` adapters.

Four adapters speak plain HTTP (``httpx``) and one is fully deterministic and
offline.  The four real providers are configured exclusively from
:class:`~nexora.config.Settings`; no vendor SDK and no hard-coded secrets.

* ``gemini``     - Google Generative Language REST API (``v1beta``).
* ``openrouter`` - OpenAI-compatible chat completions with extra attribution headers.
* ``opencode``   - OpenCode Zen, OpenAI-compatible.
* ``nvidia``     - NVIDIA NIM, OpenAI-compatible.
* ``mock``       - deterministic extractive/JSON responses; never raises.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from nexora.config import Settings
from nexora.llm.base import (
    BaseHTTPProvider,
    LLMResponse,
    Message,
    ProviderRateLimitError,
    ProviderResponseError,
    Usage,
    _extract_openai_usage,
    _find_retry_delay,
)

# ---------------------------------------------------------------------------
# Shared OpenAI-compatible adapter
# ---------------------------------------------------------------------------


def _normalise_content(content: Any) -> str:
    """Flatten ``message.content`` which may be a string, list of parts or dict."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return _normalise_content(
            content.get("text", content.get("content", content.get("value", "")))
        )
    if isinstance(content, (list, tuple)):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict):
                text = part.get("text", part.get("content", part.get("value", "")))
                if text:
                    chunks.append(_normalise_content(text))
        return "".join(chunks)
    return ""


def _message_dicts(messages: list[Message]) -> list[dict[str, str]]:
    """Convert protocol messages to the OpenAI role/content wire shape."""
    return [{"role": m.role, "content": m.content} for m in messages]


class _OpenAICompatibleProvider(BaseHTTPProvider):
    """Common implementation for OpenRouter, OpenCode Zen and NVIDIA NIM."""

    api_key_field: str = ""
    model_field: str = ""
    base_url_field: str = ""

    def __init__(self, settings: Settings | None = None, *, client: Any = None) -> None:
        super().__init__(settings, client=client)
        self.base_url = str(getattr(self.settings, self.base_url_field, "")).rstrip("/")
        self.model = str(getattr(self.settings, self.model_field, self.name))

    @property
    def api_key(self) -> str | None:
        return getattr(self.settings, self.api_key_field, None)

    def _build_request(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        response_format: str | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _message_dicts(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format == "json" and self.supports_json:
            payload["response_format"] = {"type": "json_object"}
        return (
            f"{self.base_url}/chat/completions",
            payload,
            {"Authorization": f"Bearer {self.api_key or ''}"},
        )

    def _parse_response(self, body: dict[str, Any]) -> str:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError(
                f"{self.name} returned no choices", provider=self.name, status_code=200
            )
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise ProviderResponseError(
                f"{self.name} choice has no message", provider=self.name, status_code=200
            )
        text = _normalise_content(message.get("content"))
        if not text and isinstance(message.get("reasoning_content"), str):
            text = message["reasoning_content"]
        if not text and first.get("finish_reason") == "length":
            # A truncated response can still be useful; return what we have.
            text = ""
        if not text:
            raise ProviderResponseError(
                f"{self.name} message content was empty",
                provider=self.name,
                status_code=200,
                partial_text="",
            )
        return text


class OpenRouterProvider(_OpenAICompatibleProvider):
    """OpenRouter's OpenAI-compatible chat completions API."""

    name = "openrouter"
    supports_json = True
    api_key_field = "openrouter_api_key"
    model_field = "openrouter_model"
    base_url_field = "openrouter_base_url"

    def _build_request(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        response_format: str | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        url, payload, headers = super()._build_request(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        # OpenRouter uses these for per-app rankings and free-tier attribution.
        headers["HTTP-Referer"] = "https://github.com/nexora"
        headers["X-Title"] = "Nexora"
        return url, payload, headers

    def _check_body_error(self, body: Any, status_code: int) -> None:
        """OpenRouter also signals rate limits with ``error.code == 429`` in a 200 body."""
        if not isinstance(body, dict):
            return
        error = body.get("error")
        if not isinstance(error, dict):
            return
        code = error.get("code", error.get("status"))
        if str(code) == "429":
            raise ProviderRateLimitError(
                "OpenRouter rate limit signalled in response body",
                provider=self.name,
                status_code=429,
                retry_after_s=_find_retry_delay(body),
                details={"body": body},
            )


class OpenCodeProvider(_OpenAICompatibleProvider):
    """OpenCode Zen (OpenAI-compatible) adapter."""

    name = "opencode"
    supports_json = True
    api_key_field = "opencode_api_key"
    model_field = "opencode_model"
    base_url_field = "opencode_base_url"


class NvidiaProvider(_OpenAICompatibleProvider):
    """NVIDIA NIM / integrate.api.nvidia.com adapter."""

    name = "nvidia"
    supports_json = True
    api_key_field = "nvidia_api_key"
    model_field = "nvidia_model"
    base_url_field = "nvidia_base_url"


# ---------------------------------------------------------------------------
# Gemini (native REST shape)
# ---------------------------------------------------------------------------


class GeminiProvider(BaseHTTPProvider):
    """Google Generative Language REST API (``generateContent``)."""

    name = "gemini"
    supports_json = True

    def __init__(self, settings: Settings | None = None, *, client: Any = None) -> None:
        super().__init__(settings, client=client)
        self.model = str(self.settings.gemini_model or "gemini-2.0-flash")
        # Config has no Gemini base override; ``getattr`` keeps tests flexible.
        self.base_url = str(
            getattr(self.settings, "gemini_base_url", "https://generativelanguage.googleapis.com")
        ).rstrip("/")

    @property
    def api_key(self) -> str | None:
        return self.settings.gemini_api_key

    def _build_request(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        response_format: str | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        system_parts = [m.content for m in messages if m.role == "system" and m.content]
        contents: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "system":
                continue
            role = "model" if message.role == "assistant" else "user"
            # The REST API prefers alternating roles; merge adjacent duplicates.
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"][0]["text"] += "\n" + message.content
            else:
                contents.append({"role": role, "parts": [{"text": message.content}]})
        if not contents:
            contents = [{"role": "user", "parts": [{"text": ""}]}]

        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if response_format == "json" and self.supports_json:
            generation_config["responseMimeType"] = "application/json"

        body: dict[str, Any] = {"contents": contents, "generationConfig": generation_config}
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        return url, body, {}

    async def _post_json(  # type: ignore[override]
        self,
        url: str,
        *,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float]:
        # Gemini authenticates with a query parameter (never a header/body field).
        merged = dict(params or {})
        merged["key"] = self.api_key or ""
        return await super()._post_json(url, payload=payload, headers=headers, params=merged)

    def _parse_response(self, body: dict[str, Any]) -> str:
        feedback = body.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise ProviderResponseError(
                f"Gemini blocked the prompt: {feedback['blockReason']}",
                provider=self.name,
                status_code=200,
                details={"promptFeedback": feedback},
            )
        candidates = body.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderResponseError(
                "Gemini returned no candidates", provider=self.name, status_code=200
            )
        candidate = candidates[0]
        if not isinstance(candidate, dict):
            raise ProviderResponseError(
                "Gemini candidate was malformed", provider=self.name, status_code=200
            )
        finish_reason = candidate.get("finishReason")
        content = candidate.get("content") or {}
        parts = content.get("parts") if isinstance(content, dict) else None
        text = ""
        if isinstance(parts, list):
            text = "".join(
                str(part.get("text", ""))
                for part in parts
                if isinstance(part, dict) and part.get("text")
            )
        if finish_reason in ("SAFETY", "RECITATION"):
            raise ProviderResponseError(
                f"Gemini finished with {finish_reason}",
                provider=self.name,
                status_code=200,
                partial_text=text or None,
                details={"finish_reason": finish_reason},
            )
        if finish_reason == "MAX_TOKENS":
            raise ProviderResponseError(
                "Gemini output was truncated (MAX_TOKENS)",
                provider=self.name,
                status_code=200,
                partial_text=text or None,
                details={"finish_reason": finish_reason, "partial_text": text},
            )
        if not text:
            raise ProviderResponseError(
                "Gemini response contained no text parts",
                provider=self.name,
                status_code=200,
                details={"finish_reason": finish_reason},
            )
        return text

    def _extract_usage(self, body: dict[str, Any]) -> Usage:
        metadata = body.get("usageMetadata")
        if not isinstance(metadata, dict):
            return Usage()
        return Usage(
            prompt_tokens=int(metadata.get("promptTokenCount", 0) or 0),
            completion_tokens=int(metadata.get("candidatesTokenCount", 0) or 0),
        )


# ---------------------------------------------------------------------------
# Deterministic offline provider
# ---------------------------------------------------------------------------

_CONTEXT_RE = re.compile(r"<<CONTEXT>>(.*?)<</CONTEXT>>", re.I | re.S)
_MARKER_RE = re.compile(r"^\s*\[\s*([^\]\s]+)\s*\]\s*([0-9]*\.?[0-9]+)?\s*(.*)$")
_KEYS_RE = re.compile(r"\b(?:keys|fields)\s*[:\-=]\s*([^\n]{1,240})", re.I)
_QUOTED_KEY_RE = re.compile(r'["\']([A-Za-z_][A-Za-z0-9_]*)["\']\s*:')
_JSON_WORD_RE = re.compile(r"\bjson\b", re.I)
_SUMMARY_RE = re.compile(r"\bsummar(y|ise|ize|ising|izing)\b", re.I)
_ABSTAIN_SENTINELS = (
    "abstain",
    "insufficient_evidence",
    "insufficient evidence",
    "no relevant evidence",
)
_STOPWORDS = {
    "and",
    "with",
    "only",
    "the",
    "json",
    "object",
    "following",
    "keys",
    "key",
    "values",
    "must",
    "include",
    "return",
    "provide",
    "these",
    "a",
    "an",
    "of",
}


def _content(message: Message | dict[str, Any]) -> str:
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(getattr(message, "content", ""))


def _prompt_text(messages: Sequence[Message | dict[str, Any]]) -> str:
    return "\n".join(_content(m) for m in messages)


def _last_user_text(messages: Sequence[Message | dict[str, Any]]) -> str:
    for message in reversed(list(messages)):
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", "")
        if role != "assistant":
            return _content(message)
    return ""


def _first_sentence(text: str) -> str:
    flat = " ".join(text.split())
    matches = re.findall(r"[^.!?]+[.!?]?", flat)
    for candidate in matches:
        if len(candidate.split()) >= 4:
            return candidate.strip()
    return (matches[0] if matches else flat).strip()


def _parse_context(prompt: str) -> list[dict[str, Any]]:
    """Return passages with ``number``, ``chunk_id``, ``score`` and ``text``."""
    blocks = _CONTEXT_RE.findall(prompt)
    raw = "\n".join(blocks)
    if not raw.strip():
        return []

    passages: list[dict[str, Any]] = []
    for line in raw.splitlines():
        match = _MARKER_RE.match(line)
        if match:
            score = float(match.group(2)) if match.group(2) else 1.0
            passages.append(
                {
                    "chunk_id": match.group(1),
                    "score": score,
                    "text": match.group(3).strip(),
                }
            )
        elif passages:
            passages[-1]["text"] += (" " if passages[-1]["text"] else "") + line.strip()
        elif line.strip():
            # An unmarked passage (e.g. "1. text"), treated as context too.
            passages.append(
                {
                    "chunk_id": "",
                    "score": 1.0,
                    "text": re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", line.strip()),
                }
            )

    if not passages:
        for part in re.split(r"\n\s*\n", raw):
            if part.strip():
                passages.append({"chunk_id": "", "score": 1.0, "text": part.strip()})

    # Positions reflect the numbering in the rendered (untrusted) context block.
    for index, passage in enumerate(passages):
        passage["number"] = index + 1
        if not passage["text"]:
            passage["text"] = "No text provided."
    return passages


def _best_passages(passages: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    # Stable sort keeps original order for equal scores -> fully deterministic.
    return sorted(passages, key=lambda p: -float(p["score"]))[:limit]


def _uses_chunk_id_citations(prompt: str) -> bool:
    lowered = prompt.lower()
    return bool(
        re.search(r"\[\s*(?:chunk_id|chunk id|source_id|document id)\s*\]", lowered)
        or "cite using the chunk id" in lowered
        or "cite with chunk ids" in lowered
    )


def _grounded_answer(query: str, passages: list[dict[str, Any]], prompt: str) -> str:
    selected = _best_passages(passages)
    if not selected:
        return f'The context provided no passages relevant to "{query}".'
    use_ids = _uses_chunk_id_citations(prompt)
    pieces: list[str] = []
    for passage in selected:
        marker = (
            f"[{passage['chunk_id']}]"
            if use_ids and passage["chunk_id"]
            else f"[{passage['number']}]"
        )
        pieces.append(f'{marker} "{_first_sentence(passage["text"])}"')
    return "Based on the retrieved evidence: " + " ".join(pieces)


def _extract_json_keys(prompt: str) -> list[str]:
    """Read ``keys: a, b, c`` markers (or JSON examples) from the prompt."""
    match = _KEYS_RE.search(prompt)
    if match:
        tail = match.group(1)
        quoted = [k for k in _QUOTED_KEY_RE.findall(tail)]
        if quoted:
            return quoted[:8]
        tokens: list[str] = []
        for raw in re.split(r"[,\n]|(?:\s+and\s+)|\s+;\s+", tail):
            token = raw.strip().strip("`\"'[]{}():. ")
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", token) and token.lower() not in _STOPWORDS:
                tokens.append(token)
        if tokens:
            return tokens[:8]
    quoted = [k for k in _QUOTED_KEY_RE.findall(prompt)]
    if quoted:
        return quoted[:8]
    return []


def _json_value(key: str, query: str, passages: list[dict[str, Any]]) -> Any:
    lowered = key.lower()
    if lowered in ("rewritten_queries", "queries", "search_queries"):
        return [query] if query else []
    if lowered in ("sufficient", "is_sufficient", "has_evidence", "enough_context"):
        # The documented deterministic default is ``sufficient: true`` even when
        # no passages were supplied (e.g. a query-rewrite call).
        return True
    if lowered == "intent":
        return "question"
    if lowered in ("answer", "draft_answer", "response"):
        return _grounded_answer(query, passages, "")
    if lowered in ("citations", "sources", "chunk_ids"):
        return [p["chunk_id"] for p in _best_passages(passages) if p["chunk_id"]]
    if lowered in ("score", "relevance", "confidence", "grade"):
        return 0.8 if passages else 0.0
    if lowered in ("abstain", "should_abstain"):
        return False
    if lowered in ("needs_repair", "should_repair", "rewrite"):
        return False
    return f"mock_{key}"


class MockProvider:
    """A deterministic, offline ChatProvider that is always available.

    It is deliberately good enough to drive the whole agentic pipeline in CI:
    grounded extractive answers with citations, JSON for structured calls,
    templated summaries and a stable echo for everything else.  It never
    raises, so the router always has a last-resort responder.
    """

    name = "mock"
    supports_json = True
    model = "mock-1"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings

    def is_available(self) -> bool:
        return True

    def _generate(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        response_format: str | None,
    ) -> str:
        prompt = _prompt_text(messages)
        query = _last_user_text(messages)
        passages = _parse_context(prompt)
        wants_json = response_format == "json" or bool(_JSON_WORD_RE.search(prompt))

        if wants_json:
            keys = _extract_json_keys(prompt) or ["rewritten_queries", "sufficient", "intent"]
            result = {key: _json_value(key, query, passages) for key in keys}
            return json.dumps(result, ensure_ascii=False, sort_keys=True)

        if any(sentinel in prompt.lower() for sentinel in _ABSTAIN_SENTINELS):
            return "I don't have enough reliable evidence to answer that."

        if _SUMMARY_RE.search(query):
            firsts = [_first_sentence(p["text"]) for p in passages[:3]]
            if firsts:
                return "Summary: " + " ".join(f'"{sentence}"' for sentence in firsts)
            return "Summary: No context was provided to summarise."

        if passages:
            return _grounded_answer(query, passages, prompt)

        clean = " ".join(query.split()) or "an empty message"
        return f'I received the question "{clean}" and this is a deterministic mock answer.'

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: str | None = None,
    ) -> LLMResponse:
        """Return a deterministic response without any network access.

        ``temperature`` and ``max_tokens`` are accepted for protocol parity and
        deliberately ignored; determinism is a feature of the mock.
        """
        try:
            text = self._generate(messages, response_format=response_format)
        except Exception as exc:  # pragma: no cover - defensive: mock must never raise
            text = f"Deterministic mock fallback after internal error: {type(exc).__name__}."
        prompt_chars = len(_prompt_text(messages))
        # Deterministic "latency": derived from the payload, no sleeping.
        latency_ms = float(2 + (len(text) + prompt_chars) % 23)
        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.name,
            usage=Usage(
                prompt_tokens=prompt_chars // 4,
                completion_tokens=len(text) // 4,
            ),
            latency_ms=latency_ms,
            raw={"mock": True},
        )


__all__ = [
    "GeminiProvider",
    "MockProvider",
    "NvidiaProvider",
    "OpenCodeProvider",
    "OpenRouterProvider",
    "_extract_openai_usage",  # re-exported for backwards-compatible imports
]
