"""Pluggable LLM provider layer with a common ChatProvider protocol and fallback registry.

Typical usage::

    from nexora.llm import LLMRouter, ProviderRegistry
    from nexora.llm.base import Message

    router = LLMRouter(ProviderRegistry())
    response = await router.complete([Message(role="user", content="Hello")])
"""

from __future__ import annotations

from nexora.llm.base import (
    ChatProvider,
    LLMResponse,
    Message,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderServerError,
    ProviderTimeoutError,
    Usage,
)
from nexora.llm.providers import (
    GeminiProvider,
    MockProvider,
    NvidiaProvider,
    OpenCodeProvider,
    OpenRouterProvider,
)
from nexora.llm.registry import LLMRouter, ProviderRegistry, ResponseCache, get_provider, register

__all__ = [
    "ChatProvider",
    "GeminiProvider",
    "LLMRouter",
    "LLMResponse",
    "Message",
    "MockProvider",
    "NvidiaProvider",
    "OpenCodeProvider",
    "OpenRouterProvider",
    "ProviderAuthError",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderRegistry",
    "ProviderResponseError",
    "ProviderServerError",
    "ProviderTimeoutError",
    "ResponseCache",
    "Usage",
    "get_provider",
    "register",
]
