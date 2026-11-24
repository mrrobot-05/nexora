"""LLM registry, fallback chain, rate limiting and caching.

Contract:
    * register(name, provider_factory) and get_provider(name).
    * Fallback order: settings.llm_primary -> settings.llm_fallback.
    * Skip providers with no key (provider_availability); mock is always available.
    * Per-provider token-bucket rate limit (rate_limit_per_minute/burst).
    * Optional in-memory response cache keyed by (provider, model, messages, params).
"""
# TODO(stage-5): implement registry, fallback chain, rate limiting and response cache.
