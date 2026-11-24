"""Concrete ChatProvider implementations.

One class per provider: Gemini, OpenRouter, OpenCode Zen, NVIDIA, plus a
deterministic MockProvider that returns canned responses keyed off the prompt.
All use httpx.AsyncClient with tenacity retries and timeout from Settings.
"""
# TODO(stage-5): implement provider adapters and the deterministic mock provider.
