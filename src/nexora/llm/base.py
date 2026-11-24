"""Provider-agnostic LLM protocol.

Contract (see docs/ARCHITECTURE.md "LLM provider contract"):
    class LLMResponse(BaseModel):
        text: str; model: str; provider: str
        usage: Usage; latency_ms: float
    class Usage(BaseModel): prompt_tokens: int; completion_tokens: int
    @runtime_checkable
    class ChatProvider(Protocol):
        name: str
        supports_json: bool
        async def complete(self, messages: list[Message], *, temperature: float,
                           max_tokens: int, response_format: str | None) -> LLMResponse: ...

The deterministic ``MockProvider`` used in tests lives here or in providers.py.
"""
# TODO(stage-5): define LLMResponse/Usage and the ChatProvider Protocol.
