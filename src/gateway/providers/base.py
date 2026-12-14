"""Abstract base interface for async LLM serving backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from gateway.schemas import ChatCompletionRequest, ToolCall


class ProviderError(RuntimeError):
    """Base error raised by upstream LLM providers."""


class ProviderUnavailableError(ProviderError):
    """Raised when an upstream backend (e.g., vLLM) is unreachable or times out."""


@dataclass
class ProviderResult:
    model: str
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    total_latency_ms: float = 0.0


@dataclass
class StreamDelta:
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    is_final: bool = False


class LLMProvider(ABC):
    name: str

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        """Run a non-streaming chat completion and return output + timing/usage metrics."""

    @abstractmethod
    async def stream(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        """Stream incremental token deltas and finish with final usage metadata."""
        yield StreamDelta(is_final=True)
