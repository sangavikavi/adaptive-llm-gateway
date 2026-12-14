"""OpenAI-compatible request/response schemas with gateway telemetry metadata."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


class FunctionCallPayload(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    type: Literal["function"] = "function"
    function: FunctionCallPayload


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None


class FunctionDefinition(BaseModel):
    name: str
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDefinition


class ChatCompletionRequest(BaseModel):
    model: str = Field(
        default="auto",
        description=(
            "Use 'auto' for adaptive routing, 'frontier', 'specialist', or an explicit model ID."
        ),
    )
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=1024, ge=1, le=16384)
    stream: bool = Field(default=False)
    tools: list[ToolDefinition] | None = None
    bypass_cache: bool = Field(default=False)


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class CompletionChoice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: str | None = "stop"


class GatewayMetadata(BaseModel):
    tier: Literal["specialist", "frontier", "cache"]
    provider: str
    routed_model: str
    complexity_score: float
    cache_hit: bool = False
    cache_tier: Literal["exact", "semantic", "miss"] = "miss"
    cache_similarity: float = 0.0
    circuit_breaker_state: Literal["closed", "half_open", "open"] = "closed"
    fallback_triggered: bool = False
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    cost_usd: float
    frontier_equivalent_cost_usd: float
    cost_saved_usd: float


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:16]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionChoice]
    usage: UsageInfo
    gateway_metadata: GatewayMetadata
