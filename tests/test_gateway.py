"""Async tests for routing, caching, SSE streaming, vLLM fallback, and Prometheus metrics."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest

from gateway.cache.embeddings import DeterministicHashEmbedder
from gateway.cache.semantic_cache import (
    ExactResponseCache,
    FAISSSemanticCache,
    MultiTierCache,
)
from gateway.config import Settings
from gateway.main import GatewayService, create_app
from gateway.providers.base import (
    LLMProvider,
    ProviderResult,
    ProviderUnavailableError,
    StreamDelta,
)
from gateway.schemas import ChatCompletionRequest, FunctionCallPayload, ToolCall


class StubProvider(LLMProvider):
    def __init__(self, name: str, fail_unavailable: bool = False) -> None:
        self.name = name
        self.fail_unavailable = fail_unavailable
        self.calls: list[str] = []

    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        self.calls.append(model)
        if self.fail_unavailable:
            raise ProviderUnavailableError(f"{self.name} offline")

        tool_calls = (
            [
                ToolCall(
                    function=FunctionCallPayload(
                        name=request.tools[0].function.name,
                        arguments=json.dumps({"city": "Bengaluru"}),
                    )
                )
            ]
            if request.tools
            else []
        )
        return ProviderResult(
            model=model,
            content=None if tool_calls else f"[{self.name}:{model}] ok",
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
            prompt_tokens=120,
            completion_tokens=40,
            ttft_ms=18.5,
            tpot_ms=1.2,
            total_latency_ms=42.0,
        )

    async def stream(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        self.calls.append(model)
        if self.fail_unavailable:
            raise ProviderUnavailableError(f"{self.name} stream offline")
        for token in ["Hello", " ", "world", "!"]:
            yield StreamDelta(content=token)
        yield StreamDelta(
            finish_reason="stop",
            prompt_tokens=80,
            completion_tokens=4,
            is_final=True,
        )


def _make_app(vllm_enabled: bool = False, vllm_offline: bool = False):
    settings = Settings(
        gemini_api_key="test-key",
        vllm_enabled=vllm_enabled,
        cache_enabled=True,
        redis_url="redis://127.0.0.1:6399/0",  # forces instant in-memory LRU fallback in tests
    )
    gemini_stub = StubProvider("gemini")
    vllm_stub = StubProvider("vllm", fail_unavailable=vllm_offline)
    exact = ExactResponseCache(redis_url=settings.redis_url, enabled=True)
    semantic = FAISSSemanticCache(
        embedder=DeterministicHashEmbedder(),
        similarity_threshold=0.75,
        enabled=True,
    )
    cache = MultiTierCache(exact_cache=exact, semantic_cache=semantic)
    service = GatewayService(
        settings=settings,
        gemini_provider=gemini_stub,
        vllm_provider=vllm_stub,
        cache=cache,
    )
    return create_app(service=service), gemini_stub, vllm_stub


@pytest.mark.asyncio
async def test_health_and_metrics_endpoints() -> None:
    app, _, _ = _make_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        metrics = await client.get("/metrics")
        assert metrics.status_code == 200
        assert "gateway_requests_total" in metrics.text


@pytest.mark.asyncio
async def test_specialist_route_and_exact_cache_hit() -> None:
    app, gemini_stub, _ = _make_app(vllm_enabled=False)
    transport = httpx.ASGITransport(app=app)
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": "Define KV cache in one sentence."}],
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post("/v1/chat/completions", json=payload)
        assert r1.status_code == 200
        body1 = r1.json()
        assert r1.headers["X-Gateway-Tier"] == "specialist"
        assert r1.headers["X-Gateway-Cache"] == "miss"
        assert body1["gateway_metadata"]["routed_model"] == "gemini-3.5-flash-lite"
        assert body1["gateway_metadata"]["cost_saved_usd"] > 0

        # Second identical request must hit exact cache with zero upstream calls
        r2 = await client.post("/v1/chat/completions", json=payload)
        assert r2.status_code == 200
        body2 = r2.json()
        assert r2.headers["X-Gateway-Cache"] == "exact_hit"
        assert body2["gateway_metadata"]["tier"] == "cache"
        assert body2["gateway_metadata"]["cache_tier"] == "exact"
        assert body2["gateway_metadata"]["cost_usd"] == 0.0
        assert len(gemini_stub.calls) == 1

        # Near-duplicate paraphrase hits semantic FAISS HNSW cache with zero upstream calls
        r3 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Define KV cache in one sentence please"}],
            },
        )
        assert r3.status_code == 200
        body3 = r3.json()
        assert r3.headers["X-Gateway-Cache"] == "semantic_hit"
        assert body3["gateway_metadata"]["cache_tier"] == "semantic"
        assert body3["gateway_metadata"]["cache_similarity"] >= 0.75
        assert len(gemini_stub.calls) == 1

        stats = (await client.get("/v1/stats")).json()
        assert stats["total_requests"] == 3
        assert stats["route_distribution"]["exact_cache_hits"] == 1
        assert stats["route_distribution"]["semantic_cache_hits"] == 1


@pytest.mark.asyncio
async def test_vllm_unavailable_falls_back_to_gemini_frontier() -> None:
    app, gemini_stub, vllm_stub = _make_app(vllm_enabled=True, vllm_offline=True)
    transport = httpx.ASGITransport(app=app)
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": "Hello!"}],
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200
        meta = resp.json()["gateway_metadata"]
        assert meta["fallback_triggered"] is True
        assert meta["tier"] == "frontier"
        assert meta["routed_model"] == "gemini-3.5-flash"
        assert len(vllm_stub.calls) == 1
        assert len(gemini_stub.calls) == 1


@pytest.mark.asyncio
async def test_tool_calling_passthrough() -> None:
    app, _, _ = _make_app(vllm_enabled=False)
    transport = httpx.ASGITransport(app=app)
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": "Get weather for Bengaluru"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Lookup city weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200
        choice = resp.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"


@pytest.mark.asyncio
async def test_sse_streaming_endpoint() -> None:
    app, _, _ = _make_app(vllm_enabled=False)
    transport = httpx.ASGITransport(app=app)
    payload = {
        "model": "auto",
        "stream": True,
        "messages": [{"role": "user", "content": "Say hello"}],
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        lines = [line for line in resp.text.splitlines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        tokens = []
        for line in lines[:-1]:
            chunk = json.loads(line[6:])
            content = chunk["choices"][0]["delta"].get("content")
            if content:
                tokens.append(content)
        assert "".join(tokens) == "Hello world!"
