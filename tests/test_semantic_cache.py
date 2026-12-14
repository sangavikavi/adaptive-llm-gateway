"""Unit tests for namespace-partitioned FAISS HNSW semantic cache and safety guards."""

from __future__ import annotations

import asyncio

import pytest

from gateway.cache.embeddings import DeterministicHashEmbedder
from gateway.cache.semantic_cache import FAISSSemanticCache
from gateway.schemas import ChatCompletionRequest, ChatMessage, FunctionDefinition, ToolDefinition

SAMPLE_PAYLOAD = {
    "model": "gemini-3.5-flash-lite",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "cached"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


@pytest.mark.asyncio
async def test_semantic_cache_hits_paraphrase() -> None:
    cache = FAISSSemanticCache(
        embedder=DeterministicHashEmbedder(),
        similarity_threshold=0.70,
    )
    req1 = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Explain PagedAttention in vLLM serving")]
    )
    await cache.set(req1, SAMPLE_PAYLOAD)

    req2 = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Explain PagedAttention in vLLM serving please")]
    )
    res = await cache.get(req2)
    assert res.hit is True
    assert res.tier == "semantic"
    assert res.similarity >= 0.70


@pytest.mark.asyncio
async def test_namespace_isolation_prevents_system_prompt_and_tool_collisions() -> None:
    cache = FAISSSemanticCache(
        embedder=DeterministicHashEmbedder(),
        similarity_threshold=0.50,
    )
    req_sys_a = ChatCompletionRequest(
        messages=[
            ChatMessage(role="system", content="Respond strictly in JSON."),
            ChatMessage(role="user", content="Summarize Kubernetes pods"),
        ]
    )
    req_sys_b = ChatCompletionRequest(
        messages=[
            ChatMessage(role="system", content="Respond as a haiku poem."),
            ChatMessage(role="user", content="Summarize Kubernetes pods"),
        ]
    )
    await cache.set(req_sys_a, SAMPLE_PAYLOAD)
    assert (await cache.get(req_sys_b)).hit is False

    req_with_tool = ChatCompletionRequest(
        messages=[
            ChatMessage(role="system", content="Respond strictly in JSON."),
            ChatMessage(role="user", content="Summarize Kubernetes pods"),
        ],
        tools=[ToolDefinition(function=FunctionDefinition(name="search_k8s"))],
    )
    assert (await cache.get(req_with_tool)).hit is False


@pytest.mark.asyncio
async def test_numeric_guard_blocks_false_hits_on_different_ids() -> None:
    cache = FAISSSemanticCache(
        embedder=DeterministicHashEmbedder(),
        similarity_threshold=0.50,
        numeric_guard=True,
    )
    req_1042 = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Check shipping status for order 1042")]
    )
    req_1099 = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Check shipping status for order 1099")]
    )
    await cache.set(req_1042, SAMPLE_PAYLOAD)
    res = await cache.get(req_1099)
    assert res.hit is False


@pytest.mark.asyncio
async def test_multi_turn_conversations_bypass_semantic_cache() -> None:
    cache = FAISSSemanticCache(
        embedder=DeterministicHashEmbedder(),
        similarity_threshold=0.50,
    )
    multi_turn = ChatCompletionRequest(
        messages=[
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello!"),
            ChatMessage(role="user", content="Explain KV cache"),
        ]
    )
    await cache.set(multi_turn, SAMPLE_PAYLOAD)
    assert (await cache.get(multi_turn)).hit is False


@pytest.mark.asyncio
async def test_ttl_expiration() -> None:
    cache = FAISSSemanticCache(
        embedder=DeterministicHashEmbedder(),
        similarity_threshold=0.50,
        ttl_seconds=0,
    )
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="What is continuous batching?")]
    )
    await cache.set(req, SAMPLE_PAYLOAD)
    await asyncio.sleep(0.02)
    assert (await cache.get(req)).hit is False
