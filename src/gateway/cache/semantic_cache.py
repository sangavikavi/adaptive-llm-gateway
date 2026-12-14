"""Multi-tier cache: Tier 1 Exact (Redis/LRU) + Tier 2 Semantic (Namespace-partitioned FAISS HNSW).

Design highlights for production reliability:
- Namespace partitioning by (system prompt, tool schema, model directive) prevents
  cross-task or cross-schema cache collisions.
- FAISS IndexHNSWFlat over L2-normalized vectors provides sub-millisecond ANN cosine search.
- Optional numeric-token guard prevents false hits on queries differing only by numbers
  (e.g., "order #1042" vs "order #1099", "5 units" vs "50 units").
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal

import faiss
import numpy as np
import redis.asyncio as aioredis
import structlog

from gateway.cache.embeddings import EmbeddingProvider, FastEmbedProvider
from gateway.schemas import ChatCompletionRequest

logger = structlog.get_logger(__name__)

_NUMERIC_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_WORD_NUM_RE = re.compile(
    r"\b(" + "|".join(_NUMBER_WORDS.keys()) + r")\b", re.IGNORECASE
)


@dataclass(frozen=True)
class CacheLookupResult:
    hit: bool
    tier: Literal["exact", "semantic", "miss"]
    payload: dict[str, Any] | None = None
    similarity: float = 0.0
    lookup_ms: float = 0.0


class ExactResponseCache:
    """Tier 1: Async exact-match cache backed by Redis with graceful local LRU fallback."""

    def __init__(
        self,
        redis_url: str,
        ttl_seconds: int = 3600,
        max_memory_items: int = 1024,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.ttl_seconds = ttl_seconds
        self._max_memory_items = max_memory_items
        self._redis_url = redis_url
        self._redis: aioredis.Redis | None = None
        self._redis_available = False
        self._memory: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    async def connect(self) -> None:
        if not self.enabled:
            return
        try:
            client = aioredis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
            await client.ping()
            self._redis = client
            self._redis_available = True
            logger.info("cache.redis_connected", redis_url=self._redis_url)
        except Exception as exc:  # noqa: BLE001
            self._redis = None
            self._redis_available = False
            logger.info(
                "cache.fallback_to_memory",
                reason=str(exc),
                max_items=self._max_memory_items,
            )

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
            self._redis_available = False

    @property
    def backend_name(self) -> str:
        if not self.enabled:
            return "disabled"
        return "redis" if self._redis_available else "memory_lru"

    @staticmethod
    def build_key(request: ChatCompletionRequest) -> str:
        canonical = {
            "model": request.model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "tools": [t.model_dump(exclude_none=True) for t in request.tools]
            if request.tools
            else None,
        }
        digest = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return f"gw:exact:{digest}"

    async def get(self, request: ChatCompletionRequest) -> dict[str, Any] | None:
        if not self.enabled or request.bypass_cache:
            return None

        key = self.build_key(request)
        if self._redis_available and self._redis is not None:
            try:
                raw = await self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:  # noqa: BLE001
                self._redis_available = False

        entry = self._memory.get(key)
        if entry is None:
            return None
        expires_at, payload = entry
        if time.monotonic() > expires_at:
            self._memory.pop(key, None)
            return None
        self._memory.move_to_end(key)
        return payload

    async def set(self, request: ChatCompletionRequest, payload: dict[str, Any]) -> None:
        if not self.enabled or request.bypass_cache:
            return

        key = self.build_key(request)
        if self._redis_available and self._redis is not None:
            try:
                await self._redis.setex(key, self.ttl_seconds, json.dumps(payload))
                return
            except Exception:  # noqa: BLE001
                self._redis_available = False

        self._memory[key] = (time.monotonic() + self.ttl_seconds, payload)
        self._memory.move_to_end(key)
        while len(self._memory) > self._max_memory_items:
            self._memory.popitem(last=False)


@dataclass
class _SemanticEntry:
    prompt_text: str
    numeric_tokens: tuple[str, ...]
    payload: dict[str, Any]
    expires_at: float


class _NamespaceHNSWIndex:
    """Single-namespace FAISS HNSW index with TTL metadata."""

    def __init__(self, dimension: int, hnsw_m: int = 32, ef_search: int = 64) -> None:
        self.dimension = dimension
        self.index = faiss.IndexHNSWFlat(dimension, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = 128
        self.index.hnsw.efSearch = ef_search
        self.entries: list[_SemanticEntry] = []

    def add(self, vector: np.ndarray, entry: _SemanticEntry) -> None:
        vec2d = np.ascontiguousarray(vector.reshape(1, self.dimension), dtype=np.float32)
        self.index.add(vec2d)
        self.entries.append(entry)

    def search(
        self,
        vector: np.ndarray,
        threshold: float,
        query_numbers: tuple[str, ...],
        numeric_guard: bool,
        top_k: int = 5,
    ) -> tuple[_SemanticEntry | None, float]:
        if not self.entries:
            return None, 0.0

        k = min(top_k, len(self.entries))
        vec2d = np.ascontiguousarray(vector.reshape(1, self.dimension), dtype=np.float32)
        scores, indices = self.index.search(vec2d, k)
        now = time.monotonic()

        best_score = 0.0
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0 or idx >= len(self.entries):
                continue
            sim = float(score)
            best_score = max(best_score, sim)
            if sim < threshold:
                break
            candidate = self.entries[idx]
            if now > candidate.expires_at:
                continue
            if numeric_guard and candidate.numeric_tokens != query_numbers:
                continue
            return candidate, sim

        return None, best_score


class FAISSSemanticCache:
    """Tier 2: Namespace-partitioned FAISS HNSW semantic similarity cache."""

    def __init__(
        self,
        embedder: EmbeddingProvider | None = None,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 3600,
        max_entries_per_namespace: int = 5000,
        hnsw_m: int = 32,
        ef_search: int = 64,
        numeric_guard: bool = True,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries_per_namespace = max_entries_per_namespace
        self.hnsw_m = hnsw_m
        self.ef_search = ef_search
        self.numeric_guard = numeric_guard
        self._embedder = embedder or FastEmbedProvider()
        self._namespaces: dict[str, _NamespaceHNSWIndex] = {}
        self._lock = Lock()

    @staticmethod
    def _extract_namespace_and_prompt(request: ChatCompletionRequest) -> tuple[str, str] | None:
        """Partition by system prompt, tools, and model; skip multi-turn stateful chats."""
        non_system = [m for m in request.messages if m.role != "system"]
        # Only semantic-cache single-turn user queries (multi-turn context depends on full history)
        if len(non_system) != 1 or non_system[0].role != "user" or not non_system[0].content:
            return None

        system_msgs = [m.content or "" for m in request.messages if m.role == "system"]
        ns_obj = {
            "model": request.model,
            "system": system_msgs,
            "tools": [t.model_dump(exclude_none=True) for t in request.tools]
            if request.tools
            else None,
        }
        ns_hash = hashlib.sha256(
            json.dumps(ns_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return ns_hash, non_system[0].content.strip()

    @staticmethod
    def _extract_numbers(text: str) -> tuple[str, ...]:
        normalized = _WORD_NUM_RE.sub(lambda m: _NUMBER_WORDS[m.group(0).lower()], text)
        return tuple(_NUMERIC_RE.findall(normalized))

    def _lookup_sync(self, request: ChatCompletionRequest) -> CacheLookupResult:
        start = time.perf_counter()
        extracted = self._extract_namespace_and_prompt(request)
        if extracted is None:
            return CacheLookupResult(hit=False, tier="miss", lookup_ms=0.0)

        ns_key, prompt_text = extracted
        with self._lock:
            ns_index = self._namespaces.get(ns_key)
        if ns_index is None:
            return CacheLookupResult(
                hit=False,
                tier="miss",
                lookup_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        query_vec = self._embedder.embed(prompt_text)
        query_numbers = self._extract_numbers(prompt_text)

        with self._lock:
            entry, sim = ns_index.search(
                vector=query_vec,
                threshold=self.similarity_threshold,
                query_numbers=query_numbers,
                numeric_guard=self.numeric_guard,
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if entry is not None:
            return CacheLookupResult(
                hit=True,
                tier="semantic",
                payload=entry.payload,
                similarity=round(sim, 4),
                lookup_ms=elapsed_ms,
            )
        return CacheLookupResult(
            hit=False,
            tier="miss",
            similarity=round(sim, 4),
            lookup_ms=elapsed_ms,
        )

    def _store_sync(self, request: ChatCompletionRequest, payload: dict[str, Any]) -> None:
        extracted = self._extract_namespace_and_prompt(request)
        if extracted is None:
            return
        ns_key, prompt_text = extracted
        vec = self._embedder.embed(prompt_text)
        entry = _SemanticEntry(
            prompt_text=prompt_text,
            numeric_tokens=self._extract_numbers(prompt_text),
            payload=payload,
            expires_at=time.monotonic() + self.ttl_seconds,
        )

        with self._lock:
            ns_index = self._namespaces.get(ns_key)
            if ns_index is None:
                ns_index = _NamespaceHNSWIndex(
                    dimension=len(vec), hnsw_m=self.hnsw_m, ef_search=self.ef_search
                )
                self._namespaces[ns_key] = ns_index
            if len(ns_index.entries) >= self.max_entries_per_namespace:
                # Reset stale entries when full to bound memory predictably
                self._namespaces[ns_key] = _NamespaceHNSWIndex(
                    dimension=len(vec), hnsw_m=self.hnsw_m, ef_search=self.ef_search
                )
                ns_index = self._namespaces[ns_key]
            ns_index.add(vec, entry)

    async def get(self, request: ChatCompletionRequest) -> CacheLookupResult:
        if not self.enabled or request.bypass_cache:
            return CacheLookupResult(hit=False, tier="miss")
        return await asyncio.to_thread(self._lookup_sync, request)

    async def set(self, request: ChatCompletionRequest, payload: dict[str, Any]) -> None:
        if not self.enabled or request.bypass_cache:
            return
        await asyncio.to_thread(self._store_sync, request, payload)


class MultiTierCache:
    """Combines Tier 1 Exact (Redis/LRU) and Tier 2 Semantic (FAISS HNSW) caches."""

    def __init__(
        self,
        exact_cache: ExactResponseCache,
        semantic_cache: FAISSSemanticCache | None = None,
    ) -> None:
        self.exact = exact_cache
        self.semantic = semantic_cache

    async def connect(self) -> None:
        await self.exact.connect()

    async def close(self) -> None:
        await self.exact.close()

    @property
    def backend_name(self) -> str:
        exact_name = self.exact.backend_name
        if self.semantic and self.semantic.enabled:
            return f"{exact_name}+faiss_hnsw"
        return exact_name

    async def get(self, request: ChatCompletionRequest) -> CacheLookupResult:
        start = time.perf_counter()
        exact_hit = await self.exact.get(request)
        if exact_hit is not None:
            return CacheLookupResult(
                hit=True,
                tier="exact",
                payload=exact_hit,
                similarity=1.0,
                lookup_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        if self.semantic is not None and self.semantic.enabled:
            return await self.semantic.get(request)

        return CacheLookupResult(
            hit=False,
            tier="miss",
            lookup_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    async def set(self, request: ChatCompletionRequest, payload: dict[str, Any]) -> None:
        await self.exact.set(request, payload)
        if self.semantic is not None and self.semantic.enabled:
            await self.semantic.set(request, payload)
