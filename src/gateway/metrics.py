"""Prometheus telemetry and in-memory aggregate stats for TTFT, TPOT, routing, and cost."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

REQUESTS_TOTAL = Counter(
    "gateway_requests_total",
    "Total chat completion requests handled by the gateway.",
    ["tier", "model", "status", "cache_hit", "stream"],
)

TTFT_SECONDS = Histogram(
    "gateway_ttft_seconds",
    "Time to first token (seconds).",
    ["tier", "model"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0, 10.0),
)

TPOT_SECONDS = Histogram(
    "gateway_tpot_seconds",
    "Time per output token (seconds/token).",
    ["tier", "model"],
    buckets=(0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.2, 0.5),
)

E2E_LATENCY_SECONDS = Histogram(
    "gateway_request_duration_seconds",
    "End-to-end request duration (seconds).",
    ["tier", "model"],
    buckets=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0),
)

TOKENS_TOTAL = Counter(
    "gateway_tokens_total",
    "Total tokens processed by direction (prompt vs completion).",
    ["tier", "model", "direction"],
)

COST_USD_TOTAL = Counter(
    "gateway_cost_usd_total",
    "Total estimated inference cost in USD.",
    ["tier", "model"],
)

COST_SAVED_USD_TOTAL = Counter(
    "gateway_cost_saved_usd_total",
    "Total estimated cost saved in USD relative to always-frontier baseline.",
)

ROUTER_COMPLEXITY_HIST = Histogram(
    "gateway_router_complexity_score",
    "Distribution of predicted query complexity scores.",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

CACHE_LOOKUPS_TOTAL = Counter(
    "gateway_cache_lookups_total",
    "Cache lookups broken down by outcome tier (exact, semantic, miss).",
    ["cache_tier"],
)

SEMANTIC_CACHE_SIMILARITY = Histogram(
    "gateway_semantic_cache_similarity",
    "Top cosine similarity scores observed during semantic cache lookups.",
    buckets=(0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.95, 0.98, 1.0),
)

SHADOW_EVALS_TOTAL = Counter(
    "gateway_shadow_evals_total",
    "Total background shadow evaluations by verdict (pass, fail, error).",
    ["verdict"],
)

SHADOW_WIN_RATE = Gauge(
    "gateway_shadow_win_rate",
    "Rolling window specialist quality pass-rate from shadow evaluations.",
)

CIRCUIT_BREAKER_STATE = Gauge(
    "gateway_circuit_breaker_state",
    "Quality circuit breaker state (0=closed, 1=half_open, 2=open).",
)

CIRCUIT_BREAKER_TRIPS_TOTAL = Counter(
    "gateway_circuit_breaker_trips_total",
    "Total number of times the quality circuit breaker tripped open.",
)


@dataclass
class GatewayStatsTracker:
    """Thread-safe in-memory summary exposed at /v1/stats for quick inspection."""

    _lock: Lock = field(default_factory=Lock, repr=False)
    total_requests: int = 0
    specialist_requests: int = 0
    frontier_requests: int = 0
    cache_hits: int = 0
    exact_cache_hits: int = 0
    semantic_cache_hits: int = 0
    fallback_count: int = 0
    total_cost_usd: float = 0.0
    total_frontier_equiv_usd: float = 0.0
    total_cost_saved_usd: float = 0.0
    ttft_ms_sum: float = 0.0
    tpot_ms_sum: float = 0.0

    def record(
        self,
        *,
        tier: str,
        model: str,
        status: str,
        cache_hit: bool,
        cache_tier: str = "miss",
        cache_similarity: float = 0.0,
        stream: bool,
        fallback_triggered: bool,
        complexity_score: float,
        ttft_ms: float,
        tpot_ms: float,
        total_latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        frontier_equiv_usd: float,
        cost_saved_usd: float,
    ) -> None:
        REQUESTS_TOTAL.labels(
            tier=tier,
            model=model,
            status=status,
            cache_hit=str(cache_hit).lower(),
            stream=str(stream).lower(),
        ).inc()
        CACHE_LOOKUPS_TOTAL.labels(cache_tier=cache_tier).inc()
        if cache_similarity > 0.0:
            SEMANTIC_CACHE_SIMILARITY.observe(cache_similarity)
        TTFT_SECONDS.labels(tier=tier, model=model).observe(max(0.0, ttft_ms / 1000.0))
        if tpot_ms > 0:
            TPOT_SECONDS.labels(tier=tier, model=model).observe(tpot_ms / 1000.0)
        E2E_LATENCY_SECONDS.labels(tier=tier, model=model).observe(
            max(0.0, total_latency_ms / 1000.0)
        )
        TOKENS_TOTAL.labels(tier=tier, model=model, direction="prompt").inc(prompt_tokens)
        TOKENS_TOTAL.labels(tier=tier, model=model, direction="completion").inc(completion_tokens)
        COST_USD_TOTAL.labels(tier=tier, model=model).inc(cost_usd)
        COST_SAVED_USD_TOTAL.inc(cost_saved_usd)
        ROUTER_COMPLEXITY_HIST.observe(complexity_score)

        with self._lock:
            self.total_requests += 1
            if cache_hit:
                self.cache_hits += 1
                if cache_tier == "semantic":
                    self.semantic_cache_hits += 1
                else:
                    self.exact_cache_hits += 1
            elif tier == "specialist":
                self.specialist_requests += 1
            else:
                self.frontier_requests += 1
            if fallback_triggered:
                self.fallback_count += 1
            self.total_cost_usd += cost_usd
            self.total_frontier_equiv_usd += frontier_equiv_usd
            self.total_cost_saved_usd += cost_saved_usd
            self.ttft_ms_sum += ttft_ms
            self.tpot_ms_sum += tpot_ms

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            n = max(1, self.total_requests)
            savings_pct = (
                (self.total_cost_saved_usd / self.total_frontier_equiv_usd) * 100.0
                if self.total_frontier_equiv_usd > 0
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "route_distribution": {
                    "specialist": self.specialist_requests,
                    "frontier": self.frontier_requests,
                    "cache_hits": self.cache_hits,
                    "exact_cache_hits": self.exact_cache_hits,
                    "semantic_cache_hits": self.semantic_cache_hits,
                    "specialist_pct": round((self.specialist_requests / n) * 100.0, 2),
                    "cache_hit_pct": round((self.cache_hits / n) * 100.0, 2),
                },
                "fallback_count": self.fallback_count,
                "latency": {
                    "avg_ttft_ms": round(self.ttft_ms_sum / n, 2),
                    "avg_tpot_ms": round(self.tpot_ms_sum / n, 2),
                },
                "economics": {
                    "total_cost_usd": round(self.total_cost_usd, 6),
                    "frontier_baseline_usd": round(self.total_frontier_equiv_usd, 6),
                    "total_cost_saved_usd": round(self.total_cost_saved_usd, 6),
                    "cost_reduction_pct": round(savings_pct, 2),
                },
            }
