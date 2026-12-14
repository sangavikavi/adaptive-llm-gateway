"""Unit & integration tests for QualityCircuitBreaker and async ShadowEvaluator."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from gateway.cache.embeddings import DeterministicHashEmbedder
from gateway.cache.semantic_cache import ExactResponseCache, FAISSSemanticCache, MultiTierCache
from gateway.config import Settings
from gateway.evaluation.circuit_breaker import BreakerState, QualityCircuitBreaker
from gateway.evaluation.shadow_eval import ShadowEvaluator, parse_judge_verdict
from gateway.main import GatewayService, create_app
from gateway.providers.base import LLMProvider, ProviderResult, StreamDelta
from gateway.schemas import ChatCompletionRequest


class _FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class _JudgeAwareStubProvider(LLMProvider):
    name = "gemini"

    def __init__(self, verdict_json: str) -> None:
        self.verdict_json = verdict_json
        self.calls: list[str] = []

    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        self.calls.append(model)
        is_judge = any(
            m.role == "system" and "quality auditor" in (m.content or "").lower()
            for m in request.messages
        )
        content = self.verdict_json if is_judge else f"response-from-{model}"
        return ProviderResult(
            model=model,
            content=content,
            prompt_tokens=50,
            completion_tokens=20,
            ttft_ms=10.0,
            tpot_ms=0.5,
            total_latency_ms=20.0,
        )

    async def stream(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        yield StreamDelta(content="ok")
        yield StreamDelta(is_final=True, prompt_tokens=10, completion_tokens=1)


def test_circuit_breaker_trips_open_and_recovers_after_cooldown() -> None:
    clock = _FakeClock()
    cb = QualityCircuitBreaker(
        window_size=10,
        min_samples=5,
        min_win_rate=0.80,
        cooldown_seconds=60.0,
        half_open_success_threshold=2,
        clock=clock,
    )
    assert cb.state == BreakerState.CLOSED
    assert cb.allow_specialist() is True

    # 3 passes + 2 fails => 60% < 80% SLA -> trips OPEN
    for outcome in [True, True, True, False, False]:
        cb.record_outcome(outcome)

    assert cb.state == BreakerState.OPEN
    assert cb.allow_specialist() is False
    assert cb.snapshot()["trip_count"] == 1

    # Advance past cooldown -> HALF_OPEN
    clock.advance(61.0)
    assert cb.state == BreakerState.HALF_OPEN
    assert cb.allow_specialist() is True

    # Failed probe during HALF_OPEN re-opens immediately
    cb.record_outcome(False, reason="hallucination")
    assert cb.state == BreakerState.OPEN
    assert cb.snapshot()["trip_count"] == 2

    # Advance again and pass 2 consecutive probes -> CLOSED
    clock.advance(61.0)
    cb.record_outcome(True)
    assert cb.state == BreakerState.HALF_OPEN
    cb.record_outcome(True)
    assert cb.state == BreakerState.CLOSED


def test_parse_judge_verdict_handles_valid_markdown_and_malformed_text() -> None:
    good = '```json\n{"verdict": "PASS", "score": 5, "reason": "Accurate and concise."}\n```'
    v1 = parse_judge_verdict(good)
    assert v1.passed is True
    assert v1.score == 5
    assert v1.raw_valid is True

    bad = "I think it looks okay maybe"
    v2 = parse_judge_verdict(bad)
    assert v2.passed is False
    assert v2.raw_valid is False


@pytest.mark.asyncio
async def test_shadow_eval_trips_breaker_and_gateway_escalates_to_frontier() -> None:
    fail_json = json.dumps({"verdict": "FAIL", "score": 2, "reason": "Wrong argument value."})
    stub = _JudgeAwareStubProvider(verdict_json=fail_json)
    cb = QualityCircuitBreaker(window_size=10, min_samples=2, min_win_rate=0.80)
    shadow = ShadowEvaluator(
        frontier_provider=stub,
        frontier_model="gemini-3.5-flash",
        judge_model="gemini-3.5-flash",
        circuit_breaker=cb,
        sample_rate=1.0,
        enabled=True,
    )
    settings = Settings(
        gemini_api_key="test",
        vllm_enabled=False,
        cache_enabled=False,
        router_mode="heuristic",
    )
    cache = MultiTierCache(
        exact_cache=ExactResponseCache(redis_url="redis://127.0.0.1:6399/0", enabled=False),
        semantic_cache=FAISSSemanticCache(embedder=DeterministicHashEmbedder(), enabled=False),
    )
    service = GatewayService(
        settings=settings,
        gemini_provider=stub,
        cache=cache,
        circuit_breaker=cb,
        shadow_evaluator=shadow,
    )
    app = create_app(service=service)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Two simple queries go to specialist; background shadow judge fails both -> breaker OPENS
        for i in range(2):
            r = await client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": f"Hi {i}"}]},
            )
            assert r.status_code == 200
            assert r.json()["gateway_metadata"]["tier"] == "specialist"

        await asyncio.sleep(0.05)
        summary = (await client.get("/v1/shadow/summary")).json()
        assert summary["total_evaluated"] == 2
        assert summary["circuit_breaker"]["state"] == "open"

        # Third simple query MUST escalate automatically to frontier due to OPEN breaker
        r3 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi 2"}]},
        )
        assert r3.status_code == 200
        meta3 = r3.json()["gateway_metadata"]
        assert meta3["tier"] == "frontier"
        assert meta3["fallback_triggered"] is True
        assert r3.headers["X-Gateway-Circuit-Breaker"] == "open"

        # Manual ops reset closes breaker again
        reset_resp = await client.post("/v1/circuit-breaker/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["circuit_breaker"]["state"] == "closed"
