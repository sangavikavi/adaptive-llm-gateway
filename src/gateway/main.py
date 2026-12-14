"""FastAPI entrypoint for the Adaptive LLM Serving & Routing Gateway."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import structlog
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from gateway.cache.embeddings import FastEmbedProvider
from gateway.cache.semantic_cache import (
    ExactResponseCache,
    FAISSSemanticCache,
    MultiTierCache,
)
from gateway.config import Settings, get_settings
from gateway.evaluation.circuit_breaker import QualityCircuitBreaker
from gateway.evaluation.shadow_eval import ShadowEvaluator
from gateway.metrics import GatewayStatsTracker
from gateway.pricing import calculate_cost_breakdown
from gateway.providers.base import (
    LLMProvider,
    ProviderError,
    ProviderResult,
    ProviderUnavailableError,
)
from gateway.providers.gemini import GeminiProvider
from gateway.providers.vllm import VLLMProvider
from gateway.routing.learned_router import LearnedComplexityRouter
from gateway.routing.router import HeuristicComplexityRouter, QueryRouter
from gateway.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceMessage,
    CompletionChoice,
    GatewayMetadata,
    UsageInfo,
)

logger = structlog.get_logger(__name__)


class GatewayService:
    """Orchestrates caching, complexity routing, provider dispatch, fallback, and telemetry."""

    def __init__(
        self,
        settings: Settings,
        gemini_provider: LLMProvider | None = None,
        vllm_provider: LLMProvider | None = None,
        router: QueryRouter | None = None,
        cache: MultiTierCache | None = None,
        stats: GatewayStatsTracker | None = None,
        circuit_breaker: QualityCircuitBreaker | None = None,
        shadow_evaluator: ShadowEvaluator | None = None,
    ) -> None:
        self.settings = settings
        self.gemini = gemini_provider or GeminiProvider(api_key=settings.gemini_api_key)
        self.vllm = vllm_provider or VLLMProvider(
            base_url=settings.vllm_base_url,
            api_key=settings.vllm_api_key,
            timeout_seconds=settings.vllm_timeout_seconds,
        )
        self._embedder = FastEmbedProvider(model_name=settings.semantic_cache_model)

        if router is not None:
            self.router = router
            self.router_type = type(router).__name__
        else:
            artifact = Path(settings.router_model_path)
            if settings.router_mode in ("auto", "learned") and artifact.exists():
                self.router = LearnedComplexityRouter.from_artifact(
                    artifact_path=artifact,
                    embedder=self._embedder,
                    threshold=settings.router_complexity_threshold,
                )
                self.router_type = "learned_ml"
            else:
                self.router = HeuristicComplexityRouter(
                    threshold=settings.router_complexity_threshold
                )
                self.router_type = "heuristic"

        if cache is not None:
            self.cache = cache
        else:
            exact = ExactResponseCache(
                redis_url=settings.redis_url,
                ttl_seconds=settings.cache_ttl_seconds,
                enabled=settings.cache_enabled,
            )
            semantic = (
                FAISSSemanticCache(
                    embedder=self._embedder,
                    similarity_threshold=settings.semantic_cache_threshold,
                    ttl_seconds=settings.cache_ttl_seconds,
                    numeric_guard=settings.semantic_cache_numeric_guard,
                    enabled=settings.cache_enabled and settings.semantic_cache_enabled,
                )
                if settings.cache_enabled and settings.semantic_cache_enabled
                else None
            )
            self.cache = MultiTierCache(exact_cache=exact, semantic_cache=semantic)
        self.stats = stats or GatewayStatsTracker()
        self.circuit_breaker = circuit_breaker or QualityCircuitBreaker(
            window_size=settings.cb_window_size,
            min_samples=settings.cb_min_samples,
            min_win_rate=settings.cb_min_win_rate,
            cooldown_seconds=settings.cb_cooldown_seconds,
        )
        self.shadow_evaluator = shadow_evaluator or ShadowEvaluator(
            frontier_provider=self.gemini,
            frontier_model=settings.gemini_frontier_model,
            judge_model=settings.shadow_judge_model,
            circuit_breaker=self.circuit_breaker,
            sample_rate=settings.shadow_eval_sample_rate,
            enabled=settings.shadow_eval_enabled,
        )

    def _select_backend(
        self, request: ChatCompletionRequest, tier: Literal["specialist", "frontier"]
    ) -> tuple[LLMProvider, str, Literal["specialist", "frontier"]]:
        # Explicit Gemini or custom model override
        if request.model not in ("auto", "frontier", "specialist"):
            if request.model.startswith("gemini"):
                effective_tier: Literal["specialist", "frontier"] = (
                    "frontier"
                    if request.model == self.settings.gemini_frontier_model
                    else "specialist"
                )
                return self.gemini, request.model, effective_tier
            if self.settings.vllm_enabled:
                return self.vllm, request.model, "specialist"
            return self.gemini, self.settings.gemini_fast_model, "specialist"

        if tier == "frontier":
            return self.gemini, self.settings.gemini_frontier_model, "frontier"

        # Specialist tier: prefer self-hosted vLLM when enabled, else Gemini fast tier
        if self.settings.vllm_enabled:
            return self.vllm, self.settings.vllm_model_name, "specialist"
        return self.gemini, self.settings.gemini_fast_model, "specialist"

    async def handle_completion(
        self, request: ChatCompletionRequest
    ) -> tuple[ChatCompletionResponse, dict[str, str]]:
        req_start = time.perf_counter()

        # 1. Multi-tier cache lookup BEFORE routing so exact hits stay sub-millisecond
        cache_result = await self.cache.get(request)
        if cache_result.hit and cache_result.payload is not None:
            cached = cache_result.payload
            latency_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
            usage = UsageInfo(**cached["usage"])
            actual_cost, frontier_cost, saved = calculate_cost_breakdown(
                actual_model=cached["model"],
                frontier_model=self.settings.gemini_frontier_model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cache_hit=True,
            )
            cache_provider = (
                self.cache.exact.backend_name if cache_result.tier == "exact" else "faiss_hnsw"
            )
            meta = GatewayMetadata(
                tier="cache",
                provider=cache_provider,
                routed_model=cached["model"],
                complexity_score=0.0,
                cache_hit=True,
                cache_tier=cache_result.tier,
                cache_similarity=cache_result.similarity,
                fallback_triggered=False,
                ttft_ms=latency_ms,
                tpot_ms=0.0,
                total_latency_ms=latency_ms,
                cost_usd=actual_cost,
                frontier_equivalent_cost_usd=frontier_cost,
                cost_saved_usd=saved,
            )
            self.stats.record(
                tier="cache",
                model=cached["model"],
                status="ok",
                cache_hit=True,
                cache_tier=cache_result.tier,
                cache_similarity=cache_result.similarity,
                stream=False,
                fallback_triggered=False,
                complexity_score=0.0,
                ttft_ms=latency_ms,
                tpot_ms=0.0,
                total_latency_ms=latency_ms,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cost_usd=actual_cost,
                frontier_equiv_usd=frontier_cost,
                cost_saved_usd=saved,
            )
            response = ChatCompletionResponse(
                model=cached["model"],
                choices=[CompletionChoice(**c) for c in cached["choices"]],
                usage=usage,
                gateway_metadata=meta,
            )
            return response, self._build_headers(meta)

        # 2. Complexity routing + quality circuit-breaker guard
        decision = self.router.route(request)
        effective_tier = decision.tier
        fallback_triggered = False
        cb_state = self.circuit_breaker.state

        if effective_tier == "specialist" and not self.circuit_breaker.allow_specialist():
            logger.warning("gateway.circuit_breaker_escalated_to_frontier")
            effective_tier = "frontier"
            fallback_triggered = True

        provider, model, tier = self._select_backend(request, effective_tier)

        try:
            result: ProviderResult = await provider.complete(request, model=model)
        except ProviderUnavailableError as exc:
            if provider is self.vllm:
                logger.warning(
                    "gateway.vllm_fallback_to_gemini",
                    error=str(exc),
                    fallback_model=self.settings.gemini_frontier_model,
                )
                fallback_triggered = True
                provider = self.gemini
                model = self.settings.gemini_frontier_model
                tier = "frontier"
                result = await provider.complete(request, model=model)
            else:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        total_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
        actual_cost, frontier_cost, saved = calculate_cost_breakdown(
            actual_model=result.model,
            frontier_model=self.settings.gemini_frontier_model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cache_hit=False,
        )

        choice = CompletionChoice(
            index=0,
            message=ChoiceMessage(
                content=result.content,
                tool_calls=result.tool_calls or None,
            ),
            finish_reason=result.finish_reason,
        )
        usage = UsageInfo(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.prompt_tokens + result.completion_tokens,
        )
        meta = GatewayMetadata(
            tier=tier,
            provider=provider.name,
            routed_model=result.model,
            complexity_score=decision.complexity_score,
            cache_hit=False,
            cache_tier="miss",
            cache_similarity=cache_result.similarity,
            circuit_breaker_state=cb_state.value,
            fallback_triggered=fallback_triggered,
            ttft_ms=result.ttft_ms,
            tpot_ms=result.tpot_ms,
            total_latency_ms=total_ms,
            cost_usd=actual_cost,
            frontier_equivalent_cost_usd=frontier_cost,
            cost_saved_usd=saved,
        )

        # Store in multi-tier cache (Exact + Semantic FAISS HNSW)
        await self.cache.set(
            request,
            {
                "model": result.model,
                "choices": [choice.model_dump()],
                "usage": usage.model_dump(),
            },
        )

        # Schedule async shadow evaluation on specialist traffic (zero hot-path latency)
        if tier == "specialist":
            specialist_text = result.content or (
                json.dumps([tc.model_dump() for tc in result.tool_calls])
                if result.tool_calls
                else ""
            )
            self.shadow_evaluator.maybe_schedule(
                request=request,
                specialist_model=result.model,
                specialist_output=specialist_text,
            )

        self.stats.record(
            tier=tier,
            model=result.model,
            status="ok",
            cache_hit=False,
            cache_tier="miss",
            cache_similarity=cache_result.similarity,
            stream=False,
            fallback_triggered=fallback_triggered,
            complexity_score=decision.complexity_score,
            ttft_ms=result.ttft_ms,
            tpot_ms=result.tpot_ms,
            total_latency_ms=total_ms,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=actual_cost,
            frontier_equiv_usd=frontier_cost,
            cost_saved_usd=saved,
        )

        response = ChatCompletionResponse(
            model=result.model,
            choices=[choice],
            usage=usage,
            gateway_metadata=meta,
        )
        return response, self._build_headers(meta)

    async def stream_completion(
        self, request: ChatCompletionRequest
    ) -> tuple[AsyncIterator[str], dict[str, str]]:
        decision = self.router.route(request)
        effective_tier = decision.tier
        cb_state = self.circuit_breaker.state
        if effective_tier == "specialist" and not self.circuit_breaker.allow_specialist():
            effective_tier = "frontier"
        provider, model, tier = self._select_backend(request, effective_tier)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        headers = {
            "X-Gateway-Tier": tier,
            "X-Gateway-Provider": provider.name,
            "X-Gateway-Model": model,
            "X-Gateway-Complexity": f"{decision.complexity_score:.4f}",
            "X-Gateway-Cache": "bypass",
            "X-Gateway-Circuit-Breaker": cb_state.value,
        }

        async def _event_generator() -> AsyncIterator[str]:
            req_start = time.perf_counter()
            first_token_time: float | None = None
            chunk_count = 0
            prompt_tokens = 0
            completion_tokens = 0
            active_provider = provider
            active_model = model
            active_tier = tier
            fallback_triggered = False

            async def _run_stream(
                p: LLMProvider, m: str
            ) -> AsyncIterator[str]:
                nonlocal first_token_time, chunk_count, prompt_tokens, completion_tokens
                async for delta in p.stream(request, model=m):
                    if delta.is_final:
                        prompt_tokens = delta.prompt_tokens
                        completion_tokens = delta.completion_tokens or chunk_count
                        final_payload: dict[str, Any] = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": m,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": delta.finish_reason or "stop",
                                }
                            ],
                        }
                        yield f"data: {json.dumps(final_payload)}\n\n"
                        continue

                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    chunk_count += 1

                    delta_body: dict[str, Any] = {}
                    if delta.content is not None:
                        delta_body["content"] = delta.content
                    if delta.tool_calls:
                        delta_body["tool_calls"] = [tc.model_dump() for tc in delta.tool_calls]

                    chunk_payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": m,
                        "choices": [{"index": 0, "delta": delta_body, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk_payload)}\n\n"

            try:
                async for sse_line in _run_stream(active_provider, active_model):
                    yield sse_line
            except ProviderUnavailableError:
                if active_provider is self.vllm and first_token_time is None:
                    fallback_triggered = True
                    active_provider = self.gemini
                    active_model = self.settings.gemini_frontier_model
                    active_tier = "frontier"
                    async for sse_line in _run_stream(active_provider, active_model):
                        yield sse_line
                else:
                    raise

            total_s = time.perf_counter() - req_start
            ttft_ms = round(((first_token_time or time.perf_counter()) - req_start) * 1000.0, 2)
            decode_ms = max(0.0, (total_s * 1000.0) - ttft_ms)
            tpot_ms = (
                round(decode_ms / max(1, completion_tokens - 1), 2)
                if completion_tokens > 1
                else 0.0
            )
            actual_cost, frontier_cost, saved = calculate_cost_breakdown(
                actual_model=active_model,
                frontier_model=self.settings.gemini_frontier_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_hit=False,
            )
            self.stats.record(
                tier=active_tier,
                model=active_model,
                status="ok",
                cache_hit=False,
                stream=True,
                fallback_triggered=fallback_triggered,
                complexity_score=decision.complexity_score,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                total_latency_ms=round(total_s * 1000.0, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=actual_cost,
                frontier_equiv_usd=frontier_cost,
                cost_saved_usd=saved,
            )
            yield "data: [DONE]\n\n"

        return _event_generator(), headers

    @staticmethod
    def _build_headers(meta: GatewayMetadata) -> dict[str, str]:
        cache_label = f"{meta.cache_tier}_hit" if meta.cache_hit else "miss"
        return {
            "X-Gateway-Tier": meta.tier,
            "X-Gateway-Provider": meta.provider,
            "X-Gateway-Model": meta.routed_model,
            "X-Gateway-Complexity": f"{meta.complexity_score:.4f}",
            "X-Gateway-Cache": cache_label,
            "X-Gateway-Cache-Similarity": f"{meta.cache_similarity:.4f}",
            "X-Gateway-Circuit-Breaker": meta.circuit_breaker_state,
            "X-Gateway-TTFT-Ms": f"{meta.ttft_ms:.2f}",
            "X-Gateway-Cost-Usd": f"{meta.cost_usd:.8f}",
        }


def create_app(service: GatewayService | None = None) -> FastAPI:
    settings = get_settings()
    gw_service = service or GatewayService(settings=settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await gw_service.cache.connect()
        yield
        await gw_service.shadow_evaluator.shutdown()
        await gw_service.cache.close()
        if isinstance(gw_service.vllm, VLLMProvider):
            await gw_service.vllm.close()

    app = FastAPI(
        title="Adaptive LLM Serving & Routing Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.service = gw_service

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "router_type": gw_service.router_type,
            "cache_backend": gw_service.cache.backend_name,
            "circuit_breaker_state": gw_service.circuit_breaker.state.value,
            "shadow_eval_enabled": gw_service.shadow_evaluator.enabled,
            "vllm_enabled": gw_service.settings.vllm_enabled,
            "gemini_configured": bool(gw_service.settings.gemini_api_key),
            "frontier_model": gw_service.settings.gemini_frontier_model,
            "specialist_model": (
                gw_service.settings.vllm_model_name
                if gw_service.settings.vllm_enabled
                else gw_service.settings.gemini_fast_model
            ),
        }

    @app.get("/v1/stats")
    async def stats() -> dict[str, Any]:
        return gw_service.stats.snapshot()

    @app.get("/v1/shadow/summary")
    async def shadow_summary() -> dict[str, Any]:
        return gw_service.shadow_evaluator.summary()

    @app.post("/v1/circuit-breaker/reset")
    async def reset_circuit_breaker() -> dict[str, Any]:
        gw_service.circuit_breaker.reset()
        return {"status": "reset", "circuit_breaker": gw_service.circuit_breaker.snapshot()}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> Response:
        if request.stream:
            stream_iter, headers = await gw_service.stream_completion(request)
            return StreamingResponse(
                stream_iter,
                media_type="text/event-stream",
                headers=headers,
            )

        completion, headers = await gw_service.handle_completion(request)
        return JSONResponse(content=completion.model_dump(), headers=headers)

    return app


app = create_app()
