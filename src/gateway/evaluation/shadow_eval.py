"""Async zero-latency-impact Shadow Evaluator & Reference-Guided Rubric LLM-as-a-Judge.

Samples a configurable fraction of specialist-routed traffic in the background:
  1. Replays the prompt to the frontier model to obtain a reference answer.
  2. Grades the specialist answer against the reference using a strict JSON rubric judge
     (accuracy, completeness, tool/format adherence) -> PASS / FAIL verdict.
  3. Feeds the verdict to QualityCircuitBreaker and Prometheus telemetry.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import structlog

from gateway.evaluation.circuit_breaker import QualityCircuitBreaker
from gateway.metrics import SHADOW_EVALS_TOTAL
from gateway.providers.base import LLMProvider
from gateway.schemas import ChatCompletionRequest, ChatMessage

logger = structlog.get_logger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial AI quality auditor calibrating a smaller specialist LLM "
    "against a frontier reference answer.\n"
    "Evaluate whether the CANDIDATE response is factually accurate, follows all instructions "
    "(including JSON/tool arguments if present), and preserves the essential correctness of the "
    "REFERENCE response.\n"
    "Ignore superficial style or verbosity differences; penalize hallucinations, wrong numbers, "
    "missing key steps, wrong function names/arguments, or refusal on answerable prompts.\n"
    "Respond ONLY with a single JSON object matching this exact schema:\n"
    '{"verdict": "PASS" or "FAIL", "score": 1-5, "reason": "concise 1-sentence rationale"}'
)


@dataclass(frozen=True)
class JudgeVerdict:
    passed: bool
    score: int
    reason: str
    raw_valid: bool = True


@dataclass(frozen=True)
class ShadowEvalRecord:
    timestamp: float
    prompt_preview: str
    specialist_model: str
    frontier_model: str
    passed: bool
    score: int
    reason: str
    eval_latency_ms: float


def build_judge_request(
    prompt: str,
    candidate_answer: str,
    reference_answer: str,
    *,
    swap_presentation: bool = False,
) -> ChatCompletionRequest:
    """Build deterministic rubric-judge prompt (supports swapped order for bias checks)."""
    if swap_presentation:
        body = (
            f"### User Prompt\n{prompt}\n\n"
            f"### CANDIDATE Response (Evaluate This)\n{candidate_answer}\n\n"
            f"### REFERENCE Response (Frontier Baseline)\n{reference_answer}\n\n"
            "Return ONLY the JSON verdict object."
        )
    else:
        body = (
            f"### User Prompt\n{prompt}\n\n"
            f"### REFERENCE Response (Frontier Baseline)\n{reference_answer}\n\n"
            f"### CANDIDATE Response (Evaluate This)\n{candidate_answer}\n\n"
            "Return ONLY the JSON verdict object."
        )
    return ChatCompletionRequest(
        model="frontier",
        messages=[
            ChatMessage(role="system", content=JUDGE_SYSTEM_PROMPT),
            ChatMessage(role="user", content=body),
        ],
        temperature=0.0,
        max_tokens=200,
        bypass_cache=True,
    )


def parse_judge_verdict(text: str | None) -> JudgeVerdict:
    """Parse structured JSON judge output safely with defensive fallback."""
    if not text:
        return JudgeVerdict(passed=False, score=1, reason="empty_judge_output", raw_valid=False)

    match = _JSON_BLOCK_RE.search(text)
    if not match:
        return JudgeVerdict(passed=False, score=1, reason="unparseable_judge_json", raw_valid=False)

    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return JudgeVerdict(passed=False, score=1, reason="invalid_judge_json", raw_valid=False)

    verdict_str = str(obj.get("verdict", "")).strip().upper()
    score = int(obj.get("score", 3))
    score = max(1, min(5, score))
    reason = str(obj.get("reason", "")).strip()[:240]

    if verdict_str in ("PASS", "FAIL"):
        passed = verdict_str == "PASS"
    else:
        passed = score >= 4

    return JudgeVerdict(passed=passed, score=score, reason=reason, raw_valid=True)


class ShadowEvaluator:
    """Background async shadow evaluation runner wired to QualityCircuitBreaker."""

    def __init__(
        self,
        *,
        frontier_provider: LLMProvider,
        frontier_model: str,
        judge_model: str,
        circuit_breaker: QualityCircuitBreaker,
        sample_rate: float = 0.10,
        enabled: bool = True,
        max_history: int = 50,
        rng: random.Random | None = None,
    ) -> None:
        self._frontier_provider = frontier_provider
        self.frontier_model = frontier_model
        self.judge_model = judge_model
        self.circuit_breaker = circuit_breaker
        self.sample_rate = sample_rate
        self.enabled = enabled
        self._rng = rng or random.Random()
        self._history: deque[ShadowEvalRecord] = deque(maxlen=max_history)
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self.total_evaluated = 0
        self.total_passed = 0
        self.total_errors = 0

    def should_sample(self) -> bool:
        if not self.enabled or self.sample_rate <= 0.0:
            return False
        return self._rng.random() < self.sample_rate

    def maybe_schedule(
        self,
        *,
        request: ChatCompletionRequest,
        specialist_model: str,
        specialist_output: str,
    ) -> bool:
        """Schedule non-blocking shadow evaluation if sampled; returns True when scheduled."""
        if not specialist_output.strip() or not self.should_sample():
            return False

        task = asyncio.create_task(
            self.evaluate_once(
                request=request,
                specialist_model=specialist_model,
                specialist_output=specialist_output,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return True

    async def evaluate_once(
        self,
        *,
        request: ChatCompletionRequest,
        specialist_model: str,
        specialist_output: str,
    ) -> ShadowEvalRecord | None:
        t0 = time.perf_counter()
        prompt_text = "\n".join(
            m.content or "" for m in request.messages if m.role != "system"
        ).strip()

        try:
            ref_res = await self._frontier_provider.complete(request, model=self.frontier_model)
            ref_text = ref_res.content or (
                json.dumps([tc.model_dump() for tc in ref_res.tool_calls])
                if ref_res.tool_calls
                else ""
            )

            judge_req = build_judge_request(
                prompt=prompt_text,
                candidate_answer=specialist_output,
                reference_answer=ref_text,
            )
            judge_res = await self._frontier_provider.complete(judge_req, model=self.judge_model)
            verdict = parse_judge_verdict(judge_res.content)
        except Exception as exc:  # noqa: BLE001
            self.total_errors += 1
            SHADOW_EVALS_TOTAL.labels(verdict="error").inc()
            logger.warning("shadow_eval.failed", error=str(exc))
            return None

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.total_evaluated += 1
        if verdict.passed:
            self.total_passed += 1
        SHADOW_EVALS_TOTAL.labels(verdict="pass" if verdict.passed else "fail").inc()
        self.circuit_breaker.record_outcome(verdict.passed, reason=verdict.reason)

        rec = ShadowEvalRecord(
            timestamp=time.time(),
            prompt_preview=prompt_text[:120],
            specialist_model=specialist_model,
            frontier_model=self.frontier_model,
            passed=verdict.passed,
            score=verdict.score,
            reason=verdict.reason,
            eval_latency_ms=elapsed_ms,
        )
        self._history.append(rec)
        return rec

    async def shutdown(self) -> None:
        if not self._pending_tasks:
            return
        for task in list(self._pending_tasks):
            task.cancel()
        await asyncio.gather(*self._pending_tasks, return_exceptions=True)
        self._pending_tasks.clear()

    def summary(self) -> dict[str, Any]:
        pass_rate = (
            round(self.total_passed / self.total_evaluated * 100.0, 2)
            if self.total_evaluated > 0
            else None
        )
        return {
            "enabled": self.enabled,
            "sample_rate": self.sample_rate,
            "judge_model": self.judge_model,
            "total_evaluated": self.total_evaluated,
            "total_passed": self.total_passed,
            "total_errors": self.total_errors,
            "overall_pass_rate_pct": pass_rate,
            "circuit_breaker": self.circuit_breaker.snapshot(),
            "recent_verdicts": [asdict(r) for r in list(self._history)[-10:]],
        }
