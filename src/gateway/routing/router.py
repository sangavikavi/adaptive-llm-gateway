"""Modular query-complexity router with heuristic baseline and clean Phase 4 ML interface."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

from gateway.schemas import ChatCompletionRequest


@dataclass(frozen=True)
class RouteDecision:
    tier: Literal["specialist", "frontier"]
    complexity_score: float
    reason: str


class QueryRouter(Protocol):
    def route(self, request: ChatCompletionRequest) -> RouteDecision: ...


_REASONING_PATTERNS = re.compile(
    r"\b("
    r"prove|derive|architect|trade[- ]?offs?|distributed|concurrency|deadlock|"
    r"step[- ]by[- ]step|analyze|compare and contrast|optimize|algorithm|"
    r"security vulnerability|sql injection|refactor|system design|theorem|"
    r"multi[- ]step|debug|root cause"
    r")\b",
    re.IGNORECASE,
)

_CODE_PATTERNS = re.compile(
    r"```|\bdef\s+\w+|\bclass\s+\w+|\bSELECT\b.+\bFROM\b", re.IGNORECASE | re.DOTALL
)


class HeuristicComplexityRouter:
    """Fast (<1ms) Phase 1 baseline router.

    Scores query difficulty in [0.0, 1.0] using interpretable signals:
    prompt length, reasoning keywords, code/SQL structure, tool schema count,
    and multi-turn conversation depth.

    In Phase 4, this is swapped with a trained DeBERTa / embedding classifier
    evaluated against this baseline on a Cost vs. Accuracy Pareto curve.
    """

    def __init__(self, threshold: float = 0.55) -> None:
        self.threshold = threshold

    def score(self, request: ChatCompletionRequest) -> float:
        text = "\n".join(m.content or "" for m in request.messages)
        char_len = len(text)

        score = 0.0
        # 1. Prompt length contribution (0.0 .. 0.30)
        score += min(0.30, char_len / 4000.0 * 0.30)

        # 2. Multi-turn depth contribution (0.0 .. 0.15)
        non_system_turns = sum(1 for m in request.messages if m.role != "system")
        if non_system_turns > 2:
            score += min(0.15, (non_system_turns - 2) * 0.04)

        # 3. Reasoning & synthesis cues (0.0 .. 0.30)
        reasoning_hits = len(_REASONING_PATTERNS.findall(text))
        score += min(0.30, reasoning_hits * 0.12)

        # 4. Code / SQL complexity (0.0 .. 0.15)
        if _CODE_PATTERNS.search(text):
            score += 0.15

        # 5. Multi-tool orchestration complexity (0.0 .. 0.15)
        tool_count = len(request.tools or [])
        if tool_count >= 5:
            score += 0.15
        elif tool_count >= 2:
            score += 0.07

        return round(min(1.0, max(0.0, score)), 4)

    def route(self, request: ChatCompletionRequest) -> RouteDecision:
        if request.model == "frontier":
            return RouteDecision(tier="frontier", complexity_score=1.0, reason="explicit_frontier")
        if request.model == "specialist":
            return RouteDecision(
                tier="specialist", complexity_score=0.0, reason="explicit_specialist"
            )

        complexity = self.score(request)
        if complexity >= self.threshold:
            return RouteDecision(
                tier="frontier",
                complexity_score=complexity,
                reason=f"complexity({complexity:.2f})>=threshold({self.threshold:.2f})",
            )
        return RouteDecision(
            tier="specialist",
            complexity_score=complexity,
            reason=f"complexity({complexity:.2f})<threshold({self.threshold:.2f})",
        )
