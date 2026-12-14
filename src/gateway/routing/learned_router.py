"""Learned query-complexity router (ONNX embeddings + structural features -> calibrated classifier).

Predicts P(needs_frontier | request) in [0.0, 1.0] on CPU in ~10-15 ms while sharing
the gateway's existing FastEmbedProvider instance (zero duplicate model memory).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import structlog

from gateway.cache.embeddings import EmbeddingProvider, FastEmbedProvider
from gateway.routing.router import RouteDecision
from gateway.schemas import ChatCompletionRequest

logger = structlog.get_logger(__name__)

_REASONING_RE = re.compile(
    r"\b("
    r"prove|derive|architect|trade[- ]?offs?|distributed|concurrency|deadlock|"
    r"step[- ]by[- ]step|analyze|compare|contrast|optimize|algorithm|complexity|"
    r"security|vulnerability|refactor|system design|theorem|multi[- ]step|"
    r"debug|root cause|bottleneck|race condition|consistency|consensus|latency"
    r")\b",
    re.IGNORECASE,
)

_CODE_RE = re.compile(
    r"```|\bdef\s+\w+|\bclass\s+\w+|\bSELECT\b.+\bFROM\b|\bCREATE\s+TABLE\b",
    re.IGNORECASE | re.DOTALL,
)

_MULTI_CONSTRAINT_RE = re.compile(
    r"\b(and also|furthermore|additionally|however|whereas|given that|assuming|constraints?)\b",
    re.IGNORECASE,
)


def extract_structural_features(request: ChatCompletionRequest) -> np.ndarray:
    """Extract 8 scale-normalized structural features from a ChatCompletionRequest."""
    text = "\n".join(m.content or "" for m in request.messages)
    char_len = len(text)
    word_count = len(text.split())
    non_system_turns = sum(1 for m in request.messages if m.role != "system")
    tool_count = len(request.tools or [])
    reasoning_hits = len(_REASONING_RE.findall(text))
    has_code = 1.0 if _CODE_RE.search(text) else 0.0
    constraint_hits = len(_MULTI_CONSTRAINT_RE.findall(text))
    question_marks = text.count("?")

    return np.array(
        [
            math.log1p(char_len) / 10.0,
            math.log1p(word_count) / 8.0,
            min(1.0, non_system_turns / 8.0),
            min(1.0, tool_count / 8.0),
            min(1.0, reasoning_hits / 5.0),
            has_code,
            min(1.0, constraint_hits / 4.0),
            min(1.0, question_marks / 4.0),
        ],
        dtype=np.float32,
    )


def build_prompt_text(request: ChatCompletionRequest) -> str:
    """Concatenate user/assistant turns for semantic embedding (system prompt truncated)."""
    parts: list[str] = []
    for msg in request.messages:
        if msg.role == "system":
            continue
        if msg.content:
            parts.append(msg.content.strip())
    if not parts:
        parts = [m.content or "" for m in request.messages]
    return "\n".join(parts)[:2000]


class LearnedComplexityRouter:
    """Calibrated ML router combining dense BGE embeddings with structural prompt features."""

    def __init__(
        self,
        classifier: Any,
        embedder: EmbeddingProvider | None = None,
        threshold: float = 0.50,
        model_version: str = "learned-logreg-v1",
    ) -> None:
        self._classifier = classifier
        self._embedder = embedder or FastEmbedProvider()
        self.threshold = threshold
        self.model_version = model_version

    @classmethod
    def from_artifact(
        cls,
        artifact_path: str | Path,
        embedder: EmbeddingProvider | None = None,
        threshold: float | None = None,
    ) -> LearnedComplexityRouter:
        bundle = joblib.load(Path(artifact_path))
        clf = bundle["classifier"]
        default_thresh = float(bundle.get("recommended_threshold", 0.50))
        version = str(bundle.get("model_version", "learned-logreg-v1"))
        logger.info(
            "router.learned_model_loaded",
            artifact=str(artifact_path),
            version=version,
            threshold=threshold if threshold is not None else default_thresh,
        )
        return cls(
            classifier=clf,
            embedder=embedder,
            threshold=threshold if threshold is not None else default_thresh,
            model_version=version,
        )

    def featurize(self, request: ChatCompletionRequest) -> np.ndarray:
        emb = self._embedder.embed(build_prompt_text(request))
        struct = extract_structural_features(request)
        return np.concatenate([emb, struct]).astype(np.float32)

    def score(self, request: ChatCompletionRequest) -> float:
        features = self.featurize(request).reshape(1, -1)
        proba = float(self._classifier.predict_proba(features)[0, 1])
        return round(min(1.0, max(0.0, proba)), 4)

    def route(self, request: ChatCompletionRequest) -> RouteDecision:
        if request.model == "frontier":
            return RouteDecision(tier="frontier", complexity_score=1.0, reason="explicit_frontier")
        if request.model == "specialist":
            return RouteDecision(
                tier="specialist", complexity_score=0.0, reason="explicit_specialist"
            )

        prob_frontier = self.score(request)
        if prob_frontier >= self.threshold:
            return RouteDecision(
                tier="frontier",
                complexity_score=prob_frontier,
                reason=f"{self.model_version}:p({prob_frontier:.2f})>=tau({self.threshold:.2f})",
            )
        return RouteDecision(
            tier="specialist",
            complexity_score=prob_frontier,
            reason=f"{self.model_version}:p({prob_frontier:.2f})<tau({self.threshold:.2f})",
        )
