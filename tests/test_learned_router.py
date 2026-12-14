"""Unit tests for the LearnedComplexityRouter and RouteLLM training pipeline."""

from __future__ import annotations

from pathlib import Path

from gateway.cache.embeddings import DeterministicHashEmbedder
from gateway.routing.learned_router import LearnedComplexityRouter, extract_structural_features
from gateway.schemas import ChatCompletionRequest, ChatMessage
from training.train_router import train_and_save_router


def test_structural_features_shape_and_bounds() -> None:
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Prove why Raft prevents split brain.")]
    )
    feats = extract_structural_features(req)
    assert feats.shape == (8,)
    assert float(feats.min()) >= 0.0


def test_train_save_load_and_route_separates_simple_vs_complex(tmp_path: Path) -> None:
    artifact = tmp_path / "router.joblib"
    metrics_file = tmp_path / "metrics.json"
    embedder = DeterministicHashEmbedder()

    metrics = train_and_save_router(
        output_path=str(artifact),
        metrics_path=str(metrics_file),
        embedder=embedder,
    )
    assert artifact.exists()
    assert metrics["cv_5fold"]["roc_auc"] >= 0.85

    router = LearnedComplexityRouter.from_artifact(artifact, embedder=embedder, threshold=0.50)

    simple = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="What is the capital of France?")]
    )
    complex_req = ChatCompletionRequest(
        messages=[
            ChatMessage(
                role="user",
                content=(
                    "Analyze the distributed system trade-offs of KV-cache prefix sharing "
                    "vs disaggregated prefill/decode serving and prove step-by-step how "
                    "TTFT and TPOT shift under bursty concurrency."
                ),
            )
        ]
    )

    d_simple = router.route(simple)
    d_complex = router.route(complex_req)
    assert d_simple.tier == "specialist"
    assert d_complex.tier == "frontier"
    assert d_complex.complexity_score > d_simple.complexity_score
