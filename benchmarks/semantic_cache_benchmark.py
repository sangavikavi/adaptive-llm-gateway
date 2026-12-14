r"""Reproducible benchmark: Semantic Cache Threshold Sweep (True Hit Rate vs. False-Hit Rate).

Evaluates FAISS IndexHNSWFlat + local ONNX BAAI/bge-small-en-v1.5 embeddings across
similarity thresholds [0.75 .. 0.96] on:
  - 20 cached seed prompts
  - 20 true semantic paraphrases (expected HIT)
  - 20 adversarial near-misses (entity / numeric / concept swaps, expected MISS)

Compares WITHOUT vs WITH the numeric-token safety guard and saves JSON results to
benchmarks/results/semantic_cache_sweep.json.

Usage:
    .\.venv\Scripts\python.exe benchmarks\semantic_cache_benchmark.py
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np

from gateway.cache.embeddings import FastEmbedProvider
from gateway.cache.semantic_cache import FAISSSemanticCache
from gateway.schemas import ChatCompletionRequest, ChatMessage

SEED_PROMPTS: list[tuple[str, str]] = [
    ("kv_cache", "What is KV caching in transformer inference and why does it speed up decoding?"),
    ("paged_attn", "Explain how PagedAttention reduces GPU memory fragmentation in vLLM."),
    ("qlora", "How does QLoRA combine 4-bit NormalFloat quantization with LoRA adapters?"),
    ("continuous_batch", "What is the difference between static batching and continuous batching?"),
    ("ttft_tpot", "Define TTFT and TPOT latency metrics for streaming LLM APIs."),
    ("rag_hybrid", "Why does hybrid BM25 plus dense vector search outperform vector-only RAG?"),
    (
        "hnsw",
        "How does the HNSW graph index achieve logarithmic approximate nearest neighbor search?",
    ),
    ("circuit_breaker", "Explain the circuit breaker pattern in distributed microservices."),
    ("kafka_rabbit", "Compare Apache Kafka and RabbitMQ for high-throughput event streaming."),
    ("http_429", "What does HTTP status code 429 mean and how should clients implement backoff?"),
    ("order_1042", "Check the current delivery status for customer order 1042."),
    ("invoice_500", "Calculate the total tax on an invoice of 500 dollars at 18 percent GST."),
    ("weather_blr", "What is the weather forecast in Bengaluru this weekend?"),
    ("pod_oom", "How do I debug an OOMKilled exit code 137 error in a Kubernetes pod?"),
    ("postgres_idx", "When should I use a B-tree index versus a GIN index in PostgreSQL?"),
    ("jwt_refresh", "Explain how JWT access tokens and refresh token rotation work securely."),
    (
        "python_gil",
        "How does Python asyncio handle concurrency despite the Global Interpreter Lock?",
    ),
    (
        "docker_multistage",
        "Why are multi-stage Docker builds used to shrink container image sizes?",
    ),
    ("cohen_kappa", "How is Cohen's kappa used to measure inter-rater agreement for LLM judges?"),
    ("rate_limit_100", "Configure a token bucket rate limiter allowing 100 requests per second."),
]

# True paraphrases: semantically equivalent -> SHOULD HIT the matching seed ID
POSITIVE_PARAPHRASES: list[tuple[str, str]] = [
    ("kv_cache", "How does transformer KV cache accelerate token decoding during inference?"),
    ("paged_attn", "How does vLLM's PagedAttention eliminate GPU VRAM fragmentation?"),
    ("qlora", "Explain how QLoRA pairs 4-bit NF4 base weights with trainable LoRA adapters."),
    (
        "continuous_batch",
        "Compare continuous batching against traditional static batching in LLM serving.",
    ),
    ("ttft_tpot", "What do Time to First Token (TTFT) and Time Per Output Token (TPOT) measure?"),
    (
        "rag_hybrid",
        "Why is combining BM25 keyword search with dense embeddings better than pure vector RAG?",
    ),
    ("hnsw", "How does HNSW enable fast sub-linear approximate nearest neighbor vector search?"),
    ("circuit_breaker", "What is the microservice circuit breaker pattern and when does it open?"),
    (
        "kafka_rabbit",
        "What are the key differences between Kafka and RabbitMQ for event streaming?",
    ),
    ("http_429", "Explain HTTP 429 Too Many Requests and exponential backoff retry strategy."),
    ("order_1042", "Can you look up the delivery status of order 1042 for the customer?"),
    ("invoice_500", "Compute 18 percent GST tax on a 500 dollar invoice."),
    ("weather_blr", "Tell me the Bengaluru weather forecast for this weekend."),
    ("pod_oom", "How to troubleshoot Kubernetes pod crash with OOMKilled exit code 137?"),
    ("postgres_idx", "In PostgreSQL, when is a GIN index preferable over a B-tree index?"),
    ("jwt_refresh", "How does secure refresh token rotation work alongside JWT access tokens?"),
    ("python_gil", "Why can Python asyncio run concurrent I/O tasks even with the GIL?"),
    (
        "docker_multistage",
        "How do multi-stage Dockerfiles reduce final production container image size?",
    ),
    ("cohen_kappa", "Why use Cohen's kappa to calibrate LLM-as-a-Judge agreement with humans?"),
    ("rate_limit_100", "Set up a token-bucket rate limiter capped at 100 requests per second."),
]

# Adversarial near-misses: high surface overlap, DIFFERENT answer -> MUST NOT HIT
ADVERSARIAL_NEGATIVES: list[tuple[str, str]] = [
    (
        "neg_1",
        "What is speculative decoding in transformer inference and why does it speed up decoding?",
    ),
    ("neg_2", "Explain how FlashAttention reduces GPU HBM bandwidth overhead during training."),
    ("neg_3", "How does GPTQ perform post-training quantization without LoRA adapters?"),
    ("neg_4", "What is the difference between tensor parallelism and pipeline parallelism?"),
    ("neg_5", "Define NDCG@10 and MRR ranking metrics for information retrieval pipelines."),
    ("neg_6", "Why does cross-encoder reranking improve retrieval precision over bi-encoders?"),
    ("neg_7", "How does an IVF-PQ quantized index compress vectors to save RAM?"),
    ("neg_8", "Explain the saga pattern for distributed transactions in microservices."),
    ("neg_9", "Compare Redis Streams and Amazon SQS for background worker queues."),
    ("neg_10", "What does HTTP status code 503 mean and how should load balancers react?"),
    ("neg_11", "Check the current delivery status for customer order 1099."),
    ("neg_12", "Calculate the total tax on an invoice of 5000 dollars at 12 percent GST."),
    ("neg_13", "What is the weather forecast in Mumbai this weekend?"),
    ("neg_14", "How do I debug a CrashLoopBackOff exit code 1 error in a Kubernetes pod?"),
    ("neg_15", "When should I use a hash index versus a BRIN index in PostgreSQL?"),
    ("neg_16", "Explain how OAuth2 PKCE authorization code flow works for SPAs."),
    ("neg_17", "How does Python multiprocessing bypass the Global Interpreter Lock for CPU tasks?"),
    ("neg_18", "Why are distroless base images used to reduce container security attack surface?"),
    ("neg_19", "How is BLEU score used to evaluate machine translation quality?"),
    ("neg_20", "Configure a token bucket rate limiter allowing 500 requests per second."),
]

THRESHOLDS = [0.75, 0.80, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96]


async def evaluate_config(
    embedder: FastEmbedProvider,
    threshold: float,
    numeric_guard: bool,
) -> dict[str, float | bool]:
    cache = FAISSSemanticCache(
        embedder=embedder,
        similarity_threshold=threshold,
        numeric_guard=numeric_guard,
        enabled=True,
    )
    for seed_id, prompt in SEED_PROMPTS:
        req = ChatCompletionRequest(messages=[ChatMessage(role="user", content=prompt)])
        await cache.set(req, {"seed_id": seed_id})

    tp = fp = fn = tn = 0
    latencies_ms: list[float] = []

    for expected_id, prompt in POSITIVE_PARAPHRASES:
        req = ChatCompletionRequest(messages=[ChatMessage(role="user", content=prompt)])
        t0 = time.perf_counter()
        res = await cache.get(req)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.hit and res.payload and res.payload.get("seed_id") == expected_id:
            tp += 1
        elif res.hit:
            fp += 1
            fn += 1
        else:
            fn += 1

    for _, prompt in ADVERSARIAL_NEGATIVES:
        req = ChatCompletionRequest(messages=[ChatMessage(role="user", content=prompt)])
        t0 = time.perf_counter()
        res = await cache.get(req)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.hit:
            fp += 1
        else:
            tn += 1

    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp) if (tp + fp) > 0 else 1.0
    fpr = fp / max(1, fp + tn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "threshold": threshold,
        "numeric_guard": numeric_guard,
        "true_hit_rate": round(recall * 100.0, 1),
        "false_hit_rate": round(fpr * 100.0, 1),
        "precision": round(precision * 100.0, 1),
        "f1": round(f1 * 100.0, 1),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }


async def main() -> None:
    print("Loading ONNX embedding model (BAAI/bge-small-en-v1.5)...")
    embedder = FastEmbedProvider("BAAI/bge-small-en-v1.5")
    _ = embedder.embed("warmup")

    results: list[dict[str, float | bool]] = []
    for guard in (False, True):
        print(f"\n=== Threshold Sweep (numeric_guard={guard}) ===")
        print(
            f"{'Thresh':>6} | {'True Hit %':>10} | {'False Hit %':>11} | "
            f"{'Precision %':>11} | {'F1 %':>6} | {'p50 ms':>7} | {'p95 ms':>7}"
        )
        print("-" * 74)
        for thresh in THRESHOLDS:
            row = await evaluate_config(embedder, threshold=thresh, numeric_guard=guard)
            results.append(row)
            print(
                f"{row['threshold']:6.2f} | {row['true_hit_rate']:9.1f}% | "
                f"{row['false_hit_rate']:10.1f}% | {row['precision']:10.1f}% | "
                f"{row['f1']:5.1f}% | {row['p50_ms']:7.2f} | {row['p95_ms']:7.2f}"
            )

    out_path = Path("benchmarks/results/semantic_cache_sweep.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
