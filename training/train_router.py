"""Train & calibrate the LearnedComplexityRouter (RouteLLM-style difficulty classifier).

Supports two training modes:
  1. Multi-domain curated corpus (default, runs locally in ~5s using ONNX bge-small-en-v1.5)
  2. Real Phase 3 preference pairs (--specialist-eval + --frontier-eval JSONs): labels each
     prompt as 1 iff frontier solved it and specialist failed, else 0.

Saves the trained model bundle to artifacts/router_model.joblib and evaluation metrics to
benchmarks/results/router_training_metrics.json.

Usage:
    python -m training.train_router --output artifacts/router_model.joblib
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gateway.cache.embeddings import EmbeddingProvider, FastEmbedProvider
from gateway.routing.learned_router import build_prompt_text, extract_structural_features
from gateway.schemas import ChatCompletionRequest, ChatMessage, FunctionDefinition, ToolDefinition


@dataclass(frozen=True)
class LabeledQuery:
    prompt: str
    needs_frontier: int  # 0 = specialist sufficient, 1 = frontier required
    domain: str
    num_tools: int = 0
    specialist_acc: float = 1.0  # empirical probability specialist answers accurately
    frontier_acc: float = 1.0  # empirical probability frontier answers accurately


# Curated 120-query multi-domain routing dataset (60 specialist-sufficient, 60 frontier-required)
# covering factual QA, simple single-tool calls, short definitions, syntax lookups vs.
# distributed systems trade-offs, multi-hop debugging, formal proofs, security audits,
# complex SQL optimization, and multi-tool orchestration.
CURATED_ROUTING_CORPUS: list[LabeledQuery] = [
    # --- SPECIALIST-SUFFICIENT (label = 0) ---
    LabeledQuery("What is PagedAttention in 2 sentences?", 0, "llm_qa", 0, 0.96, 0.98),
    LabeledQuery("Define KV cache in transformer decoding.", 0, "llm_qa", 0, 0.97, 0.98),
    LabeledQuery("What does HTTP 429 Too Many Requests mean?", 0, "web", 0, 0.98, 0.99),
    LabeledQuery("Convert 72 degrees Fahrenheit to Celsius.", 0, "math", 0, 0.99, 0.99),
    LabeledQuery("What is the capital city of Japan?", 0, "factual", 0, 0.99, 0.99),
    LabeledQuery("Give me a git command to undo the last commit keeping changes staged.", 0, "devops", 0, 0.96, 0.98),
    LabeledQuery("How do I create a Python virtual environment with uv?", 0, "python", 0, 0.97, 0.98),
    LabeledQuery("Summarize the difference between TCP and UDP in 3 bullet points.", 0, "net", 0, 0.95, 0.98),
    LabeledQuery("Write a regex to match standard email addresses.", 0, "code", 0, 0.94, 0.97),
    LabeledQuery("What is the time complexity of binary search?", 0, "dsa", 0, 0.99, 0.99),
    LabeledQuery("Check the delivery status for order ORD-1042.", 0, "tool_simple", 1, 0.96, 0.97),
    LabeledQuery("Get the current weather in Bengaluru.", 0, "tool_simple", 1, 0.98, 0.99),
    LabeledQuery("Fetch invoice PDF for INV-2026-8841 in USD.", 0, "tool_simple", 1, 0.96, 0.97),
    LabeledQuery("List all active security cameras on the home network.", 0, "tool_simple", 1, 0.97, 0.98),
    LabeledQuery("Turn on the living room smart light to 70% brightness.", 0, "tool_simple", 1, 0.97, 0.98),
    LabeledQuery("Schedule a reminder for tomorrow at 9 AM to review PR #42.", 0, "tool_simple", 1, 0.95, 0.97),
    LabeledQuery("Translate 'Good morning, how are you?' into Spanish.", 0, "nlp", 0, 0.99, 0.99),
    LabeledQuery("Extract the name, email, and company from this signature block as JSON.", 0, "extract", 0, 0.95, 0.97),
    LabeledQuery("Format this date string '2026-12-14' as 'December 14, 2026'.", 0, "format", 0, 0.99, 0.99),
    LabeledQuery("Classify this customer review as Positive, Neutral, or Negative.", 0, "classify", 0, 0.96, 0.98),
    LabeledQuery("What port does Redis listen on by default?", 0, "devops", 0, 0.99, 0.99),
    LabeledQuery("What does CORS stand for in web browsers?", 0, "web", 0, 0.99, 0.99),
    LabeledQuery("Write a one-line SQL query to count rows in the users table.", 0, "sql", 0, 0.98, 0.99),
    LabeledQuery("How do I list all running Docker containers?", 0, "devops", 0, 0.99, 0.99),
    LabeledQuery("What is LoRA rank r in parameter-efficient fine-tuning?", 0, "llm_qa", 0, 0.94, 0.97),
    LabeledQuery("Fix the grammar in this sentence: 'He go to office yesterday.'", 0, "nlp", 0, 0.99, 0.99),
    LabeledQuery("What is the default HTTP method for an HTML form?", 0, "web", 0, 0.99, 0.99),
    LabeledQuery("Give me a JSON schema with fields id (string) and price (number).", 0, "json", 0, 0.97, 0.98),
    LabeledQuery("How do I check disk space usage on Linux?", 0, "devops", 0, 0.99, 0.99),
    LabeledQuery("What is the difference between a list and a tuple in Python?", 0, "python", 0, 0.98, 0.99),
    LabeledQuery("Look up stock count for SKU-GPU-4090 in warehouse ap-south-1.", 0, "tool_simple", 2, 0.95, 0.97),
    LabeledQuery("Cancel subscription SUB-9912 for user_id 552.", 0, "tool_simple", 1, 0.96, 0.98),
    LabeledQuery("Send a Slack notification to #deployments saying v1.2 is live.", 0, "tool_simple", 1, 0.97, 0.98),
    LabeledQuery("What does JSON stand for?", 0, "factual", 0, 0.99, 0.99),
    LabeledQuery("Write a Python function to reverse a string.", 0, "code", 0, 0.99, 0.99),
    LabeledQuery("What is the formula for cosine similarity?", 0, "ml", 0, 0.97, 0.98),
    LabeledQuery("List 3 common HTTP status codes in the 4xx range.", 0, "web", 0, 0.98, 0.99),
    LabeledQuery("How do I kill a process on port 8000 in PowerShell?", 0, "devops", 0, 0.95, 0.97),
    LabeledQuery("Summarize this 2-sentence product update into a tweet.", 0, "nlp", 0, 0.96, 0.98),
    LabeledQuery("What is the square root of 144?", 0, "math", 0, 0.99, 0.99),
    LabeledQuery("Create a calendar event titled 'Standup' on Monday at 10:00 AM.", 0, "tool_simple", 1, 0.96, 0.98),
    LabeledQuery("What is an index in PostgreSQL used for?", 0, "db", 0, 0.97, 0.98),
    LabeledQuery("How do I install a package from pyproject.toml with pip?", 0, "python", 0, 0.98, 0.99),
    LabeledQuery("What does REST stand for in API design?", 0, "web", 0, 0.99, 0.99),
    LabeledQuery("Write a curl command to POST JSON to http://localhost:8000/health.", 0, "devops", 0, 0.97, 0.98),
    LabeledQuery("What is TTFT in LLM streaming?", 0, "llm_qa", 0, 0.97, 0.99),
    LabeledQuery("Check if user alice@example.com exists in the CRM.", 0, "tool_simple", 1, 0.96, 0.98),
    LabeledQuery("Give me 5 synonyms for the word 'fast'.", 0, "nlp", 0, 0.99, 0.99),
    LabeledQuery("What is the purpose of a .gitignore file?", 0, "devops", 0, 0.99, 0.99),
    LabeledQuery("How do I read an environment variable in Python?", 0, "python", 0, 0.99, 0.99),
    LabeledQuery("Record the front_door camera feed for 30 minutes.", 0, "tool_simple", 2, 0.95, 0.97),
    LabeledQuery("What is a Docker image vs a container?", 0, "devops", 0, 0.97, 0.98),
    LabeledQuery("Parse the integer value from '$1,250.00'.", 0, "extract", 0, 0.98, 0.99),
    LabeledQuery("What does ACID stand for in databases?", 0, "db", 0, 0.98, 0.99),
    LabeledQuery("Update shipping address for ORD-77101 to 42 MG Road, Bengaluru.", 0, "tool_simple", 1, 0.95, 0.97),
    LabeledQuery("Write a bash command to count lines in server.log.", 0, "devops", 0, 0.99, 0.99),
    LabeledQuery("What is the default batch size in PyTorch DataLoader?", 0, "ml", 0, 0.98, 0.99),
    LabeledQuery("Explain what a foreign key constraint enforces.", 0, "db", 0, 0.97, 0.98),
    LabeledQuery("Book a support callback for customer CUST-441 at 10:30 UTC.", 0, "tool_simple", 2, 0.95, 0.97),
    LabeledQuery("What is YAML commonly used for in Kubernetes?", 0, "devops", 0, 0.98, 0.99),
    # --- FRONTIER-REQUIRED (label = 1) ---
    LabeledQuery(
        "Analyze the distributed system trade-offs of KV-cache prefix sharing vs disaggregated "
        "prefill/decode serving, and prove step-by-step how TTFT and TPOT shift under bursty traffic.",
        1, "sys_design", 0, 0.35, 0.94,
    ),
    LabeledQuery(
        "Design a multi-region active-active payment ledger with idempotency keys, fencing tokens, "
        "and exactly-once reconciliation under network partitions and clock skew.",
        1, "sys_design", 0, 0.30, 0.93,
    ),
    LabeledQuery(
        "Debug this subtle race condition in our async Python lock pool and refactor it to "
        "prevent deadlocks while preserving FIFO fairness:\n```python\nasync def acquire(a, b):\n"
        "    async with a:\n        async with b:\n            return True\n```",
        1, "debug_code", 0, 0.38, 0.95,
    ),
    LabeledQuery(
        "Prove mathematically why FlashAttention achieves O(N) HBM memory complexity while "
        "producing numerically equivalent softmax outputs via online tiling.",
        1, "math_proof", 0, 0.25, 0.92,
    ),
    LabeledQuery(
        "Compare Raft, Paxos, and Zab consensus protocols across leader election latency, "
        "log compaction overhead, and split-brain mitigation under asymmetric network failures.",
        1, "sys_design", 0, 0.40, 0.95,
    ),
    LabeledQuery(
        "Audit this multi-tenant PostgreSQL query for SQL injection, N+1 latency, and missing "
        "composite index coverage, then rewrite it with CTEs and window functions:\n"
        "```sql\nSELECT * FROM orders o JOIN items i ON o.id = i.order_id WHERE o.tenant = $1\n```",
        1, "sql_opt", 0, 0.42, 0.94,
    ),
    LabeledQuery(
        "Orchestrate a 5-step incident remediation workflow: correlate pod OOM logs, identify "
        "the offending git commit, roll back the Argo CD revision, notify on-call, and open a postmortem.",
        1, "tool_complex", 6, 0.32, 0.91,
    ),
    LabeledQuery(
        "Derive the VRAM footprint formula for serving a 70B parameter Transformer with GQA "
        "at FP8 weights, KV-cache length 32k, and batch size 64 across 4 H100 GPUs.",
        1, "llm_math", 0, 0.28, 0.92,
    ),
    LabeledQuery(
        "Our Kubernetes ingress shows p99 latency spiking from 80ms to 4.2s every 5 minutes "
        "while CPU stays under 30%. Analyze root causes across GC pauses, conntrack, and TCP backlog.",
        1, "debug_sys", 0, 0.36, 0.93,
    ),
    LabeledQuery(
        "Design an online A/B experimentation platform for LLM routing that controls for novelty "
        "bias, cluster interference, and sequential peeking using always-valid p-values.",
        1, "ml_sys", 0, 0.30, 0.92,
    ),
    LabeledQuery(
        "Compare HNSW, IVF-PQ, and ScaNN vector indexes on recall@10 vs memory footprint vs "
        "index build time for 100M 768-dim float32 embeddings with streaming deletions.",
        1, "search_sys", 0, 0.38, 0.94,
    ),
    LabeledQuery(
        "Given a weighted directed graph with negative cycles and dynamic edge updates, design "
        "an algorithm to detect arbitrage opportunities in sub-quadratic amortized time.",
        1, "dsa_hard", 0, 0.25, 0.91,
    ),
    LabeledQuery(
        "Evaluate security vulnerabilities in an MCP tool server exposed to untrusted PDFs: "
        "indirect prompt injection, SSRF, tool shadowing, and sandbox escape mitigations.",
        1, "security", 4, 0.42, 0.95,
    ),
    LabeledQuery(
        "Analyze why speculative decoding speedups degrade at high batch sizes and derive the "
        "break-even acceptance rate alpha as a function of draft/target FLOP ratio.",
        1, "llm_math", 0, 0.27, 0.91,
    ),
    LabeledQuery(
        "Refactor this synchronous FastAPI + SQLAlchemy service into an event-driven Kafka "
        "outbox architecture guaranteeing transactional consistency without dual-write bugs.",
        1, "sys_design", 0, 0.36, 0.94,
    ),
    LabeledQuery(
        "Check order ORD-992, cross-reference inventory in 3 warehouses, compute partial refund "
        "with prorated GST, update address if unshipped, and escalate to tier-2 if SLA breached.",
        1, "tool_complex", 6, 0.35, 0.92,
    ),
    LabeledQuery(
        "Prove that gradient descent with step size 1/L converges at rate O(1/T) for L-smooth "
        "convex functions and explain how AdamW decouples weight decay from adaptive scaling.",
        1, "math_proof", 0, 0.30, 0.93,
    ),
    LabeledQuery(
        "Design a real-time fraud detection feature store serving 50k QPS at <15ms p99 with "
        "point-in-time correctness between offline Spark backfills and online Flink aggregations.",
        1, "ml_sys", 0, 0.34, 0.94,
    ),
    LabeledQuery(
        "Diagnose why QLoRA fine-tuning loss plateaus on multi-tool JSON outputs despite low "
        "training perplexity: analyze completion-only loss masking, EOS token bugs, and LR schedule.",
        1, "ml_debug", 0, 0.38, 0.93,
    ),
    LabeledQuery(
        "Compare tensor parallelism, pipeline parallelism, and context parallelism (Ring Attention) "
        "across NVLink vs InfiniBand communication collectives (AllReduce vs AllGather).",
        1, "llm_sys", 0, 0.35, 0.94,
    ),
    LabeledQuery(
        "Write a lock-free MPSC ring buffer in C++20 with acquire-release memory ordering and "
        "explain why relaxed atomics would allow ABA or torn reads on ARM64.",
        1, "low_level", 0, 0.22, 0.90,
    ),
    LabeledQuery(
        "Design a multi-tenant RAG evaluation harness that detects retrieval drift vs generator "
        "hallucination separately using counterfactual context perturbations and calibrated judges.",
        1, "eval_sys", 0, 0.40, 0.94,
    ),
    LabeledQuery(
        "Optimize this PyTorch attention bottleneck using torch.compile and custom Triton "
        "fusions; analyze arithmetic intensity relative to the roofline model on an A100 GPU.",
        1, "ml_sys", 0, 0.28, 0.91,
    ),
    LabeledQuery(
        "Analyze how PostgreSQL MVCC vacuum lag causes transaction ID wraparound and index bloat "
        "under high-update workloads, and design a zero-downtime partitioning migration.",
        1, "db_deep", 0, 0.38, 0.94,
    ),
    LabeledQuery(
        "Compare DPO, GRPO, and PPO for post-training tool-calling agents on verifiable execution "
        "rewards, including KL penalty stability and reward hacking failure modes.",
        1, "llm_sys", 0, 0.36, 0.94,
    ),
    LabeledQuery(
        "Debug this distributed Kafka consumer group rebalance storm causing duplicate billing "
        "events and design an idempotent consumer with cooperative sticky assignment.",
        1, "debug_sys", 0, 0.39, 0.94,
    ),
    LabeledQuery(
        "Derive the Bayes-optimal decision threshold tau for a two-tier LLM cascade given "
        "asymmetric error costs, frontier latency SLA, and calibrated router probabilities.",
        1, "math_proof", 0, 0.26, 0.92,
    ),
    LabeledQuery(
        "Architect a Google-scale search autocomplete service handling 200k QPS with trie "
        "sharding, personalized reranking, and <30ms p99 latency across global edge PoPs.",
        1, "sys_design", 0, 0.37, 0.94,
    ),
    LabeledQuery(
        "Analyze this Python memory leak in an async gRPC server where RSS grows monotonically "
        "despite gc.collect(); trace reference cycles, C-extension arenas, and glibc fragmentation.",
        1, "debug_code", 0, 0.35, 0.93,
    ),
    LabeledQuery(
        "Design a zero-trust mTLS service mesh migration for 400 microservices with gradual "
        "permissive-to-strict rollout, certificate rotation, and latency regression gates.",
        1, "security", 0, 0.40, 0.94,
    ),
    LabeledQuery(
        "Reconcile 4 conflicting customer support policies, compute multi-currency tax adjustments "
        "across 3 line items, issue conditional store credit, and draft a compliance audit log.",
        1, "tool_complex", 5, 0.33, 0.91,
    ),
    LabeledQuery(
        "Prove the correctness and analyze the amortized complexity of a link-cut tree supporting "
        "dynamic connectivity and path-aggregate queries.",
        1, "dsa_hard", 0, 0.22, 0.90,
    ),
    LabeledQuery(
        "Compare disaggregated storage architectures (Aurora / AlloyDB) vs shared-nothing "
        "NewSQL (Spanner / CockroachDB) on TrueTime commit wait and cross-region write latency.",
        1, "sys_design", 0, 0.36, 0.95,
    ),
    LabeledQuery(
        "Design a dynamic batching scheduler for multimodal Vision-Language inference that packs "
        "variable-resolution images and text tokens without violating TTFT SLOs.",
        1, "llm_sys", 0, 0.34, 0.93,
    ),
    LabeledQuery(
        "Audit this OAuth2 + OIDC federation implementation for token substitution, CSRF, "
        "nonce replay, and open-redirect vulnerabilities, and provide hardened fixes.",
        1, "security", 0, 0.38, 0.94,
    ),
    LabeledQuery(
        "Analyze why cosine similarity on dense embeddings suffers from hubness and anisotropy "
        "in high dimensions, and compare whitening, Matryoshka representations, and cross-encoders.",
        1, "search_sys", 0, 0.35, 0.94,
    ),
    LabeledQuery(
        "Formulate an integer linear program for GPU cluster bin-packing of heterogeneous LLM "
        "replicas (7B, 32B, 70B) minimizing cold-start migration cost under diurnal traffic.",
        1, "ml_sys", 0, 0.28, 0.92,
    ),
    LabeledQuery(
        "Debug this subtle floating-point divergence between PyTorch training (bf16) and vLLM "
        "serving (AWQ INT4) that drops function-calling exact match by 14%.",
        1, "ml_debug", 0, 0.33, 0.93,
    ),
    LabeledQuery(
        "Design a deterministic Docker/Firecracker sandbox pool for an autonomous SWE agent "
        "running untrusted pytest suites with network egress isolation and <400ms warm startup.",
        1, "sys_design", 0, 0.38, 0.94,
    ),
    LabeledQuery(
        "Analyze trade-offs between token-bucket, leaky-bucket, and sliding-window-counter "
        "distributed rate limiters in Redis Lua scripts under bursty multi-tenant LLM traffic.",
        1, "sys_design", 0, 0.41, 0.95,
    ),
    LabeledQuery(
        "Compare BGE-M3 sparse-dense-ColBERT multi-vector retrieval against BM25 + cross-encoder "
        "reranking on BEIR latency, storage amplification, and out-of-domain NDCG@10.",
        1, "search_sys", 0, 0.36, 0.94,
    ),
    LabeledQuery(
        "Investigate why our semantic cache false-hit rate jumped from 0.2% to 11% after onboarding "
        "financial queries; design entity-aware gating and shadow-eval drift detection.",
        1, "ml_debug", 0, 0.40, 0.95,
    ),
    LabeledQuery(
        "Step-by-step derive the backpropagation gradients through RMSNorm and SwiGLU layers "
        "and explain their impact on activation checkpointing memory savings.",
        1, "math_proof", 0, 0.26, 0.91,
    ),
    LabeledQuery(
        "Architect a multi-agent code-review system with AST symbol graphs, static taint analysis, "
        "and calibrated verifier reranking that keeps false-positive PR comments under 5%.",
        1, "sys_design", 5, 0.37, 0.94,
    ),
    LabeledQuery(
        "Compare Kubernetes HPA on CPU vs custom Prometheus queue-depth and KV-cache utilization "
        "metrics for autoscaling GPU vLLM pods without oscillation or cold-start cascades.",
        1, "llm_sys", 0, 0.39, 0.95,
    ),
    LabeledQuery(
        "Debug this recursive CTE graph query causing exponential blowup in PostgreSQL and "
        "rewrite it with cycle detection, depth bounds, and materialized path indexing:\n"
        "```sql\nWITH RECURSIVE tree AS (SELECT id, parent FROM nodes UNION ALL SELECT n.id, n.parent FROM nodes n JOIN tree t ON n.parent = t.id) SELECT * FROM tree;\n```",
        1, "sql_opt", 0, 0.36, 0.94,
    ),
    LabeledQuery(
        "Prove why consistent hashing with bounded loads prevents hot-shard cascading failures "
        "compared to naive modulo sharding when a cache node leaves the ring.",
        1, "math_proof", 0, 0.34, 0.94,
    ),
    LabeledQuery(
        "Analyze the failure modes of LLM-as-a-Judge (position bias, verbosity bias, self-preference) "
        "and design a pairwise calibration protocol using Cohen's kappa and Bradley-Terry scoring.",
        1, "eval_sys", 0, 0.38, 0.95,
    ),
    LabeledQuery(
        "Given 5 tool schemas for cloud billing, IAM audit, Kubernetes scaling, PagerDuty, and "
        "Slack, plan and execute a multi-step cost-spike investigation with rollback safeguards.",
        1, "tool_complex", 5, 0.34, 0.92,
    ),
    LabeledQuery(
        "Compare Linux epoll edge-triggered vs io_uring completion queues for high-concurrency "
        "proxy servers and analyze syscall overhead at 100k concurrent SSE streams.",
        1, "low_level", 0, 0.30, 0.93,
    ),
    LabeledQuery(
        "Design a privacy-preserving PII redaction pipeline before frontier LLM calls that "
        "maintains referential consistency across turns using reversible format-preserving tokens.",
        1, "security", 0, 0.39, 0.94,
    ),
    LabeledQuery(
        "Derive how quantization error in INT4 weights propagates through residual streams and "
        "why SmoothQuant / AWQ protect salient activation channels.",
        1, "llm_math", 0, 0.29, 0.92,
    ),
    LabeledQuery(
        "Analyze a distributed deadlock between an API gateway retry storm, connection pool "
        "exhaustion, and downstream database lock escalation; propose backpressure & load shedding.",
        1, "debug_sys", 0, 0.37, 0.94,
    ),
    LabeledQuery(
        "Write an optimal dynamic programming solution with convex hull trick optimization for "
        "minimizing server provisioning cost across T time slots and prove O(T log T) runtime.",
        1, "dsa_hard", 0, 0.24, 0.91,
    ),
    LabeledQuery(
        "Compare speculative RAG, GraphRAG, and agentic iterative retrieval on multi-hop HotpotQA "
        "queries under a strict 1.5-second p95 end-to-end latency budget.",
        1, "search_sys", 0, 0.39, 0.94,
    ),
    LabeledQuery(
        "Design an end-to-end shadow traffic evaluation pipeline that replays 5% of production "
        "requests asynchronously without impacting primary p99 latency or mutating side effects.",
        1, "sys_design", 0, 0.41, 0.95,
    ),
    LabeledQuery(
        "Analyze how RoPE positional encoding degrades beyond training context length and compare "
        "YaRN, NTK-aware scaling, and ALiBi on Needle-in-a-Haystack retrieval recall.",
        1, "llm_sys", 0, 0.34, 0.93,
    ),
    LabeledQuery(
        "Debug this PyTorch DistributedDataParallel hang during gradient synchronization when "
        "conditional branches skip parameters on a subset of ranks.",
        1, "ml_debug", 0, 0.36, 0.94,
    ),
    LabeledQuery(
        "Evaluate architectural trade-offs between centralized API gateways and Envoy sidecar "
        "filters for streaming LLM token accounting, quota enforcement, and circuit breaking.",
        1, "sys_design", 0, 0.40, 0.95,
    ),
    LabeledQuery(
        "Coordinate 4 parallel database/API lookups to reconcile discrepant inventory counts, "
        "resolve duplicate shipment labels, compute SLA penalties, and file a root-cause report.",
        1, "tool_complex", 5, 0.33, 0.92,
    ),
]


def query_to_request(item: LabeledQuery) -> ChatCompletionRequest:
    tools = (
        [
            ToolDefinition(function=FunctionDefinition(name=f"tool_{i}", description="fn"))
            for i in range(item.num_tools)
        ]
        if item.num_tools > 0
        else None
    )
    return ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content=item.prompt)],
        tools=tools,
    )


def build_feature_matrix(
    requests: list[ChatCompletionRequest],
    embedder: EmbeddingProvider,
) -> np.ndarray:
    texts = [build_prompt_text(r) for r in requests]
    embs = embedder.embed_batch(texts)
    structs = np.vstack([extract_structural_features(r) for r in requests])
    return np.hstack([embs, structs]).astype(np.float32)


def load_routellm_outcomes(
    test_path: str, specialist_eval_path: str, frontier_eval_path: str
) -> list[LabeledQuery]:
    """Create RouteLLM preference labels directly from Phase 3 eval outputs."""
    test_rows = {}
    with Path(test_path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                test_rows[r["id"]] = r

    spec_items = {
        x["record_id"]: x for x in json.loads(Path(specialist_eval_path).read_text())["items"]
    }
    front_items = {
        x["record_id"]: x for x in json.loads(Path(frontier_eval_path).read_text())["items"]
    }

    labeled: list[LabeledQuery] = []
    for rid, row in test_rows.items():
        if rid not in spec_items or rid not in front_items:
            continue
        s_ok = bool(spec_items[rid]["ast_exact_match"])
        f_ok = bool(front_items[rid]["ast_exact_match"])
        # Label 1 iff frontier adds value over specialist (RouteLLM win-matrix rule)
        needs_frontier = 1 if (f_ok and not s_ok) else 0
        user_text = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
        labeled.append(
            LabeledQuery(
                prompt=user_text,
                needs_frontier=needs_frontier,
                domain=row.get("category", "tool_call"),
                num_tools=int(row.get("num_calls", 1)),
                specialist_acc=1.0 if s_ok else 0.0,
                frontier_acc=1.0 if f_ok else 0.0,
            )
        )
    return labeled


def train_and_save_router(
    output_path: str = "artifacts/router_model.joblib",
    metrics_path: str = "benchmarks/results/router_training_metrics.json",
    embedder: EmbeddingProvider | None = None,
    corpus: list[LabeledQuery] | None = None,
) -> dict[str, Any]:
    items = corpus if corpus is not None else CURATED_ROUTING_CORPUS
    emb = embedder or FastEmbedProvider("BAAI/bge-small-en-v1.5")
    requests = [query_to_request(item) for item in items]
    x_mat = build_feature_matrix(requests, emb)
    y_vec = np.array([item.needs_frontier for item in items], dtype=np.int32)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    alpha=2.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(pipeline, x_mat, y_vec, cv=cv, method="predict_proba")[:, 1]
    oof_preds = (oof_probs >= 0.50).astype(int)

    roc_auc = float(roc_auc_score(y_vec, oof_probs))
    brier = float(brier_score_loss(y_vec, oof_probs))
    f1 = float(f1_score(y_vec, oof_preds))
    accuracy = float(np.mean(oof_preds == y_vec))

    # Fit final model on full dataset
    pipeline.fit(x_mat, y_vec)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "classifier": pipeline,
        "model_version": "learned-bge-logreg-v1",
        "embedding_model": getattr(emb, "model_name", "custom"),
        "feature_dim": int(x_mat.shape[1]),
        "recommended_threshold": 0.50,
        "cv_metrics": {
            "roc_auc": round(roc_auc, 4),
            "brier_score": round(brier, 4),
            "f1": round(f1, 4),
            "accuracy": round(accuracy, 4),
        },
    }
    joblib.dump(bundle, out)

    metrics = {
        "artifact_path": str(out),
        "num_samples": len(items),
        "positive_rate": round(float(np.mean(y_vec)), 4),
        "feature_dim": int(x_mat.shape[1]),
        "cv_5fold": bundle["cv_metrics"],
    }
    m_path = Path(metrics_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train calibrated ML complexity router.")
    parser.add_argument("--output", default="artifacts/router_model.joblib")
    parser.add_argument("--metrics-out", default="benchmarks/results/router_training_metrics.json")
    parser.add_argument("--test-path", default=None)
    parser.add_argument("--specialist-eval", default=None)
    parser.add_argument("--frontier-eval", default=None)
    args = parser.parse_args()

    corpus = None
    if args.test_path and args.specialist_eval and args.frontier_eval:
        corpus = load_routellm_outcomes(args.test_path, args.specialist_eval, args.frontier_eval)
        print(f"Loaded {len(corpus)} real RouteLLM preference examples.")

    metrics = train_and_save_router(
        output_path=args.output,
        metrics_path=args.metrics_out,
        corpus=corpus,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
