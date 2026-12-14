"""Locust high-concurrency load test for the Adaptive LLM Serving & Routing Gateway.

Simulates realistic production traffic distribution:
  - 40% repeated / exact-cacheable queries (Tier 1 Redis/LRU fast path)
  - 30% semantic paraphrases (Tier 2 FAISS HNSW fast path)
  - 20% novel simple/specialist queries
  - 10% complex frontier architecture/reasoning queries

Usage (headless 30s load test at 20 concurrent users):
    locust -f benchmarks/locustfile.py --headless -u 20 -r 5 -t 30s --host http://localhost:8000
"""

from __future__ import annotations

import random

from locust import HttpUser, between, task

EXACT_POOL = [
    "What is PagedAttention in 2 sentences?",
    "Define KV cache in transformer decoding.",
    "What does HTTP 429 Too Many Requests mean?",
    "What port does Redis listen on by default?",
]

PARAPHRASE_POOL = [
    "Explain PagedAttention briefly in two sentences.",
    "Explain what transformer KV caching does during decoding.",
    "Explain HTTP 429 Too Many Requests status code.",
    "Which default TCP port does Redis use?",
]

SPECIALIST_POOL = [
    "Convert 80 degrees Fahrenheit to Celsius.",
    "What is the time complexity of binary search?",
    "Write a one-line SQL query to count rows in orders.",
    "How do I list running Docker containers?",
]

FRONTIER_POOL = [
    (
        "In 3 concise bullets, analyze distributed system trade-offs of KV-cache prefix "
        "sharing vs disaggregated prefill/decode serving under bursty traffic."
    ),
    (
        "Compare Raft and Paxos consensus protocols across leader election latency "
        "and split-brain mitigation in 3 bullets."
    ),
]


class GatewayLoadUser(HttpUser):
    wait_time = between(0.05, 0.25)

    def _post_completion(self, prompt: str, name: str, max_tokens: int = 128) -> None:
        payload = {
            "model": "auto",
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            name=name,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:160]}")

    @task(4)
    def exact_cache_traffic(self) -> None:
        self._post_completion(random.choice(EXACT_POOL), name="/v1/chat [exact_pool]")

    @task(3)
    def semantic_cache_traffic(self) -> None:
        self._post_completion(random.choice(PARAPHRASE_POOL), name="/v1/chat [semantic_pool]")

    @task(2)
    def specialist_traffic(self) -> None:
        self._post_completion(random.choice(SPECIALIST_POOL), name="/v1/chat [specialist]")

    @task(1)
    def frontier_traffic(self) -> None:
        self._post_completion(
            random.choice(FRONTIER_POOL), name="/v1/chat [frontier]", max_tokens=200
        )

    @task(1)
    def scrape_stats(self) -> None:
        self.client.get("/v1/stats", name="/v1/stats")
