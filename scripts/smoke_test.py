"""Quick live smoke test against a running gateway instance (http://localhost:8000).

Usage:
    1. Set GEMINI_API_KEY in .env
    2. Start server: uvicorn gateway.main:app --port 8000
    3. Run: python scripts/smoke_test.py
"""

from __future__ import annotations

import json

import httpx

BASE_URL = "http://localhost:8000"


def _post_or_exit(client: httpx.Client, path: str, payload: dict) -> httpx.Response:
    resp = client.post(path, json=payload)
    if resp.is_error:
        print(f"HTTP {resp.status_code} Error: {resp.text}")
        raise SystemExit(1)
    return resp


def main() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=120.0) as client:
        print("=== 1. Health Check ===")
        print(json.dumps(client.get("/health").json(), indent=2))

        print("\n=== 2. Simple Query (Expected: specialist / Gemini Flash) ===")
        simple_req = {
            "model": "auto",
            "messages": [{"role": "user", "content": "What is PagedAttention in 2 sentences?"}],
        }
        r1 = _post_or_exit(client, "/v1/chat/completions", simple_req)
        print("Headers:", {k: v for k, v in r1.headers.items() if k.startswith("x-gateway")})
        print("Metadata:", json.dumps(r1.json()["gateway_metadata"], indent=2))
        print("Reply:", r1.json()["choices"][0]["message"]["content"])

        print("\n=== 3. Repeat Simple Query (Expected: exact cache HIT, $0 cost) ===")
        r2 = _post_or_exit(client, "/v1/chat/completions", simple_req)
        print("Metadata:", json.dumps(r2.json()["gateway_metadata"], indent=2))

        print("\n=== 3b. Semantic Paraphrase Query (Expected: FAISS semantic HIT, $0 cost) ===")
        paraphrase_req = {
            "model": "auto",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain PagedAttention briefly in two sentences.",
                }
            ],
        }
        r2b = _post_or_exit(client, "/v1/chat/completions", paraphrase_req)
        print("Headers:", {k: v for k, v in r2b.headers.items() if k.startswith("x-gateway")})
        print("Metadata:", json.dumps(r2b.json()["gateway_metadata"], indent=2))

        print("\n=== 4. Complex Architecture Query (Expected: frontier / Gemini Pro) ===")
        complex_req = {
            "model": "auto",
            "max_tokens": 400,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "In 4 concise bullets, analyze the distributed system trade-offs of "
                        "KV-cache prefix sharing vs disaggregated prefill/decode serving and "
                        "how TTFT and TPOT shift under bursty traffic."
                    ),
                }
            ],
        }
        r3 = _post_or_exit(client, "/v1/chat/completions", complex_req)
        print("Metadata:", json.dumps(r3.json()["gateway_metadata"], indent=2))

        print("\n=== 5. Gateway Aggregate Stats (/v1/stats) ===")
        print(json.dumps(client.get("/v1/stats").json(), indent=2))


if __name__ == "__main__":
    main()
