r"""Async streaming concurrency & prefix-caching benchmark for OpenAI-compatible vLLM servers.

Sends realistic shared-prefix agent tool-calling workloads (~700-token system prompt + tool
registry) across concurrency levels [1, 4, 8, 16] and measures:
  - p50 / p95 TTFT (Time to First Token, ms)
  - p50 / p95 TPOT (Time Per Output Token, ms/tok)
  - Output Throughput (tokens/sec) & Request Throughput (QPS)

Run twice (vLLM with --no-enable-prefix-caching vs --enable-prefix-caching) to quantify
Automatic Prefix Caching speedups on TTFT under concurrent agent traffic.

Usage:
    python benchmarks/vllm_serving_benchmark.py \
        --base-url http://localhost:8001/v1 \
        --model artifacts/qwen25-3b-toolcall-merged \
        --label prefix_cache_on \
        --concurrencies 1 4 8 16 \
        --num-requests 32
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

SHARED_AGENT_SYSTEM_PROMPT = (
    "You are an enterprise tool-calling AI assistant. Select the exact function(s) from the "
    "registry below and emit valid JSON inside <tool_call></tool_call> tags.\n"
    "<tools>\n"
    + json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "get_order_status",
                    "description": "Retrieve real-time shipment status, carrier tracking, and ETA.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string"},
                            "include_history": {"type": "boolean"},
                        },
                        "required": ["order_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_refund_request",
                    "description": "Initiate a full or partial refund for an eligible order.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string"},
                            "amount_usd": {"type": "number"},
                            "reason": {"type": "string"},
                        },
                        "required": ["order_id", "amount_usd", "reason"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_inventory",
                    "description": "Check warehouse SKU stock count across fulfillment centers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "warehouse_region": {"type": "string"},
                        },
                        "required": ["sku"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "schedule_support_callback",
                    "description": "Schedule a priority phone callback from tier-2 support.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "customer_id": {"type": "string"},
                            "slot_iso": {"type": "string"},
                            "priority": {"type": "string", "enum": ["low", "normal", "high"]},
                        },
                        "required": ["customer_id", "slot_iso"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_shipping_address",
                    "description": "Modify delivery address prior to warehouse dispatch.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string"},
                            "street": {"type": "string"},
                            "city": {"type": "string"},
                            "postal_code": {"type": "string"},
                        },
                        "required": ["order_id", "street", "city", "postal_code"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_invoice_pdf",
                    "description": "Generate a signed URL for a customer GST/VAT invoice.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "invoice_id": {"type": "string"},
                            "currency": {"type": "string"},
                        },
                        "required": ["invoice_id"],
                    },
                },
            },
        ],
        indent=2,
    )
    + "\n</tools>"
)

USER_PROMPTS = [
    "Check the tracking history and ETA for order ORD-90210.",
    "Refund $49.99 on order ORD-88122 because the item arrived damaged.",
    "How many units of SKU-GPU-4090 are left in the ap-south-1 warehouse?",
    "Book a high-priority callback for customer CUST-441 at 2026-12-15T10:30:00Z.",
    "Update shipping address for ORD-77101 to 42 MG Road, Bengaluru, 560001.",
    "Generate the USD invoice PDF for invoice INV-2026-8841.",
    "Check status of ORD-55123 and also fetch its invoice INV-2026-5512 in INR.",
    "Verify stock for SKU-SSD-2TB in us-east-1 and check order ORD-33109.",
]


@dataclass
class RequestMetrics:
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    output_tokens: int
    ok: bool


async def _send_streaming_request(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    model: str,
    user_prompt: str,
    max_tokens: int,
) -> RequestMetrics:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SHARED_AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunk_tokens = 0
    reported_tokens = 0

    try:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                data = json.loads(raw)
                usage = data.get("usage")
                if usage and usage.get("completion_tokens"):
                    reported_tokens = int(usage["completion_tokens"])
                choices = data.get("choices") or []
                if choices and choices[0].get("delta", {}).get("content"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunk_tokens += 1
    except Exception:  # noqa: BLE001
        total_ms = (time.perf_counter() - t0) * 1000.0
        return RequestMetrics(
            ttft_ms=total_ms, tpot_ms=0.0, total_ms=total_ms, output_tokens=0, ok=False
        )

    t_end = time.perf_counter()
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
    out_tokens = reported_tokens or chunk_tokens
    decode_ms = max(0.0, total_ms - ttft_ms)
    tpot_ms = (decode_ms / max(1, out_tokens - 1)) if out_tokens > 1 else 0.0

    return RequestMetrics(
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_ms=total_ms,
        output_tokens=out_tokens,
        ok=True,
    )


async def run_concurrency_level(
    base_url: str,
    model: str,
    api_key: str,
    concurrency: int,
    num_requests: int,
    max_tokens: int,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=180.0) as client:
        # Warmup 2 requests so prefix cache & CUDA graphs are warm before measurement
        for i in range(2):
            await _send_streaming_request(
                client, url, headers, model, USER_PROMPTS[i % len(USER_PROMPTS)], max_tokens
            )

        async def _worker(idx: int) -> RequestMetrics:
            async with sem:
                prompt = f"[req-{idx}] {USER_PROMPTS[idx % len(USER_PROMPTS)]}"
                return await _send_streaming_request(
                    client, url, headers, model, prompt, max_tokens
                )

        wall_start = time.perf_counter()
        results = await asyncio.gather(*(_worker(i) for i in range(num_requests)))
        wall_sec = time.perf_counter() - wall_start

    ok_res = [r for r in results if r.ok]
    ttfts = [r.ttft_ms for r in ok_res] or [0.0]
    tpots = [r.tpot_ms for r in ok_res if r.tpot_ms > 0] or [0.0]
    total_out_tokens = sum(r.output_tokens for r in ok_res)

    return {
        "concurrency": concurrency,
        "requests": num_requests,
        "succeeded": len(ok_res),
        "wall_time_sec": round(wall_sec, 2),
        "qps": round(len(ok_res) / max(1e-6, wall_sec), 2),
        "output_tokens_per_sec": round(total_out_tokens / max(1e-6, wall_sec), 2),
        "p50_ttft_ms": round(float(np.percentile(ttfts, 50)), 2),
        "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2),
        "p50_tpot_ms": round(float(np.percentile(tpots, 50)), 2),
        "p95_tpot_ms": round(float(np.percentile(tpots, 95)), 2),
    }


async def main_async(args: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    print(f"\n=== vLLM Serving Benchmark [{args.label}] ({args.model}) ===")
    print(
        f"{'Conc':>4} | {'QPS':>6} | {'Tok/s':>8} | {'p50 TTFT':>9} | "
        f"{'p95 TTFT':>9} | {'p50 TPOT':>9} | {'p95 TPOT':>9}"
    )
    print("-" * 74)
    for conc in args.concurrencies:
        metrics = await run_concurrency_level(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            concurrency=conc,
            num_requests=args.num_requests,
            max_tokens=args.max_tokens,
        )
        metrics["label"] = args.label
        metrics["model"] = args.model
        rows.append(metrics)
        print(
            f"{conc:4d} | {metrics['qps']:6.2f} | {metrics['output_tokens_per_sec']:8.1f} | "
            f"{metrics['p50_ttft_ms']:7.1f}ms | {metrics['p95_ttft_ms']:7.1f}ms | "
            f"{metrics['p50_tpot_ms']:7.1f}ms | {metrics['p95_tpot_ms']:7.1f}ms"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
    existing = [r for r in existing if r.get("label") != args.label] + rows
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nSaved vLLM benchmark results to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM TTFT, TPOT, and throughput.")
    parser.add_argument("--base-url", default="http://localhost:8001/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--label", default="prefix_cache_on")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--output", default="benchmarks/results/vllm_benchmark.json")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
