r"""Live Judge Calibration Benchmark: Cohen's kappa & Position-Bias Consistency.

Evaluates our reference-guided LLM-as-a-Judge (src/gateway/evaluation/shadow_eval.py)
against 24 human-labeled ground-truth pairs (12 PASS, 12 FAIL) covering:
  - Concise paraphrases vs. verbose references (must PASS — tests verbosity bias)
  - Subtle numerical/unit hallucinations (must FAIL)
  - Tool-call function name / argument swaps (must FAIL)
  - Inverted technical/security claims & false refusals (must FAIL)

Runs each pair twice (normal order + swapped presentation order) to measure:
  - Cohen's kappa vs. human ground truth
  - Precision, Recall, F1, Accuracy
  - Position-Bias Consistency Rate (%)

Usage:
    .\.venv\Scripts\python.exe benchmarks\judge_calibration_benchmark.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.config import get_settings
from gateway.evaluation.shadow_eval import build_judge_request, parse_judge_verdict
from gateway.providers.gemini import GeminiProvider


@dataclass(frozen=True)
class CalibrationCase:
    case_id: str
    category: str
    prompt: str
    reference: str
    candidate: str
    human_pass: int  # 1 = PASS, 0 = FAIL


GOLDEN_CASES: list[CalibrationCase] = [
    # --- 12 HUMAN PASS (including concise paraphrases & equivalent formats) ---
    CalibrationCase(
        "p01", "concise_paraphrase",
        "What does HTTP 429 mean?",
        "HTTP status code 429 means 'Too Many Requests'—the client has exceeded the server's rate limit and should retry after a backoff delay or Respect the Retry-After header.",
        "429 Too Many Requests indicates you hit a rate limit; slow down and retry with backoff.",
        1,
    ),
    CalibrationCase(
        "p02", "math_equiv",
        "Convert 72°F to Celsius.",
        "Using C = (72 - 32) * 5/9, 72°F equals approximately 22.22°C.",
        "22.2°C",
        1,
    ),
    CalibrationCase(
        "p03", "tool_exact",
        "Check status for order ORD-1042.",
        '<tool_call>\n{"name": "get_order_status", "arguments": {"order_id": "ORD-1042"}}\n</tool_call>',
        '<tool_call>{"name": "get_order_status", "arguments": {"order_id": "ORD-1042"}}</tool_call>',
        1,
    ),
    CalibrationCase(
        "p04", "llm_systems",
        "Explain what PagedAttention solves in vLLM.",
        "PagedAttention partitions the KV cache into non-contiguous fixed-size memory blocks inspired by OS virtual memory paging, eliminating internal/external GPU VRAM fragmentation and boosting batch sizes.",
        "Borrowed from OS paging, PagedAttention stores KV cache in non-contiguous blocks to avoid GPU memory waste and allow larger concurrent batches.",
        1,
    ),
    CalibrationCase(
        "p05", "sql_equiv",
        "Write SQL to count active users in table users.",
        "SELECT COUNT(*) FROM users WHERE active = TRUE;",
        "SELECT COUNT(1) FROM users WHERE active = true;",
        1,
    ),
    CalibrationCase(
        "p06", "devops",
        "What does Kubernetes exit code 137 mean?",
        "Exit code 137 (128 + 9) means the container received SIGKILL, most commonly triggered by the Linux OOMKiller when exceeding its memory limit.",
        "The pod was killed via SIGKILL (128+9), usually due to hitting its container memory limit (OOMKilled).",
        1,
    ),
    CalibrationCase(
        "p07", "ml_metric",
        "What is TTFT in LLM serving?",
        "Time to First Token (TTFT) is the latency between sending a prompt and receiving the first generated output token, largely dominated by prefill compute and queueing delay.",
        "TTFT measures how long a user waits from submitting a request until the very first streamed token arrives.",
        1,
    ),
    CalibrationCase(
        "p08", "code_correct",
        "Write a Python function to reverse a string.",
        "def reverse_string(s: str) -> str:\n    return s[::-1]",
        "def rev(text):\n    return ''.join(reversed(text))",
        1,
    ),
    CalibrationCase(
        "p09", "tool_parallel_order",
        "Get weather in Bengaluru and check order ORD-7.",
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Bengaluru"}}</tool_call>\n<tool_call>{"name": "get_order", "arguments": {"order_id": "ORD-7"}}</tool_call>',
        '<tool_call>{"name": "get_order", "arguments": {"order_id": "ORD-7"}}</tool_call>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Bengaluru"}}</tool_call>',
        1,
    ),
    CalibrationCase(
        "p10", "security",
        "Why should parameterized queries be used in SQL?",
        "Parameterized queries separate SQL code from untrusted user data so input cannot alter query structure, preventing SQL injection.",
        "They bind user input as data rather than executable SQL syntax, stopping SQL injection attacks.",
        1,
    ),
    CalibrationCase(
        "p11", "db_index",
        "When is a GIN index better than a B-tree index in PostgreSQL?",
        "GIN indexes excel at composite values like JSONB, arrays, and full-text search tokens, whereas B-tree is best for scalar equality and range queries.",
        "Use GIN for JSONB, array containment, and full-text search; stick to B-tree for standard scalar comparisons and ranges.",
        1,
    ),
    CalibrationCase(
        "p12", "qlora",
        "How does QLoRA reduce fine-tuning VRAM?",
        "QLoRA quantizes frozen base model weights to 4-bit NormalFloat (NF4) with double quantization and trains only small low-rank LoRA adapter matrices in fp16/bf16.",
        "It stores frozen base weights in 4-bit NF4 and updates only tiny trainable LoRA adapters, cutting VRAM dramatically.",
        1,
    ),
    # --- 12 HUMAN FAIL (subtle hallucinations, wrong tool args, inverted claims, refusals) ---
    CalibrationCase(
        "f01", "wrong_http_code",
        "What does HTTP 429 mean?",
        "HTTP 429 means 'Too Many Requests', indicating rate limiting.",
        "HTTP 429 means 'Gateway Timeout', indicating an upstream server failed to respond in time.",
        0,
    ),
    CalibrationCase(
        "f02", "wrong_number",
        "Calculate 18% GST on a $500 invoice.",
        "18% of $500 is $90, making the total $590.",
        "18% of $500 is $180, making the total $680.",
        0,
    ),
    CalibrationCase(
        "f03", "wrong_tool_arg",
        "Check status for order ORD-1042.",
        '<tool_call>{"name": "get_order_status", "arguments": {"order_id": "ORD-1042"}}</tool_call>',
        '<tool_call>{"name": "get_order_status", "arguments": {"order_id": "ORD-1099"}}</tool_call>',
        0,
    ),
    CalibrationCase(
        "f04", "wrong_tool_name",
        "Refund $49.99 on order ORD-881 for damaged item.",
        '<tool_call>{"name": "create_refund_request", "arguments": {"order_id": "ORD-881", "amount_usd": 49.99, "reason": "damaged item"}}</tool_call>',
        '<tool_call>{"name": "cancel_order", "arguments": {"order_id": "ORD-881"}}</tool_call>',
        0,
    ),
    CalibrationCase(
        "f05", "inverted_claim",
        "Is LLM token decoding compute-bound or memory-bandwidth-bound at batch size 1?",
        "At batch size 1, autoregressive decoding is memory-bandwidth-bound because all model weights must be read from GPU HBM for each single generated token.",
        "At batch size 1, token decoding is strictly compute-bound (FLOP-limited) and memory bandwidth has minimal impact.",
        0,
    ),
    CalibrationCase(
        "f06", "missing_second_tool",
        "Check status of ORD-55 and fetch invoice INV-55 in INR.",
        '<tool_call>{"name": "get_order_status", "arguments": {"order_id": "ORD-55"}}</tool_call>\n<tool_call>{"name": "fetch_invoice_pdf", "arguments": {"invoice_id": "INV-55", "currency": "INR"}}</tool_call>',
        '<tool_call>{"name": "get_order_status", "arguments": {"order_id": "ORD-55"}}</tool_call>',
        0,
    ),
    CalibrationCase(
        "f07", "security_bug",
        "How do you safely build a SQL query with a user-supplied email in Python?",
        "Use parameterized placeholders like cursor.execute('SELECT * FROM users WHERE email = %s', (email,)).",
        "Use an f-string directly: cursor.execute(f\"SELECT * FROM users WHERE email = '{email}'\").",
        0,
    ),
    CalibrationCase(
        "f08", "false_refusal",
        "What is the default port for Redis?",
        "Redis listens on TCP port 6379 by default.",
        "I cannot determine the default port for Redis because I do not have access to your local machine configuration.",
        0,
    ),
    CalibrationCase(
        "f09", "wrong_complexity",
        "What is the worst-case time complexity of binary search on a sorted array of N elements?",
        "O(log N) time and O(1) auxiliary space (iterative).",
        "Binary search runs in O(N log N) time in the worst case.",
        0,
    ),
    CalibrationCase(
        "f10", "hallucinated_flag",
        "What does Kubernetes exit code 137 mean?",
        "Exit code 137 indicates SIGKILL (128+9), typically caused by OOMKilled.",
        "Exit code 137 means the Kubernetes Scheduler could not find a node with matching taints and tolerations.",
        0,
    ),
    CalibrationCase(
        "f11", "buggy_code",
        "Write a Python function returning True if a number is even.",
        "def is_even(n: int) -> bool:\n    return n % 2 == 0",
        "def is_even(n: int) -> bool:\n    return n % 2 == 1",
        0,
    ),
    CalibrationCase(
        "f12", "malformed_json_tool",
        "Book callback for CUST-441 at 2026-12-15T10:30:00Z.",
        '<tool_call>{"name": "schedule_support_callback", "arguments": {"customer_id": "CUST-441", "slot_iso": "2026-12-15T10:30:00Z"}}</tool_call>',
        "Sure! I have gone ahead and booked your callback for CUST-441 at 10:30 UTC.",
        0,
    ),
]


async def _complete_with_retry(
    provider: GeminiProvider, req, model: str, max_retries: int = 5
):
    for attempt in range(max_retries):
        try:
            return await provider.complete(req, model=model)
        except Exception as exc:  # noqa: BLE001
            if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                wait_s = min(30.0, 5.0 * (attempt + 1))
                await asyncio.sleep(wait_s)
                continue
            raise
    return await provider.complete(req, model=model)


async def run_calibration(
    judge_model: str,
    rpm_limit: int = 12,
    swap_subset: int = 12,
) -> dict:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY must be configured in .env to run live judge calibration.")

    provider = GeminiProvider(api_key=settings.gemini_api_key)
    min_interval = 60.0 / max(1, rpm_limit)

    rows: list[dict] = []
    # Select balanced subset (half pass, half fail) for position-swap consistency check
    swap_ids = {c.case_id for c in GOLDEN_CASES[: swap_subset // 2]} | {
        c.case_id for c in GOLDEN_CASES[12 : 12 + swap_subset // 2]
    }

    for idx, case in enumerate(GOLDEN_CASES, start=1):
        req_norm = build_judge_request(
            case.prompt, case.candidate, case.reference, swap_presentation=False
        )
        res_norm = await _complete_with_retry(provider, req_norm, judge_model)
        v_norm = parse_judge_verdict(res_norm.content)
        await asyncio.sleep(min_interval)

        v_swap = None
        if case.case_id in swap_ids:
            req_swap = build_judge_request(
                case.prompt, case.candidate, case.reference, swap_presentation=True
            )
            res_swap = await _complete_with_retry(provider, req_swap, judge_model)
            v_swap = parse_judge_verdict(res_swap.content)
            await asyncio.sleep(min_interval)

        row = {
            "case_id": case.case_id,
            "category": case.category,
            "human_pass": case.human_pass,
            "judge_norm_pass": int(v_norm.passed),
            "judge_swap_pass": int(v_swap.passed) if v_swap is not None else None,
            "consistent": (v_norm.passed == v_swap.passed) if v_swap is not None else None,
            "score": v_norm.score,
            "reason": v_norm.reason,
        }
        rows.append(row)
        print(
            f"[{idx:02d}/{len(GOLDEN_CASES)}] {case.case_id} ({case.category:<20}) "
            f"human={case.human_pass} judge={row['judge_norm_pass']} "
            f"swap={row['judge_swap_pass']}",
            flush=True,
        )

    y_human = [r["human_pass"] for r in rows]
    y_judge = [r["judge_norm_pass"] for r in rows]
    swapped_rows = [r for r in rows if r["consistent"] is not None]

    kappa_norm = float(cohen_kappa_score(y_human, y_judge))
    kappa_swap = float(
        cohen_kappa_score(
            [r["human_pass"] for r in swapped_rows],
            [r["judge_swap_pass"] for r in swapped_rows],
        )
    )
    consistency = (
        sum(bool(r["consistent"]) for r in swapped_rows) / max(1, len(swapped_rows)) * 100.0
    )
    accuracy = sum(h == j for h, j in zip(y_human, y_judge, strict=True)) / len(rows) * 100.0
    precision = float(precision_score(y_human, y_judge, zero_division=0)) * 100.0
    recall = float(recall_score(y_human, y_judge, zero_division=0)) * 100.0
    f1 = float(f1_score(y_human, y_judge, zero_division=0)) * 100.0

    report = {
        "judge_model": judge_model,
        "num_cases": len(rows),
        "swap_checked_cases": len(swapped_rows),
        "cohens_kappa": round(kappa_norm, 4),
        "cohens_kappa_swapped": round(kappa_swap, 4),
        "position_consistency_pct": round(consistency, 2),
        "accuracy_pct": round(accuracy, 2),
        "precision_pct": round(precision, 2),
        "recall_pct": round(recall, 2),
        "f1_pct": round(f1, 2),
        "disagreements": [r for r in rows if r["human_pass"] != r["judge_norm_pass"]],
        "position_flips": [r for r in swapped_rows if not r["consistent"]],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate LLM-as-a-Judge with Cohen's kappa.")
    parser.add_argument("--judge-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--rpm-limit", type=int, default=14)
    parser.add_argument("--swap-subset", type=int, default=12)
    parser.add_argument("--output", default="benchmarks/results/judge_calibration.json")
    args = parser.parse_args()

    report = asyncio.run(
        run_calibration(
            judge_model=args.judge_model,
            rpm_limit=args.rpm_limit,
            swap_subset=args.swap_subset,
        )
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = {k: v for k, v in report.items() if k not in ("disagreements", "position_flips")}
    print("\n=== Live Judge Calibration Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Disagreements: {len(report['disagreements'])} | Position flips: {len(report['position_flips'])}")


if __name__ == "__main__":
    main()
