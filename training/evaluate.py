"""Execution-grade AST / JSON tool-calling evaluator (BFCL-style metrics).

Supports evaluating:
  1. Local Hugging Face base model or QLoRA PEFT adapter (on GPU)
  2. Any OpenAI-compatible HTTP endpoint (vLLM server OR our FastAPI Gemini Gateway)

Metrics reported overall and stratified by single_tool vs multi_tool:
  - JSON Validity Rate (%)
  - Function Name Exact Match (%)
  - Argument Keys Exact Match (%)
  - AST Full Exact Match (%)  [name + keys + canonicalized argument values]
  - Latency p50 / p95 (ms)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from training.dataset import extract_tool_calls


def _canonicalize_value(val: Any) -> Any:
    """Normalize minor type/formatting differences without loosening semantic correctness."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isfinite(val) and val.is_integer():
            return int(val)
        return round(float(val), 6) if isinstance(val, float) else val
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        return [_canonicalize_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _canonicalize_value(v) for k, v in sorted(val.items())}
    return val


def _canonicalize_call(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    name = str(call.get("name", "")).strip()
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        args = {}
    return name, _canonicalize_value(args)


@dataclass
class EvalItemResult:
    record_id: str
    category: str
    json_valid: bool
    function_names_match: bool
    arg_keys_match: bool
    ast_exact_match: bool
    latency_ms: float
    predicted_count: int
    expected_count: int


def evaluate_prediction(
    record_id: str,
    category: str,
    predicted_text: str,
    expected_calls: list[dict[str, Any]],
    latency_ms: float = 0.0,
) -> EvalItemResult:
    pred_calls, json_valid = extract_tool_calls(predicted_text)
    if not json_valid:
        return EvalItemResult(
            record_id=record_id,
            category=category,
            json_valid=False,
            function_names_match=False,
            arg_keys_match=False,
            ast_exact_match=False,
            latency_ms=round(latency_ms, 2),
            predicted_count=0,
            expected_count=len(expected_calls),
        )

    pred_canon = [_canonicalize_call(c) for c in pred_calls]
    exp_canon = [_canonicalize_call(c) for c in expected_calls]

    pred_names = Counter(name for name, _ in pred_canon)
    exp_names = Counter(name for name, _ in exp_canon)
    names_match = pred_names == exp_names

    # Sort calls deterministically by (name, json_args) for order-insensitive parallel matching
    pred_sorted = sorted(pred_canon, key=lambda x: (x[0], json.dumps(x[1], sort_keys=True)))
    exp_sorted = sorted(exp_canon, key=lambda x: (x[0], json.dumps(x[1], sort_keys=True)))

    arg_keys_match = names_match and all(
        set(p_args.keys()) == set(e_args.keys())
        for (_, p_args), (_, e_args) in zip(pred_sorted, exp_sorted, strict=True)
    )
    ast_exact = pred_sorted == exp_sorted

    return EvalItemResult(
        record_id=record_id,
        category=category,
        json_valid=True,
        function_names_match=names_match,
        arg_keys_match=arg_keys_match,
        ast_exact_match=ast_exact,
        latency_ms=round(latency_ms, 2),
        predicted_count=len(pred_calls),
        expected_count=len(expected_calls),
    )


def summarize_results(results: list[EvalItemResult], label: str) -> dict[str, Any]:
    def _agg(subset: list[EvalItemResult]) -> dict[str, float | int]:
        n = len(subset)
        if n == 0:
            return {
                "count": 0,
                "json_valid_pct": 0.0,
                "function_match_pct": 0.0,
                "arg_keys_match_pct": 0.0,
                "ast_exact_match_pct": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
            }
        latencies = [r.latency_ms for r in subset]
        return {
            "count": n,
            "json_valid_pct": round(sum(r.json_valid for r in subset) / n * 100.0, 2),
            "function_match_pct": round(sum(r.function_names_match for r in subset) / n * 100.0, 2),
            "arg_keys_match_pct": round(sum(r.arg_keys_match for r in subset) / n * 100.0, 2),
            "ast_exact_match_pct": round(sum(r.ast_exact_match for r in subset) / n * 100.0, 2),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        }

    return {
        "label": label,
        "overall": _agg(results),
        "single_tool": _agg([r for r in results if r.category == "single_tool"]),
        "multi_tool": _agg([r for r in results if r.category == "multi_tool"]),
    }


def load_jsonl(path: str | Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples and len(rows) >= max_samples:
                break
    return rows


async def evaluate_openai_endpoint(
    test_path: str,
    base_url: str,
    model: str,
    api_key: str = "EMPTY",
    max_samples: int = 100,
    concurrency: int = 4,
    label: str | None = None,
) -> dict[str, Any]:
    """Evaluate any OpenAI-compatible server (vLLM or our FastAPI Gateway) on test.jsonl."""
    rows = load_jsonl(test_path, max_samples=max_samples)
    sem = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    url = f"{base_url.rstrip('/')}/chat/completions"

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def _eval_one(row: dict[str, Any]) -> EvalItemResult:
            prompt_messages = row["messages"][:-1]
            payload = {
                "model": model,
                "messages": prompt_messages,
                "temperature": 0.0,
                "max_tokens": 512,
                "bypass_cache": True,
            }
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post(url, headers=headers, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"].get("content") or ""
                return evaluate_prediction(
                    record_id=row["id"],
                    category=row["category"],
                    predicted_text=content,
                    expected_calls=row["expected_tool_calls"],
                    latency_ms=elapsed_ms,
                )

        results = await asyncio.gather(*(_eval_one(r) for r in rows))

    summary = summarize_results(list(results), label=label or model)
    summary["items"] = [asdict(r) for r in results]
    return summary


def evaluate_hf_model(
    test_path: str,
    base_model: str,
    adapter_path: str | None = None,
    max_samples: int = 200,
    max_new_tokens: int = 512,
    load_in_4bit: bool = True,
    label: str | None = None,
) -> dict[str, Any]:
    """Evaluate a Hugging Face base model or PEFT LoRA adapter directly on GPU."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        if load_in_4bit
        else None
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant_cfg,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        adapter_dir = Path(adapter_path)
        if not (adapter_dir / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"LoRA adapter not found at '{adapter_dir}'. Verify train_qlora.py succeeded first."
            )
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    rows = load_jsonl(test_path, max_samples=max_samples)
    results: list[EvalItemResult] = []

    for idx, row in enumerate(rows, start=1):
        prompt_messages = row["messages"][:-1]
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        pred_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

        results.append(
            evaluate_prediction(
                record_id=row["id"],
                category=row["category"],
                predicted_text=pred_text,
                expected_calls=row["expected_tool_calls"],
                latency_ms=elapsed_ms,
            )
        )
        if idx % 25 == 0 or idx == len(rows):
            so_far = summarize_results(results, label=label or base_model)["overall"]
            print(
                f"[{idx}/{len(rows)}] JSON={so_far['json_valid_pct']}% | "
                f"Fn={so_far['function_match_pct']}% | AST={so_far['ast_exact_match_pct']}%"
            )

    summary = summarize_results(results, label=label or (adapter_path or base_model))
    summary["items"] = [asdict(r) for r in results]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate tool-calling accuracy (AST exact match)."
    )
    parser.add_argument("--mode", choices=["hf", "endpoint"], required=True)
    parser.add_argument("--test-path", default="data/processed/test.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--base-url", default="http://localhost:8001/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--label", default=None)
    parser.add_argument("--output", default="benchmarks/results/tool_calling_eval.json")
    args = parser.parse_args()

    if args.mode == "hf":
        report = evaluate_hf_model(
            test_path=args.test_path,
            base_model=args.model,
            adapter_path=args.adapter_path,
            max_samples=args.max_samples,
            label=args.label,
        )
    else:
        report = asyncio.run(
            evaluate_openai_endpoint(
                test_path=args.test_path,
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                max_samples=args.max_samples,
                concurrency=args.concurrency,
                label=args.label,
            )
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    printable = {k: v for k, v in report.items() if k != "items"}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
