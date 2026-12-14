"""Prepare stratified train/val/test splits from NousResearch/hermes-function-calling-v1.

Validates every assistant turn's <tool_call> JSON blocks, converts ShareGPT format to
standard OpenAI/ChatML messages, and stratifies splits by single-tool vs multi-tool calls.

Usage:
    python -m training.dataset --output-dir data/processed --train-size 1500
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
}


def extract_tool_calls(text: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse <tool_call>{...}</tool_call> JSON blocks from assistant text.

    Returns (parsed_calls, all_valid). Handles both strict XML-wrapped blocks and
    plain JSON fallback when tags are missing.
    """
    matches = TOOL_CALL_RE.findall(text or "")
    if not matches:
        # Check if raw JSON object/array was emitted without <tool_call> tags
        stripped = (text or "").strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                items = parsed if isinstance(parsed, list) else [parsed]
                valid = all(isinstance(x, dict) and "name" in x for x in items)
                return (items if valid else []), valid
            except json.JSONDecodeError:
                return [], False
        return [], False

    calls: list[dict[str, Any]] = []
    for raw in matches:
        try:
            obj = json.loads(raw.strip())
        except json.JSONDecodeError:
            return [], False
        if not isinstance(obj, dict) or "name" not in obj:
            return [], False
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return [], False
        if not isinstance(args, dict):
            return [], False
        calls.append({"name": str(obj["name"]), "arguments": args})
    return calls, bool(calls)


def convert_hermes_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one ShareGPT-style Hermes row into a validated ChatML record."""
    convs = row.get("conversations") or []
    messages: list[dict[str, str]] = []
    for turn in convs:
        role = ROLE_MAP.get(str(turn.get("from", "")).lower())
        value = str(turn.get("value", "")).strip()
        if not role or not value:
            continue
        messages.append({"role": role, "content": value})

    if len(messages) < 3 or messages[0]["role"] != "system" or messages[-1]["role"] != "assistant":
        return None

    expected_calls, valid = extract_tool_calls(messages[-1]["content"])
    if not valid or not expected_calls:
        return None

    category = "multi_tool" if len(expected_calls) > 1 else "single_tool"
    return {
        "id": str(row.get("id", "")),
        "category": category,
        "num_calls": len(expected_calls),
        "messages": messages,
        "expected_tool_calls": expected_calls,
    }


def stratified_split(
    records: list[dict[str, Any]],
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically stratify records across single_tool and multi_tool buckets."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {"single_tool": [], "multi_tool": []}
    for rec in records:
        buckets.setdefault(rec["category"], []).append(rec)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    total_available = len(records)
    total_requested = train_size + val_size + test_size
    if total_requested > total_available:
        scale = total_available / total_requested
        train_size = int(train_size * scale)
        val_size = int(val_size * scale)
        test_size = total_available - train_size - val_size

    train, val, test = [], [], []
    for bucket in buckets.values():
        frac = len(bucket) / max(1, total_available)
        n_test = round(test_size * frac)
        n_val = round(val_size * frac)
        n_train = min(round(train_size * frac), max(0, len(bucket) - n_test - n_val))

        test.extend(bucket[:n_test])
        val.extend(bucket[n_test : n_test + n_val])
        train.extend(bucket[n_test + n_val : n_test + n_val + n_train])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_dataset(
    dataset_name: str = "NousResearch/hermes-function-calling-v1",
    config_name: str = "func_calling_singleturn",
    output_dir: str = "data/processed",
    train_size: int = 1500,
    val_size: int = 150,
    test_size: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, config_name, split="train")
    records: list[dict[str, Any]] = []
    skipped = 0
    for row in ds:
        rec = convert_hermes_row(dict(row))
        if rec is None:
            skipped += 1
        else:
            records.append(rec)

    train, val, test = stratified_split(
        records, train_size=train_size, val_size=val_size, test_size=test_size, seed=seed
    )

    out = Path(output_dir)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    write_jsonl(out / "test.jsonl", test)

    summary = {
        "dataset": f"{dataset_name}/{config_name}",
        "total_valid": len(records),
        "skipped": skipped,
        "splits": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        },
        "test_breakdown": {
            "single_tool": sum(1 for r in test if r["category"] == "single_tool"),
            "multi_tool": sum(1 for r in test if r["category"] == "multi_tool"),
        },
    }
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare stratified tool-calling dataset splits.")
    parser.add_argument("--dataset", default="NousResearch/hermes-function-calling-v1")
    parser.add_argument("--config", default="func_calling_singleturn")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--train-size", type=int, default=1500)
    parser.add_argument("--val-size", type=int, default=150)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = prepare_dataset(
        dataset_name=args.dataset,
        config_name=args.config,
        output_dir=args.output_dir,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
