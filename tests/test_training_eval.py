"""Unit tests for Phase 3 dataset preparation and AST tool-call evaluation harness."""

from __future__ import annotations

from training.dataset import convert_hermes_row, extract_tool_calls, stratified_split
from training.evaluate import evaluate_prediction, summarize_results


def test_extract_tool_calls_parses_single_and_multi_tool_blocks() -> None:
    text = (
        '<tool_call>\n{"name": "get_order", "arguments": {"order_id": "ORD-1"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "fetch_invoice", "arguments": {"id": 42}}\n</tool_call>'
    )
    calls, valid = extract_tool_calls(text)
    assert valid is True
    assert len(calls) == 2
    assert calls[0]["name"] == "get_order"
    assert calls[1]["arguments"]["id"] == 42


def test_extract_tool_calls_rejects_malformed_json() -> None:
    bad = '<tool_call>\n{"name": "get_order", "arguments": {BROKEN}\n</tool_call>'
    calls, valid = extract_tool_calls(bad)
    assert valid is False
    assert calls == []


def test_convert_hermes_row_and_stratified_split() -> None:
    sample_rows = []
    for i in range(20):
        if i % 2 == 0:
            gpt_val = '<tool_call>\n{"name": "fn_a", "arguments": {"x": 1}}\n</tool_call>'
        else:
            gpt_val = (
                '<tool_call>\n{"name": "fn_a", "arguments": {"x": 1}}\n</tool_call>\n'
                '<tool_call>\n{"name": "fn_b", "arguments": {"y": 2}}\n</tool_call>'
            )
        rec = convert_hermes_row(
            {
                "id": f"row-{i}",
                "conversations": [
                    {"from": "system", "value": "You are a tool caller."},
                    {"from": "human", "value": f"Run task {i}"},
                    {"from": "gpt", "value": gpt_val},
                ],
            }
        )
        assert rec is not None
        sample_rows.append(rec)

    train, val, test = stratified_split(
        sample_rows, train_size=12, val_size=4, test_size=4, seed=42
    )
    assert len(train) == 12
    assert len(val) == 4
    assert len(test) == 4
    # Both single_tool and multi_tool must be represented in test split
    test_cats = {r["category"] for r in test}
    assert test_cats == {"single_tool", "multi_tool"}


def test_evaluate_prediction_handles_parallel_order_and_numeric_normalization() -> None:
    expected = [
        {"name": "record_feed", "arguments": {"camera_id": "front", "duration": 30}},
        {"name": "get_feed", "arguments": {"camera_id": "front", "quality": "1080p"}},
    ]
    # Reversed order + 30.0 float should still count as AST exact match
    predicted_text = (
        '<tool_call>\n{"name": "get_feed", '
        '"arguments": {"quality": "1080p", "camera_id": "front"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "record_feed", '
        '"arguments": {"camera_id": "front", "duration": 30.0}}\n</tool_call>'
    )
    res = evaluate_prediction("id1", "multi_tool", predicted_text, expected, latency_ms=120.5)
    assert res.json_valid is True
    assert res.function_names_match is True
    assert res.arg_keys_match is True
    assert res.ast_exact_match is True


def test_evaluate_prediction_detects_wrong_argument_value() -> None:
    expected = [{"name": "refund", "arguments": {"order_id": "ORD-10", "amount": 50}}]
    predicted_text = (
        '<tool_call>\n{"name": "refund", '
        '"arguments": {"order_id": "ORD-99", "amount": 50}}\n</tool_call>'
    )
    res = evaluate_prediction("id2", "single_tool", predicted_text, expected, latency_ms=95.0)
    assert res.json_valid is True
    assert res.function_names_match is True
    assert res.arg_keys_match is True
    assert res.ast_exact_match is False

    summary = summarize_results([res], label="test-model")
    assert summary["overall"]["function_match_pct"] == 100.0
    assert summary["overall"]["ast_exact_match_pct"] == 0.0
    assert summary["single_tool"]["count"] == 1
