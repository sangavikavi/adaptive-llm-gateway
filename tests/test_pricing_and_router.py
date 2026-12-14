"""Unit tests for token cost accounting and complexity routing."""

from gateway.pricing import calculate_cost_breakdown, calculate_cost_usd
from gateway.routing.router import HeuristicComplexityRouter
from gateway.schemas import ChatCompletionRequest, ChatMessage, FunctionDefinition, ToolDefinition


def test_cost_calculation_frontier_vs_specialist() -> None:
    frontier_cost = calculate_cost_usd("gemini-2.5-pro", 1_000_000, 1_000_000, is_frontier=True)
    assert frontier_cost == 11.25

    actual, baseline, saved = calculate_cost_breakdown(
        actual_model="Qwen/Qwen2.5-3B-Instruct",
        frontier_model="gemini-2.5-pro",
        prompt_tokens=1000,
        completion_tokens=500,
        cache_hit=False,
    )
    assert actual < baseline
    assert saved > 0
    assert round(actual + saved, 8) == baseline


def test_cache_hit_zero_cost() -> None:
    actual, baseline, saved = calculate_cost_breakdown(
        actual_model="gemini-2.5-pro",
        frontier_model="gemini-2.5-pro",
        prompt_tokens=2000,
        completion_tokens=500,
        cache_hit=True,
    )
    assert actual == 0.0
    assert saved == baseline > 0


def test_router_routes_simple_query_to_specialist() -> None:
    router = HeuristicComplexityRouter(threshold=0.55)
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="What is the capital of France?")]
    )
    decision = router.route(req)
    assert decision.tier == "specialist"
    assert decision.complexity_score < 0.55


def test_router_routes_complex_architecture_and_code_to_frontier() -> None:
    router = HeuristicComplexityRouter(threshold=0.55)
    tools = [
        ToolDefinition(function=FunctionDefinition(name=f"tool_{i}", description="desc"))
        for i in range(5)
    ]
    req = ChatCompletionRequest(
        messages=[
            ChatMessage(
                role="user",
                content=(
                    "Analyze the distributed deadlock and trade-offs in this Python code, "
                    "prove correctness step-by-step, and refactor to optimize concurrency:\n"
                    "```python\ndef lock_pair(a, b):\n"
                    "    with a:\n        with b:\n            pass\n```"
                ),
            )
        ],
        tools=tools,
    )
    decision = router.route(req)
    assert decision.tier == "frontier"
    assert decision.complexity_score >= 0.55


def test_router_respects_explicit_tier_override() -> None:
    router = HeuristicComplexityRouter(threshold=0.55)
    req = ChatCompletionRequest(
        model="frontier",
        messages=[ChatMessage(role="user", content="Hi")],
    )
    assert router.route(req).tier == "frontier"
