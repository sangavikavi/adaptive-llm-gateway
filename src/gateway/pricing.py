"""Token pricing table ($ per 1M tokens) and cost-savings calculations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    input_per_million_usd: float
    output_per_million_usd: float


# Reference pricing ($ per 1M tokens). Self-hosted vLLM reflects amortized T4/L4 GPU serving cost.
PRICING_TABLE: dict[str, ModelPricing] = {
    "gemini-3.5-flash": ModelPricing(input_per_million_usd=0.30, output_per_million_usd=2.50),
    "gemini-3.5-flash-lite": ModelPricing(input_per_million_usd=0.10, output_per_million_usd=0.40),
    "gemini-2.5-pro": ModelPricing(input_per_million_usd=1.25, output_per_million_usd=10.00),
    "gemini-2.5-flash": ModelPricing(input_per_million_usd=0.15, output_per_million_usd=0.60),
    "gemini-2.0-flash": ModelPricing(input_per_million_usd=0.10, output_per_million_usd=0.40),
    "Qwen/Qwen2.5-3B-Instruct": ModelPricing(
        input_per_million_usd=0.04, output_per_million_usd=0.10
    ),
    "Qwen/Qwen2.5-7B-Instruct": ModelPricing(
        input_per_million_usd=0.07, output_per_million_usd=0.18
    ),
}

DEFAULT_SPECIALIST_PRICING = ModelPricing(input_per_million_usd=0.05, output_per_million_usd=0.12)
DEFAULT_FRONTIER_PRICING = PRICING_TABLE["gemini-3.5-flash"]


def get_model_pricing(model: str, is_frontier: bool = False) -> ModelPricing:
    if model in PRICING_TABLE:
        return PRICING_TABLE[model]
    for prefix, price in PRICING_TABLE.items():
        if model.startswith(prefix):
            return price
    return DEFAULT_FRONTIER_PRICING if is_frontier else DEFAULT_SPECIALIST_PRICING


def calculate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    is_frontier: bool = False,
) -> float:
    pricing = get_model_pricing(model, is_frontier=is_frontier)
    input_cost = (prompt_tokens / 1_000_000) * pricing.input_per_million_usd
    output_cost = (completion_tokens / 1_000_000) * pricing.output_per_million_usd
    return round(input_cost + output_cost, 8)


def calculate_cost_breakdown(
    actual_model: str,
    frontier_model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cache_hit: bool = False,
) -> tuple[float, float, float]:
    """Return (actual_cost_usd, frontier_equivalent_cost_usd, cost_saved_usd)."""
    frontier_equiv = calculate_cost_usd(
        frontier_model, prompt_tokens, completion_tokens, is_frontier=True
    )
    if cache_hit:
        return 0.0, frontier_equiv, frontier_equiv

    actual = calculate_cost_usd(
        actual_model,
        prompt_tokens,
        completion_tokens,
        is_frontier=(actual_model == frontier_model),
    )
    saved = round(max(0.0, frontier_equiv - actual), 8)
    return actual, frontier_equiv, saved
