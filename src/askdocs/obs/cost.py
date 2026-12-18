"""Token-based USD cost accounting (M4-M5)."""

from __future__ import annotations


def compute_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    price_input_per_m: float,
    price_output_per_m: float,
) -> float:
    """Compute USD cost from token counts and configured per-1M token prices."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if price_input_per_m < 0.0 or price_output_per_m < 0.0:
        raise ValueError("Token prices must be non-negative")
    return (
        prompt_tokens * price_input_per_m + completion_tokens * price_output_per_m
    ) / 1_000_000.0
