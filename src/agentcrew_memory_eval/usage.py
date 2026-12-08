"""Token accounting and list-price estimates for xAI Grok models.

Rates are published API list prices checked on 2026-12-07. They are estimates:
prompt-cache discounts are not applied, so the dollar figure is an upper bound
on list price. Override with GROK_INPUT_USD_PER_MTOK and GROK_OUTPUT_USD_PER_MTOK.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass


# USD per 1,000,000 tokens, (input, output).
LIST_PRICES: dict[str, tuple[float, float]] = {
    "grok-4.1-fast-non-reasoning": (0.20, 0.50),
    "grok-4.1-fast-reasoning": (0.20, 0.50),
    "grok-4-fast-non-reasoning": (0.20, 0.50),
    "grok-4-fast-reasoning": (0.20, 0.50),
    "grok-4.7": (2.00, 6.00),
    "grok-4": (3.00, 15.00),
    "grok-4.20": (2.00, 6.00),
    "grok-3": (3.00, 15.00),
    "grok-3-mini": (0.30, 0.50),
    # DeepInfra list price, 2026-12-08 (cached reads $0.03/Mtok are not modelled).
    "zai-org/GLM-5.3-Flash": (0.15, 0.50),
}

DEFAULT_MODEL = "grok-4.1-fast-non-reasoning"


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    price_known: bool = True

    def to_dict(self) -> dict:
        data = asdict(self)
        data["estimated_cost_usd"] = round(self.estimated_cost_usd, 8)
        return data

    def add(self, other: Usage) -> Usage:
        return Usage(
            calls=self.calls + other.calls,
            cache_hits=self.cache_hits + other.cache_hits,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            estimated_cost_usd=self.estimated_cost_usd + other.estimated_cost_usd,
            price_known=self.price_known and other.price_known,
        )


def price_per_million(model: str) -> tuple[float, float, bool]:
    """Return (input_usd, output_usd, known)."""
    if model in LIST_PRICES:
        inp, out = LIST_PRICES[model]
        return inp, out, True
    env_in = os.environ.get("GROK_INPUT_USD_PER_MTOK")
    env_out = os.environ.get("GROK_OUTPUT_USD_PER_MTOK")
    if env_in and env_out:
        return float(env_in), float(env_out), True
    fallback = LIST_PRICES[DEFAULT_MODEL]
    return fallback[0], fallback[1], False


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> tuple[float, bool]:
    inp, out, known = price_per_million(model)
    cost = (input_tokens * inp + output_tokens * out) / 1_000_000
    return cost, known
