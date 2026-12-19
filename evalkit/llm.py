"""Claude client helpers shared by the agent and the LLM judges."""
from __future__ import annotations

# USD per 1M tokens (input, output). Keep in sync with current pricing.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# Server-side refusal fallback: if the model declines on a safety classifier,
# the API reruns the request on a suitable fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_client = None


def get_client():
    """Credentials come from `ant auth login` or ANTHROPIC_API_KEY."""
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()
    return _client


def create_message(**kwargs):
    return get_client().beta.messages.create(
        betas=[FALLBACK_BETA], fallbacks="default", **kwargs)


def cost_usd(model: str, usage: dict) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return round(usage.get("input", 0) / 1e6 * pin + usage.get("output", 0) / 1e6 * pout, 6)
