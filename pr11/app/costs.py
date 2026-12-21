"""Вартість виклику: токени → гроші."""

import os

from dotenv import load_dotenv

load_dotenv()

PRICE_INPUT = float(os.getenv("LLM_PRICE_INPUT_PER_1M", "0.30"))
PRICE_OUTPUT = float(os.getenv("LLM_PRICE_OUTPUT_PER_1M", "2.50"))
_cached = os.getenv("LLM_PRICE_CACHED_INPUT_PER_1M", "")
PRICE_CACHED_INPUT = float(_cached) if _cached else PRICE_INPUT * 0.25
MOCK_BILLABLE = os.getenv("MOCK_BILLABLE", "1") == "1"


def settings() -> dict:
    """Чинні ціни — для сторінки й журналу."""
    return {
        "input_per_1m": PRICE_INPUT,
        "output_per_1m": PRICE_OUTPUT,
        "cached_input_per_1m": PRICE_CACHED_INPUT,
        "mock_billable": MOCK_BILLABLE,
        "currency": "USD",
    }


def _estimate_tokens_from_text(text: str) -> int:
    # Для кирилиці один токен у середньому ~2.5-3 символи.
    return max(1, round(len(text) / 3))


def estimate(
    usage: dict | None,
    *,
    provider: str | None = None,
    model: str | None = None,
    text: str | None = None,
) -> tuple[float | None, bool]:
    """Оцінити вартість одного звертання до провайдера.

    Повертає (вартість_USD, is_estimated).
    """
    if provider == "mock" and not MOCK_BILLABLE:
        return 0.0, False

    if usage and (usage.get("prompt_tokens") is not None or usage.get("completion_tokens") is not None):
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        cached_tokens = min(cached_tokens, prompt_tokens)
        regular_input = max(0, prompt_tokens - cached_tokens)

        cost = (
            (regular_input / 1_000_000.0) * PRICE_INPUT
            + (cached_tokens / 1_000_000.0) * PRICE_CACHED_INPUT
            + (completion_tokens / 1_000_000.0) * PRICE_OUTPUT
        )
        return round(cost, 6), False

    if text:
        out_tokens = _estimate_tokens_from_text(text)
        cost = (out_tokens / 1_000_000.0) * PRICE_OUTPUT
        return round(cost, 6), True

    return None, True
