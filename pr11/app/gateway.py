"""Шлюз до моделі (ПР11): таймаути, повтори, одночасність, fallback,
кеш, денний бюджет, вартість і структурований журнал."""

import logging
import os
import random
import threading
import time
from typing import Callable

from dotenv import load_dotenv

from . import budget, cache, costs
from .providers.base import Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))

MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

_semaphore = threading.Semaphore(max(1, MAX_CONCURRENT))
_log = logging.getLogger("app.gateway")


def settings() -> dict:
    """Чинні налаштування шлюзу — для сторінки й журналу. Ключа тут немає."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    """Зібрати провайдера за назвою: `openai`, `mock` або інша модель."""
    clean = (name or "").strip()
    if clean == "mock":
        return MockProvider()

    base_url = os.getenv("LLM_BASE_URL", "")
    api_key = os.getenv("LLM_API_KEY", "")
    model = MODEL or "" if clean == "openai" else clean
    if not base_url or not api_key or not model:
        raise ProviderError(
            "auth",
            "Не задано налаштування доступу до провайдера моделі (LLM_BASE_URL / LLM_API_KEY / LLM_MODEL).",
            retryable=False,
            detail=f"missing config for provider={clean}",
        )
    return OpenAICompatProvider(base_url=base_url, api_key=api_key, model=model, timeout=TIMEOUT)


def _backoff_seconds(attempt_index: int, retry_after: float | None) -> float:
    if retry_after is not None and retry_after > 0:
        return retry_after
    base = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** attempt_index))
    return base * random.uniform(0.5, 1.5)


def _sleep_cancelable(seconds: float, is_cancelled: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        if is_cancelled():
            return True
        time.sleep(min(0.1, deadline - time.monotonic()))
    return False


def _meta_fields(request: Request) -> dict:
    meta = request.metadata or {}
    return {
        "request_id": meta.get("request_id"),
        "draft_id": meta.get("draft_id"),
        "client": meta.get("client"),
        "prompt_version": str(meta.get("prompt_version") or "v1"),
    }


def _set_result_attrs(result: Result, *, cost: float | None, cost_estimated: bool, cached: bool = False) -> Result:
    # Не падаємо, якщо контракт base.py з ПР10 ще не містить цих опційних полів.
    try:
        result.cost = cost
        result.cost_estimated = cost_estimated
        result.cached = cached
    except Exception:
        pass
    return result


def _run_once(
    provider: Provider,
    request: Request,
    deadline: float,
    on_delta: Callable[[str], None],
    is_cancelled: Callable[[], bool],
) -> tuple[Result, float | None, str]:
    """Повертає (Result, first_token_s, partial_text)."""
    start = time.monotonic()
    last_chunk_at = start
    first_token_s: float | None = None
    text_parts: list[str] = []
    usage: dict | None = None
    finish_reason: str | None = None
    emitted_any = False

    iterator = provider.stream(request)
    try:
        for chunk in iterator:
            now = time.monotonic()
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано користувачем.", retryable=False)
            if now > deadline:
                raise ProviderError("timeout", "Вичерпано загальний час очікування відповіді.", retryable=False)
            if emitted_any and (now - last_chunk_at) > IDLE_TIMEOUT:
                raise ProviderError("timeout", "Модель занадто довго не надсилала нових фрагментів.", retryable=True)

            last_chunk_at = now
            if chunk.text:
                if first_token_s is None:
                    first_token_s = round(now - start, 3)
                emitted_any = True
                text_parts.append(chunk.text)
                on_delta(chunk.text)
            if chunk.usage:
                usage = chunk.usage
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
    finally:
        if hasattr(iterator, "close"):
            try:
                iterator.close()
            except Exception:
                pass

    elapsed = time.monotonic() - start
    model_name = getattr(provider, "model", None) or request.model or MODEL or provider.name
    return (
        Result(
            text="".join(text_parts),
            provider=provider.name,
            model=model_name,
            usage=usage,
            finish_reason=finish_reason,
            elapsed=elapsed,
        ),
        first_token_s,
        "".join(text_parts),
    )


def generate(
    request: Request,
    on_delta: Callable[[str], None],
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
) -> Result:
    """Згенерувати відповідь із кешем, бюджетом, вартістю, журналом і повторами."""
    meta = request.metadata or {}
    base_fields = _meta_fields(request)
    prompt_version = base_fields["prompt_version"]
    fresh = bool(meta.get("fresh", False))
    cache_key = cache.make_key(request, prompt_version)

    # 1. Перевірка кешу (безкоштовно, до перевірки бюджету й семафора)
    if fresh:
        cache.record_bypass()
        _log.info("cache.bypass", extra={**base_fields, "cache_key": cache_key, "cached": False})
    else:
        cached_result = cache.get(cache_key)
        if cached_result is not None:
            _set_result_attrs(cached_result, cost=0.0, cost_estimated=False, cached=True)
            _log.info(
                "cache.hit",
                extra={
                    **base_fields,
                    "cache_key": cache_key,
                    "provider": cached_result.provider,
                    "model": cached_result.model,
                    "cached": True,
                    "cost": 0.0,
                    "duration_ms": 0,
                    "status": "ok",
                },
            )
            on_status({"attempt": 0, "provider": cached_result.provider, "cached": True, "fallback": False})
            if cached_result.text:
                on_delta(cached_result.text)
            return cached_result
        _log.info("cache.miss", extra={**base_fields, "cache_key": cache_key, "cached": False})

    # 2. Перевірка денного бюджету перед платним викликом
    try:
        budget.check()
    except budget.BudgetExceeded as exc:
        _log.error(
            "budget.exceeded",
            extra={**base_fields, "kind": "budget", "spent": exc.spent, "limit": exc.limit, "resets_at": exc.resets_at},
        )
        raise ProviderError("budget", str(exc), retryable=False, detail=f"resets_at={exc.resets_at}") from exc

    deadline = time.monotonic() + TOTAL_TIMEOUT
    queue_start = time.monotonic()
    if not _semaphore.acquire(timeout=max(0.1, min(TOTAL_TIMEOUT, 10.0))):
        raise ProviderError(
            "rate_limit",
            "Забагато одночасних запитів до моделі. Спробуйте за кілька секунд.",
            retryable=True,
            detail="gateway semaphore timeout",
        )
    queue_ms = round((time.monotonic() - queue_start) * 1000)

    try:
        primary_name = os.getenv("LLM_PROVIDER", PROVIDER)
        fallback_name = os.getenv("LLM_FALLBACK", FALLBACK)
        last_error: ProviderError | None = None

        provider = make_provider(primary_name)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано користувачем.", retryable=False)
            if time.monotonic() >= deadline:
                last_error = ProviderError("timeout", "Вичерпано загальний час очікування.", retryable=False)
                break

            on_status({"attempt": attempt, "max_attempts": MAX_ATTEMPTS, "provider": primary_name, "fallback": False})
            t0 = time.monotonic()
            try:
                result, first_token_s, _ = _run_once(provider, request, deadline, on_delta, is_cancelled)
                cost, cost_est = costs.estimate(
                    result.usage, provider=result.provider, model=result.model, text=result.text
                )
                budget.record(cost)
                _set_result_attrs(result, cost=cost, cost_estimated=cost_est, cached=False)
                cache.put(cache_key, result)

                _log.info(
                    "llm.attempt",
                    extra={
                        **base_fields,
                        "cache_key": cache_key,
                        "attempt": attempt,
                        "provider": result.provider,
                        "model": result.model,
                        "fallback": False,
                        "cached": False,
                        "queue_ms": queue_ms,
                        "first_token_ms": round(first_token_s * 1000) if first_token_s is not None else None,
                        "duration_ms": round((time.monotonic() - t0) * 1000),
                        "status": "ok",
                        "usage": result.usage,
                        "cost": cost,
                        "cost_estimated": cost_est,
                    },
                )
                return result
            except ProviderError as err:
                last_error = err
                dur_ms = round((time.monotonic() - t0) * 1000)
                level = logging.WARNING if (err.retryable and attempt < MAX_ATTEMPTS) else logging.ERROR
                _log.log(
                    level,
                    "llm.attempt",
                    extra={
                        **base_fields,
                        "cache_key": cache_key,
                        "attempt": attempt,
                        "provider": primary_name,
                        "model": getattr(provider, "model", None) or request.model or MODEL,
                        "fallback": False,
                        "cached": False,
                        "queue_ms": queue_ms,
                        "duration_ms": dur_ms,
                        "status": "error",
                        "kind": err.kind,
                    },
                )
                if err.kind == "cancelled" or not err.retryable or attempt >= MAX_ATTEMPTS:
                    break

                wait = _backoff_seconds(attempt - 1, err.retry_after)
                if time.monotonic() + wait >= deadline:
                    last_error = ProviderError(
                        "timeout",
                        "Час очікування вичерпано до наступної спроби.",
                        retryable=True,
                        detail=f"retry_after={wait:.1f}s exceeds budget",
                    )
                    break
                on_status({"attempt": attempt, "provider": primary_name, "retry_in": round(wait, 2)})
                if _sleep_cancelable(wait, is_cancelled):
                    raise ProviderError("cancelled", "Генерацію скасовано користувачем.", retryable=False)

        if last_error and last_error.kind == "cancelled":
            raise last_error

        # 3. Запасний варіант (fallback)
        if fallback_name and fallback_name.lower() != "none" and fallback_name != primary_name:
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано користувачем.", retryable=False)
            on_status({"attempt": 1, "provider": fallback_name, "fallback": True})
            t0 = time.monotonic()
            fb_provider = make_provider(fallback_name)
            fb_request = Request(
                messages=request.messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                model=None if fallback_name in ("mock", "openai") else fallback_name,
                metadata=request.metadata,
            )
            result, first_token_s, _ = _run_once(fb_provider, fb_request, deadline, on_delta, is_cancelled)
            cost, cost_est = costs.estimate(
                result.usage, provider=result.provider, model=result.model, text=result.text
            )
            budget.record(cost)
            _set_result_attrs(result, cost=cost, cost_estimated=cost_est, cached=False)
            _log.warning(
                "llm.attempt",
                extra={
                    **base_fields,
                    "cache_key": cache_key,
                    "attempt": 1,
                    "provider": result.provider,
                    "model": result.model,
                    "fallback": True,
                    "cached": False,
                    "queue_ms": queue_ms,
                    "first_token_ms": round(first_token_s * 1000) if first_token_s is not None else None,
                    "duration_ms": round((time.monotonic() - t0) * 1000),
                    "status": "ok",
                    "usage": result.usage,
                    "cost": cost,
                    "cost_estimated": cost_est,
                },
            )
            return result

        raise last_error or ProviderError("unavailable", "Не вдалося отримати відповідь від моделі.", retryable=True)
    finally:
        _semaphore.release()
