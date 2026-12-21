"""Справжній провайдер: OpenAI-сумісний API."""

import time
from typing import Iterator

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from .base import Chunk, ProviderError, Request, Result


def _parse_retry_after(exc: APIStatusError) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    val = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _to_provider_error(exc: Exception) -> ProviderError:
    if isinstance(exc, APITimeoutError):
        return ProviderError(
            "timeout",
            "Модель не встигла відповісти вчасно.",
            retryable=True,
            detail=type(exc).__name__,
        )
    if isinstance(exc, RateLimitError):
        return ProviderError(
            "rate_limit",
            "Перевищено ліміт запитів у провайдера моделі.",
            retryable=True,
            retry_after=_parse_retry_after(exc),
            detail=f"HTTP 429 ({type(exc).__name__})",
        )
    if isinstance(exc, AuthenticationError):
        return ProviderError(
            "auth",
            "Проблема з авторизацією у провайдера моделі. Зверніться до адміністратора.",
            retryable=False,
            detail="HTTP 401/403 AuthenticationError",
        )
    if isinstance(exc, BadRequestError):
        return ProviderError(
            "bad_request",
            "Провайдер відхилив запит через некоректні параметри.",
            retryable=False,
            detail=f"HTTP {getattr(exc, 'status_code', 400)} BadRequestError",
        )
    if isinstance(exc, InternalServerError):
        return ProviderError(
            "unavailable",
            "Сервіс моделі тимчасово недоступний.",
            retryable=True,
            detail=f"HTTP {getattr(exc, 'status_code', 500)} InternalServerError",
        )
    if isinstance(exc, APIConnectionError):
        return ProviderError(
            "unavailable",
            "Не вдалося зʼєднатися з сервісом моделі.",
            retryable=True,
            detail=type(exc).__name__,
        )
    if isinstance(exc, APIStatusError):
        code = getattr(exc, "status_code", 0)
        retryable = code >= 500 or code == 429
        return ProviderError(
            "unavailable" if retryable else "bad_request",
            "Сервіс моделі тимчасово недоступний." if retryable else "Провайдер відхилив запит.",
            retryable=retryable,
            retry_after=_parse_retry_after(exc),
            detail=f"HTTP {code} APIStatusError",
        )
    return ProviderError(
        "unknown",
        "Сталася непередбачена помилка під час звернення до моделі.",
        retryable=False,
        detail=type(exc).__name__,
    )


def _usage_to_dict(usage_obj) -> dict | None:
    if not usage_obj:
        return None
    return {
        "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
        "completion_tokens": getattr(usage_obj, "completion_tokens", None),
        "total_tokens": getattr(usage_obj, "total_tokens", None),
    }


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        # max_retries=0: повторами керує лише шлюз, щоб бачити спроби й бюджет.
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )

    def complete(self, request: Request) -> Result:
        start = time.monotonic()
        model = request.model or self.model
        try:
            resp = self._client.with_options(timeout=self.timeout).chat.completions.create(
                model=model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as exc:
            raise _to_provider_error(exc) from exc

        choice = resp.choices[0]
        return Result(
            text=choice.message.content or "",
            provider=self.name,
            model=getattr(resp, "model", None) or model,
            usage=_usage_to_dict(getattr(resp, "usage", None)),
            finish_reason=getattr(choice, "finish_reason", None),
            elapsed=time.monotonic() - start,
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        model = request.model or self.model
        stream_obj = None
        try:
            stream_obj = self._client.with_options(timeout=self.timeout).chat.completions.create(
                model=model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            for event in stream_obj:
                usage = _usage_to_dict(getattr(event, "usage", None))
                choices = getattr(event, "choices", None) or []
                if not choices:
                    if usage:
                        yield Chunk(text="", usage=usage)
                    continue
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None) or ""
                finish_reason = getattr(choices[0], "finish_reason", None)
                if text or finish_reason or usage:
                    yield Chunk(text=text, usage=usage, finish_reason=finish_reason)
        except Exception as exc:
            raise _to_provider_error(exc) from exc
        finally:
            if stream_obj is not None and hasattr(stream_obj, "close"):
                try:
                    stream_obj.close()
                except Exception:
                    pass
