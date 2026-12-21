"""Підставний провайдер: канонічні тексти, затримки, збої на вимогу."""

import os
import random
import time
from typing import Iterator

from dotenv import load_dotenv

from .. import samples
from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")


def _get_reply_text(request: Request) -> str:
    req_id = (request.metadata or {}).get("request_id")
    if req_id:
        sample = samples.get(req_id)
        if sample and sample.get("reply_example"):
            return str(sample["reply_example"])
    return (
        "Вітаємо! Дякуємо за звернення до магазину «Сузір’я». "
        "Ми перевірили інформацію за вашим запитом і повернемося з уточненнями найближчим часом."
    )


def _split_chunks(text: str, size: int = 18) -> list[str]:
    if not text:
        return [""]
    words = text.split(" ")
    chunks: list[str] = []
    buf = ""
    for w in words:
        candidate = f"{buf} {w}".strip() if buf else w
        if len(candidate) >= size and buf:
            chunks.append(buf + " ")
            buf = w
        else:
            buf = candidate
    if buf:
        chunks.append(buf)
    return chunks


class MockProvider:
    """Провайдер без моделі: канонічні тексти, затримки, збої на вимогу."""

    name = "mock"
    model = "mock-1"

    def _maybe_fail(self, request: Request, *, mid_stream: bool = False) -> str | None:
        meta = request.metadata or {}
        forced_kind = meta.get("mock_failure_kind")
        if forced_kind:
            kind = str(forced_kind)
        else:
            rate = float(os.getenv("MOCK_FAILURE_RATE", str(FAILURE_RATE)))
            kind = os.getenv("MOCK_FAILURE_KIND", FAILURE_KIND)
            if rate <= 0 or random.random() >= rate:
                return None

        if kind == "mid_stream":
            return "mid_stream" if mid_stream else None

        if kind == "timeout":
            # Чесна імітація таймауту — просто спимо довше за таймаут спроби.
            time.sleep(float(os.getenv("LLM_TIMEOUT", "20")) + 5.0)
            raise ProviderError("timeout", "Перевищено час очікування відповіді моделі.", retryable=True, detail="mock timeout")
        if kind == "rate_limit":
            raise ProviderError(
                "rate_limit",
                "Перевищено ліміт запитів до моделі. Спробуйте пізніше.",
                retryable=True,
                retry_after=float(os.getenv("MOCK_RETRY_AFTER", "2")),
                detail="mock 429",
            )
        if kind == "auth":
            raise ProviderError("auth", "Помилка авторизації у провайдера моделі.", retryable=False, detail="mock 401")
        if kind == "bad_request":
            raise ProviderError("bad_request", "Запит відхилено провайдером моделі.", retryable=False, detail="mock 400")

        raise ProviderError("unavailable", "Сервіс моделі тимчасово недоступний.", retryable=True, detail=f"mock {kind}")

    def complete(self, request: Request) -> Result:
        start = time.monotonic()
        first_delay = int(os.getenv("MOCK_FIRST_DELAY_MS", str(FIRST_DELAY_MS))) / 1000.0
        time.sleep(first_delay)
        self._maybe_fail(request, mid_stream=False)

        text = _get_reply_text(request)
        elapsed = time.monotonic() - start
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in request.messages)
        comp_tokens = len(text.split())
        return Result(
            text=text,
            provider=self.name,
            model=request.model or self.model,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "total_tokens": prompt_tokens + comp_tokens,
            },
            finish_reason="stop",
            elapsed=elapsed,
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        first_delay = int(os.getenv("MOCK_FIRST_DELAY_MS", str(FIRST_DELAY_MS))) / 1000.0
        chunk_delay = int(os.getenv("MOCK_DELAY_MS", str(DELAY_MS))) / 1000.0

        time.sleep(first_delay)
        mid_fail = self._maybe_fail(request, mid_stream=True)

        text = _get_reply_text(request)
        parts = _split_chunks(text)
        fail_at = max(1, len(parts) // 2) if mid_fail == "mid_stream" else None

        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in request.messages)
        comp_tokens = len(text.split())

        for idx, part in enumerate(parts):
            if fail_at is not None and idx == fail_at:
                raise ProviderError(
                    "unavailable",
                    "Зʼєднання з моделлю обірвалося під час генерації.",
                    retryable=True,
                    detail="mock mid_stream disconnect",
                )
            if idx > 0 and chunk_delay > 0:
                time.sleep(chunk_delay)

            is_last = idx == len(parts) - 1
            usage = (
                {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                }
                if is_last
                else None
            )
            yield Chunk(text=part, usage=usage, finish_reason="stop" if is_last else None)
