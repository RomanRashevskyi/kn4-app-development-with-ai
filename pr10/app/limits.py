"""Обмеження частоти звертань до власного API (ковзне вікно)."""

import os
import threading
import time
from collections import deque

from dotenv import load_dotenv

load_dotenv()

PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
WINDOW_SECONDS = 60.0

_lock = threading.Lock()
_hits: dict[str, deque[float]] = {}


class RateLimited(Exception):
    """Ліміт вичерпано. `retry_after` — через скільки секунд пробувати."""

    def __init__(self, retry_after: float) -> None:
        super().__init__(f"ліміт вичерпано, повторіть через {retry_after:.0f} с")
        self.retry_after = retry_after


def settings() -> dict:
    """Чинні обмеження — для сторінки."""
    return {"per_minute": PER_MINUTE}


def acquire(client: str) -> None:
    """Зарахувати одне звертання клієнта або підняти `RateLimited`."""
    if PER_MINUTE <= 0:
        return

    now = time.monotonic()
    cutoff = now - WINDOW_SECONDS
    key = (client or "anonymous").strip()

    with _lock:
        q = _hits.setdefault(key, deque())
        while q and q[0] <= cutoff:
            q.popleft()

        if len(q) >= PER_MINUTE:
            retry_after = max(1.0, WINDOW_SECONDS - (now - q[0]))
            raise RateLimited(retry_after)

        q.append(now)
