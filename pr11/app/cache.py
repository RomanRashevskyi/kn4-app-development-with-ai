"""Кеш відповідей: однакове питання — одна оплата."""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

from .providers.base import Request, Result

load_dotenv()

ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
TTL_SECONDS = float(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
CACHE_FILE = os.getenv("CACHE_FILE", "state/cache.json")

_lock = threading.Lock()
_store: dict[str, dict] = {}
_loaded = False
_stats = {"hits": 0, "misses": 0, "bypassed": 0}


def settings() -> dict:
    """Чинні налаштування — для сторінки й журналу."""
    return {
        "enabled": ENABLED,
        "ttl_seconds": TTL_SECONDS,
        "max_entries": MAX_ENTRIES,
        "file": CACHE_FILE or None,
    }


def _load_unlocked() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    if not CACHE_FILE:
        return
    path = Path(CACHE_FILE)
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            _store.update(data)
    except Exception:
        pass


def _save_unlocked() -> None:
    if not CACHE_FILE:
        return
    path = Path(CACHE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_store, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _prune_unlocked(now: float) -> None:
    expired = [k for k, v in _store.items() if now - float(v.get("ts", 0)) > TTL_SECONDS]
    for k in expired:
        _store.pop(k, None)
    if len(_store) > MAX_ENTRIES:
        ordered = sorted(_store.items(), key=lambda kv: float(kv[1].get("ts", 0)))
        for k, _ in ordered[: len(_store) - MAX_ENTRIES]:
            _store.pop(k, None)


def make_key(request: Request, prompt_version: str) -> str:
    """Канонічний SHA-256 ключ з усього, що впливає на відповідь."""
    payload = {
        "provider": os.getenv("LLM_PROVIDER", "openai"),
        "model": request.model or os.getenv("LLM_MODEL") or "",
        "prompt_version": prompt_version,
        "messages": request.messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def record_bypass() -> None:
    with _lock:
        _stats["bypassed"] += 1


def get(key: str) -> Result | None:
    """Результат за ключем, якщо він є й не прострочений; інакше `None`."""
    if not ENABLED:
        return None
    now = time.time()
    with _lock:
        _load_unlocked()
        entry = _store.get(key)
        if not entry or (now - float(entry.get("ts", 0)) > TTL_SECONDS):
            if entry:
                _store.pop(key, None)
                _save_unlocked()
            _stats["misses"] += 1
            return None
        _stats["hits"] += 1
        data = entry["result"]
        return Result(
            text=data.get("text", ""),
            provider=data.get("provider", "cache"),
            model=data.get("model", ""),
            usage=data.get("usage"),
            finish_reason=data.get("finish_reason"),
            elapsed=0.0,
        )


def put(key: str, result: Result) -> None:
    """Зберегти результат у кеш (не зберігає порожній текст)."""
    if not ENABLED or not result.text:
        return
    now = time.time()
    with _lock:
        _load_unlocked()
        _store[key] = {
            "ts": now,
            "result": {
                "text": result.text,
                "provider": result.provider,
                "model": result.model,
                "usage": result.usage,
                "finish_reason": result.finish_reason,
            },
        }
        _prune_unlocked(now)
        _save_unlocked()


def stats() -> dict:
    """Лічильники для `GET /api/usage` і сторінки."""
    with _lock:
        _load_unlocked()
        _prune_unlocked(time.time())
        return {
            "hits": _stats["hits"],
            "misses": _stats["misses"],
            "bypassed": _stats["bypassed"],
            "entries": len(_store),
        }
