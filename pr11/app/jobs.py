"""Фонові задачі: чернетка генерується не в HTTP-запиті, а окремо."""

import datetime
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

from . import drafting, gateway
from .providers.base import ProviderError

# Статуси, після яких подій більше не буде.
TERMINAL = {"done", "failed", "cancelled"}


class DraftNotFound(Exception):
    """Чернетку з таким id не знайдено."""


class DraftAlreadyFinished(Exception):
    """Чернетка вже перебуває в кінцевому статусі."""


@dataclass
class Draft:
    """Стан однієї чернетки — те, що зберігається в реєстрі і йде на
    сторінку як знімок."""

    draft_id: str
    request_id: str
    client: str
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


_drafts: dict[str, Draft] = {}
_order: list[str] = []
_cancel_flags: dict[str, threading.Event] = {}
_lock = threading.Lock()
_changed = threading.Condition(_lock)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def new_draft(request_id: str, client: str) -> Draft:
    """Створити чернетку зі статусом `queued` і зареєструвати її.
    Роботу не запускає — це справа `start`."""
    draft = Draft(
        draft_id=uuid.uuid4().hex[:8],
        request_id=request_id,
        client=client,
        created_at=_now(),
        updated_at=_now(),
    )
    with _lock:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
        _cancel_flags[draft.draft_id] = threading.Event()
    return draft


def get(draft_id: str) -> Draft | None:
    with _lock:
        return _drafts.get(draft_id)


def list_drafts(limit: int = 50) -> list[Draft]:
    """Чернетки, нові першими."""
    with _lock:
        return [_drafts[i] for i in _order[:limit]]


def emit(draft: Draft, event: str, data: dict | None = None) -> None:
    """Додати подію до журналу чернетки й розбудити підписників."""
    with _changed:
        draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
        draft.updated_at = _now()
        _changed.notify_all()


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    """Віддавати події чернетки, починаючи з номера `since + 1`."""
    while True:
        with _changed:
            draft = _drafts.get(draft_id)
            if draft is None:
                return
            pending = draft.events[since:]
            if not pending:
                if draft.status in TERMINAL:
                    return
                _changed.wait(timeout=heartbeat)
                pending = draft.events[since:]
        if not pending:
            yield None
            continue
        for event in pending:
            yield event
        since += len(pending)


def _run_job(draft: Draft, sample: dict, cancel_event: threading.Event) -> None:
    """Фоновий потік виконання однієї чернетки."""
    started_at = time.monotonic()
    first_token_at: float | None = None

    with _changed:
        if draft.status in TERMINAL or cancel_event.is_set():
            draft.status = "cancelled"
            draft.events.append({"id": len(draft.events) + 1, "event": "cancelled", "data": {}})
            draft.updated_at = _now()
            _changed.notify_all()
            return
        draft.status = "running"
        draft.events.append(
            {"id": len(draft.events) + 1, "event": "status", "data": {"status": "running"}}
        )
        draft.updated_at = _now()
        _changed.notify_all()

    def on_delta(chunk_text: str) -> None:
        nonlocal first_token_at
        if cancel_event.is_set():
            return
        now = time.monotonic()
        with _changed:
            if draft.status in TERMINAL or cancel_event.is_set():
                return
            if first_token_at is None:
                first_token_at = now - started_at
                draft.elapsed["first_token"] = round(first_token_at, 3)
            draft.text += chunk_text
            draft.events.append(
                {"id": len(draft.events) + 1, "event": "delta", "data": {"text": chunk_text}}
            )
            draft.updated_at = _now()
            _changed.notify_all()

    def on_status(info: dict) -> None:
        with _changed:
            if draft.status in TERMINAL:
                return
            if "attempt" in info:
                draft.attempts = max(draft.attempts, int(info["attempt"]))
            if "provider" in info:
                draft.provider = str(info["provider"])
            if "fallback" in info:
                draft.fallback = bool(info["fallback"])
            payload = {"status": "running", **info}
            draft.events.append(
                {"id": len(draft.events) + 1, "event": "status", "data": payload}
            )
            draft.updated_at = _now()
            _changed.notify_all()

    try:
        request = drafting.build_request(sample)
        result = gateway.generate(
            request=request,
            on_delta=on_delta,
            on_status=on_status,
            is_cancelled=cancel_event.is_set,
        )
        total_elapsed = round(time.monotonic() - started_at, 3)
        warnings = drafting.check(result.text, sample)

        with _changed:
            if draft.status in TERMINAL or cancel_event.is_set():
                if draft.status != "cancelled":
                    draft.status = "cancelled"
                    draft.events.append(
                        {"id": len(draft.events) + 1, "event": "cancelled", "data": {}}
                    )
                    draft.updated_at = _now()
                    _changed.notify_all()
                return

            draft.status = "done"
            draft.text = result.text or draft.text
            draft.provider = result.provider
            draft.model = result.model
            draft.usage = result.usage
            draft.elapsed["total"] = total_elapsed
            if first_token_at is None:
                draft.elapsed["first_token"] = total_elapsed
            draft.warnings = warnings
            draft.events.append(
                {
                    "id": len(draft.events) + 1,
                    "event": "done",
                    "data": {
                        "text": draft.text,
                        "provider": draft.provider,
                        "model": draft.model,
                        "usage": draft.usage,
                        "elapsed": draft.elapsed,
                        "attempts": draft.attempts,
                        "fallback": draft.fallback,
                        "warnings": draft.warnings,
                    },
                }
            )
            draft.updated_at = _now()
            _changed.notify_all()

    except ProviderError as err:
        total_elapsed = round(time.monotonic() - started_at, 3)
        with _changed:
            if draft.status in TERMINAL:
                return
            if err.kind == "cancelled" or cancel_event.is_set():
                draft.status = "cancelled"
                draft.elapsed["total"] = total_elapsed
                draft.events.append(
                    {"id": len(draft.events) + 1, "event": "cancelled", "data": {}}
                )
            else:
                draft.status = "failed"
                draft.elapsed["total"] = total_elapsed
                draft.error = {
                    "kind": err.kind,
                    "message": err.message,
                    "retryable": err.retryable,
                }
                draft.events.append(
                    {"id": len(draft.events) + 1, "event": "error", "data": draft.error}
                )
            draft.updated_at = _now()
            _changed.notify_all()

    except Exception:
        total_elapsed = round(time.monotonic() - started_at, 3)
        with _changed:
            if draft.status in TERMINAL:
                return
            draft.status = "failed"
            draft.elapsed["total"] = total_elapsed
            draft.error = {
                "kind": "unknown",
                "message": "Сталася непередбачена внутрішня помилка під час генерації чернетки.",
                "retryable": True,
            }
            draft.events.append(
                {"id": len(draft.events) + 1, "event": "error", "data": draft.error}
            )
            draft.updated_at = _now()
            _changed.notify_all()


def start(sample: dict, client: str, *, fresh: bool = False) -> Draft:
    """Створити чернетку для звернення `sample` і запустити генерацію у фоні."""
    draft = new_draft(request_id=sample["id"], client=client)
    with _lock:
        cancel_event = _cancel_flags[draft.draft_id]

    worker = threading.Thread(
        target=_run_job,
        args=(draft, sample, cancel_event),
        name=f"draft-{draft.draft_id}",
        daemon=True,
    )
    worker.start()
    return draft


def cancel(draft_id: str) -> Draft:
    """Попросити фонову роботу зупинитися."""
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise DraftNotFound(f"Чернетку {draft_id} не знайдено.")
        if draft.status in TERMINAL:
            raise DraftAlreadyFinished(f"Чернетка {draft_id} уже завершена ({draft.status}).")

        flag = _cancel_flags.get(draft_id)
        if flag is not None:
            flag.set()

        draft.status = "cancelled"
        draft.events.append({"id": len(draft.events) + 1, "event": "cancelled", "data": {}})
        draft.updated_at = _now()
        _changed.notify_all()
        return draft
