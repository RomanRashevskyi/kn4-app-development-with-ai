"""Денний ліміт витрат: скільки застосунок може витратити за добу."""

import datetime
import json
import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DAILY_USD = float(os.getenv("BUDGET_DAILY_USD", "1.00"))
WARN_AT = float(os.getenv("BUDGET_WARN_AT", "0.8"))
BUDGET_FILE = os.getenv("BUDGET_FILE", "state/budget.json")

_log = logging.getLogger("app.budget")
_lock = threading.Lock()


class BudgetExceeded(Exception):
    """Денний ліміт вичерпано."""

    def __init__(self, spent: float, limit: float, resets_at: str) -> None:
        super().__init__(
            f"денний ліміт витрат {limit:.2f} $ вичерпано (витрачено {spent:.4f} $); "
            f"відновиться {resets_at}"
        )
        self.spent = spent
        self.limit = limit
        self.resets_at = resets_at


def settings() -> dict:
    """Чинні налаштування — для сторінки."""
    return {"daily_usd": DAILY_USD, "warn_at": WARN_AT, "file": BUDGET_FILE}


def _today_and_reset() -> tuple[str, str]:
    now = datetime.datetime.now().astimezone()
    day = now.date().isoformat()
    tomorrow = datetime.datetime.combine(
        now.date() + datetime.timedelta(days=1),
        datetime.time.min,
        tzinfo=now.tzinfo,
    )
    return day, tomorrow.isoformat(timespec="seconds")


def _load_unlocked() -> dict:
    today, _ = _today_and_reset()
    path = Path(BUDGET_FILE)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("day") == today:
                return {"day": today, "spent": float(data.get("spent", 0.0)), "warned": bool(data.get("warned", False))}
        except Exception:
            pass
    return {"day": today, "spent": 0.0, "warned": False}


def _save_unlocked(state: dict) -> None:
    path = Path(BUDGET_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def check(expected_cost: float | None = None) -> None:
    """Переконатися, що платний виклик ще дозволений; інакше підняти `BudgetExceeded`."""
    if DAILY_USD <= 0:
        return
    with _lock:
        state = _load_unlocked()
        _, resets_at = _today_and_reset()
        projected = state["spent"] + float(expected_cost or 0.0)
        if state["spent"] >= DAILY_USD or (expected_cost and projected > DAILY_USD):
            raise BudgetExceeded(state["spent"], DAILY_USD, resets_at)


def record(cost: float | None) -> None:
    """Зарахувати вартість виконаного звертання до витрат дня."""
    if cost is None or cost <= 0:
        return
    with _lock:
        state = _load_unlocked()
        state["spent"] = round(state["spent"] + float(cost), 6)
        if DAILY_USD > 0 and not state["warned"] and state["spent"] >= DAILY_USD * WARN_AT:
            state["warned"] = True
            _log.warning(
                "budget.warning",
                extra={"spent": state["spent"], "limit": DAILY_USD, "warn_at": WARN_AT},
            )
        _save_unlocked(state)


def status() -> dict:
    """Стан для `GET /api/usage` і сторінки."""
    with _lock:
        state = _load_unlocked()
        today, resets_at = _today_and_reset()
        spent = round(state["spent"], 6)
        remaining = round(max(0.0, DAILY_USD - spent), 6)
        return {
            "day": today,
            "spent": spent,
            "limit": DAILY_USD,
            "remaining": remaining,
            "warning": DAILY_USD > 0 and spent >= DAILY_USD * WARN_AT,
            "exceeded": DAILY_USD > 0 and spent >= DAILY_USD,
            "resets_at": resets_at,
        }
