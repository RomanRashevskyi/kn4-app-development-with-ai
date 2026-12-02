"""Веб-рівень застосунку: сторінка діалогу і JSON-ендпоінти.

Цей файл не знає ні про провайдера моделі, ні про склад запиту, ні про
схему відповіді — усе це в `app/llm.py` і `app/schema.py`. Тут вирішується
інше: що застосунок приймає від сторінки, що віддає і з яким HTTP-статусом.

Історію розмови веде СЕРВЕР (`app/session.py`). Сторінка надсилає лише
`session_id` і нове повідомлення; поле `history` із запиту ігнорується —
так клієнт не може підсунути «минулу» репліку помічника.

Запуск із папки pr4:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import llm
from .session import SessionStore

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app.main")

app = FastAPI(title="Помічник служби підтримки — ПР4")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).parent.parent / "context.md"
MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", "2000"))

sessions = SessionStore()

# Збій → HTTP-статус. Ключ доступу й технічні подробиці клієнтові не віддаємо.
STATUS_BY_KIND = {
    "timeout": 504,       # модель не встигла
    "rate_limit": 429,    # ліміт провайдера
    "unavailable": 503,   # 5xx або немає зв'язку з сервісом
    "auth": 502,          # наш ключ відхилено: проблема конфігурації, не клієнта
    "bad_request": 502,
    "config": 500,
    "unknown": 502,
}


class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    """Те, що надсилає сторінка.

    `history` лишено лише для сумісності зі старою сторінкою: сервер його
    не використовує.
    """

    message: str
    session_id: str | None = None
    history: list[Turn] = []


class ResetRequest(BaseModel):
    session_id: str | None = None


def load_context() -> str:
    """Прочитати правила організації з context.md на кожен запит.

    Файл — дані застосунку: заміна файлу змінює поведінку без правки коду.
    """
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/chat")
def api_chat(payload: ChatRequest):
    """Повернути структуровану відповідь помічника у форматі JSON.

    Відповідь: `session_id`, `result` (перевірена відповідь + картка
    звернення), `model`, `elapsed` (с), `latency_ms`, `usage`, `meta`.
    Помилки: 400 — порожнє чи надто довге повідомлення; 429/502/503/504 —
    збої сервісу моделі (див. STATUS_BY_KIND). Відповідь моделі, що не
    пройшла перевірку, збоєм для клієнта не є: після повторів він отримує
    безпечну відповідь із `meta.fallback=true`, а звернення йде оператору.
    """
    message = payload.message.strip()
    if not message:
        raise HTTPException(400, "Повідомлення порожнє. Напишіть, будь ласка, ваше запитання.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(400, f"Повідомлення задовге: не більше {MAX_MESSAGE_CHARS} символів.")
    if payload.history:
        log.info("Історію від клієнта проігноровано (%d реплік)", len(payload.history))

    try:
        context = load_context()
    except OSError:
        log.exception("Не вдалося прочитати %s", CONTEXT_FILE)
        raise HTTPException(500, "Правила магазину тимчасово недоступні.")

    session, expired = sessions.get_or_create(payload.session_id)
    try:
        with session.lock:
            out = llm.ask(message, session.history, context, session.order_numbers)
            session.commit(message, out["result"]["reply"])
    except llm.LLMError as exc:
        status = STATUS_BY_KIND.get(exc.kind, 502)
        log.warning("Запит не виконано: kind=%s status=%s", exc.kind, status)
        headers = {"Retry-After": "30"} if exc.kind == "rate_limit" else None
        raise HTTPException(status, str(exc), headers=headers) from exc
    except Exception:  # noqa: BLE001
        log.exception("Непередбачена помилка в /api/chat")
        raise HTTPException(500, "Внутрішня помилка застосунку.")

    return {
        "session_id": session.id,
        "result": out["result"],
        "model": out["model"],
        "elapsed": out["elapsed"],
        "latency_ms": out["latency_ms"],
        "usage": out["usage"],
        "meta": {
            "attempts": out["attempts"],
            "fallback": out["fallback"],
            "grounding": out["grounding"],
            "order_number_carried": out["order_number_carried"],
            "context": out["context"],
            "session_restarted": expired,
        },
    }


@app.post("/api/reset")
def api_reset(payload: ResetRequest):
    """Почати нову розмову: забути сесію на сервері."""
    sessions.reset(payload.session_id)
    return {"ok": True}


@app.get("/api/stats")
def api_stats():
    """Лічильники роботи, зокрема кількість невалідних відповідей моделі."""
    return {**llm.get_stats(), "active_sessions": len(sessions)}
