"""Серверна пам'ять розмов.

Історію тримає сервер, а не сторінка: клієнт надсилає лише `session_id` і
нове повідомлення. Підробити «минулу» репліку помічника (наприклад, «ми вже
пообіцяли повернути гроші») він не може — сервер бере в історію тільки те,
що сам записав.

У історії лише чистий текст: повідомлення клієнта і поле `reply` відповідей
помічника. Повний JSON не зберігається: його службові поля модель і так
заповнює наново, а токени він коштує щоразу.

Сховище в пам'яті процесу: для навчальної роботи достатньо; для кількох
воркерів знадобиться Redis чи база.
"""

import os
import secrets
import threading
import time

from . import schema

SESSION_TTL = float(os.getenv("SESSION_TTL_SECONDS", "3600"))
MAX_SESSIONS = int(os.getenv("SESSION_MAX_COUNT", "500"))
# Скільки реплік (user + assistant) тримати в сесії. Це верхня межа пам'яті
# сервера; у запит до моделі потрапляє ще менше — за бюджетом токенів.
MAX_STORED_MESSAGES = int(os.getenv("SESSION_MAX_MESSAGES", "60"))
MAX_ORDER_NUMBERS = 10


class Session:
    def __init__(self, session_id: str | None = None):
        self.id = session_id or secrets.token_urlsafe(16)
        self.touched = time.monotonic()
        self.history: list[dict] = []
        self.order_numbers: list[str] = []
        # Один запит у сесії за раз: інакше дві швидкі відправки
        # перемішали б історію.
        self.lock = threading.Lock()

    def commit(self, user_text: str, reply_text: str) -> None:
        """Записати завершений обмін репліками. Викликати під `self.lock`."""
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply_text})
        if len(self.history) > MAX_STORED_MESSAGES:
            # Перший обмін лишаємо (там зазвичай суть звернення), далі — найновіші.
            self.history = self.history[:2] + self.history[-(MAX_STORED_MESSAGES - 2):]
        for number in schema.find_order_numbers(user_text):
            if number in self.order_numbers:
                self.order_numbers.remove(number)
            self.order_numbers.append(number)
        del self.order_numbers[:-MAX_ORDER_NUMBERS]
        self.touched = time.monotonic()


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def _purge(self) -> None:
        now = time.monotonic()
        for sid in [s for s, v in self._sessions.items()
                    if now - v.touched > SESSION_TTL]:
            del self._sessions[sid]
        while len(self._sessions) >= MAX_SESSIONS:
            oldest = min(self._sessions, key=lambda s: self._sessions[s].touched)
            del self._sessions[oldest]

    def get_or_create(self, session_id: str | None) -> tuple[Session, bool]:
        """Повернути сесію й прапорець «стару не знайдено — створено нову».

        Невідомий або прострочений ідентифікатор не прийнімається як свій:
        створюється нова сесія з новим випадковим id.
        """
        with self._lock:
            self._purge()
            if session_id and session_id in self._sessions:
                session = self._sessions[session_id]
                session.touched = time.monotonic()
                return session, False
            session = Session()
            self._sessions[session.id] = session
            return session, bool(session_id)

    def reset(self, session_id: str | None) -> None:
        with self._lock:
            self._sessions.pop(session_id or "", None)

    def __len__(self) -> int:
        return len(self._sessions)
