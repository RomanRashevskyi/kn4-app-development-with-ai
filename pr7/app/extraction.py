"""Конвеєр обробки документа: від байтів файлу до рішення, що з ним робити.

Єдине місце, яке знає всі кроки послідовно: підготувати зображення
(`images.prepare`), вилучити поля (`llm.extract`), нормалізувати й перевірити їх
правилами (`rules.analyze`) і вирішити долю документа (`decide`). Учасники одне
про одного не знають: модуль зображень — про модель, модель — про правила,
правила — про веб-рівень.

Рішення — одне з трьох, і ухвалює його лише код:

* `reject` — це не рахунок на оплату (накладна, інше) або з документа нічого
  не взяти: відсутня половина й більше критичних полів;
* `review` — рахунок, але є хоч одна проблема рівня `error` (розбіжність
  IBAN чи кодів, арифметики, довідника, покупця, дат) або не вистачає
  критичного поля чи не вдалося визначити тип. Причини перелічено з
  вказівкою поля — «що саме перевірити», а не «перевірте документ»;
* `auto` — рахунок на оплату, усі критичні поля на місці й жодної помилки.
  Зауваження рівня `warning` (наприклад, інша написання назви при збіжних коді
  й IBAN) на `auto` не впливають, але показуються.

Чому модель і текст на зображенні не можуть зробити документ `auto`: рішення
читає лише `issues` і наявність полів; у схемі немає поля «затверджено», а
текст з документа, що потрапив у назву чи примітку, ніколи не інтерпретується.
Єдине, що від моделі впливає на рішення, — вона може *посилити* перевірку
(`unreadable_fields`, відсутнє значення), але не послабити.

У журнал пишуться лише рішення, імена правил і полів, розміри, час і токени —
без значень полів і без IBAN.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from . import images, llm, rules
from .rules import Issue

log = logging.getLogger("extraction")

# Скільки критичних полів може бути відсутнім, поки документ ще йде на перевірку
# людині; більше або стільки — `reject` (з документа нічого не взяти).
REJECT_MISSING_MIN = 5


class ExtractionError(Exception):
    """Збій, після якого рішення про документ немає. Статус і повідомлення — для веб-рівня."""

    def __init__(self, message: str, status_code: int = 500, kind: str = "error", retry_after: float | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.kind = kind
        self.retry_after = retry_after


@dataclass
class Result:
    """Результат конвеєра — те, з чим працює веб-рівень.

    `decision` — `auto`, `review` або `reject`; `reasons` — чому саме так.
    `document` — нормалізовані поля (суми — `Decimal`). `issues` — проблеми
    правил. `image` — розміри до й після підготовки. `elapsed` — час етапів
    (`prep_time`, `llm_time`, `rules_time`). `usage` — токени. `raw_response` —
    сира відповідь моделі (для `eval/`, на сторінку не йде).
    """

    decision: str
    reasons: list[str] = field(default_factory=list)
    document: dict | None = None
    issues: list[Issue] = field(default_factory=list)
    image: dict = field(default_factory=dict)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None
    raw_response: str | None = None
    attempts: int = 0


_IMAGE_STATUS = {"too_large": 413, "bad_config": 500}
_LLM_STATUS = {"timeout": 504, "rate_limit": 429, "auth": 503, "config": 503, "unavailable": 503,
               "no_vision": 503, "refused": 422, "truncated": 502, "invalid_response": 502, "bad_request": 502}
_LLM_TEXT = {
    "timeout": "Модель не відповіла вчасно. Спробуйте ще раз за хвилину.",
    "rate_limit": "Перевищено ліміт запитів до моделі. Спробуйте трохи пізніше.",
    "auth": "Сервіс моделі недоступний через помилку доступу — зверніться до адміністратора.",
    "unavailable": "Сервіс моделі тимчасово недоступний. Спробуйте пізніше.",
    "no_vision": "Обрана модель не приймає зображень — зверніться до адміністратора.",
    "refused": "Модель відмовилась обробляти цей знімок. Спробуйте інший файл або перезніміть документ.",
    "truncated": "Відповідь моделі обрізано (документ задовгий для ліміту токенів). Зверніться до адміністратора.",
    "invalid_response": "Модель повернула відповідь у неправильному форматі. Спробуйте ще раз.",
    "bad_request": "Сервіс моделі відхилив запит — зверніться до адміністратора.",
}


def decide(document: dict, issues: list[Issue]) -> tuple[str, list[str]]:
    """Вирішити долю документа за вилученими полями й знайденими проблемами.

    Повертає рішення і його причини. Не читає жодного вільного тексту з
    документа — лише тип, наявність критичних полів і `issues`.
    """
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    doc_type = document.get("doc_type")
    missing = rules.missing_critical(document)

    if doc_type in (rules.DOC_WAYBILL, rules.DOC_OTHER):
        return "reject", [f"Це не рахунок на оплату, а «{doc_type}»: документ не для оплати, у реєстр платежів не йде."]
    if len(missing) >= REJECT_MISSING_MIN:
        return "reject", [f"З документа не вдалося вилучити критичні дані: відсутні {len(missing)} із "
                          f"{len(rules.CRITICAL_FIELDS)} обовʼязкових полів ({', '.join(missing)})."]

    if errors or doc_type is None:
        reasons: list[str] = []
        for issue in errors:
            reasons.append(f"{issue.field}: {issue.message}")
        if not reasons:
            reasons.append("doc_type: не вдалося визначити тип документа")
        return "review", reasons

    reasons = ["Рахунок на оплату: усі обовʼязкові поля на місці, перевірки пройдено."]
    reasons += [f"Зауваження ({w.field}): {w.message}" for w in warnings]
    return "auto", reasons


def process(content: bytes, *, ask=None, today: date | None = None, prepare_options: dict | None = None) -> Result:
    """Обробити файл: підготувати → вилучити → перевірити → вирішити.

    `ask` підміняє виклик моделі (тести, повторний прогін `eval/` із кешу);
    `today` — дата для перевірки «не з майбутнього»; `prepare_options` —
    перевизначення `max_side` / `fmt` / `jpeg_quality` для експериментів.
    Піднімає `ExtractionError` зі статусом і повідомленням для користувача.
    """
    started = time.perf_counter()
    try:
        image = images.prepare(content, **(prepare_options or {}))
    except images.ImageError as exc:
        log.info("файл відхилено: %s", exc.kind)
        raise ExtractionError(exc.message, _IMAGE_STATUS.get(exc.kind, 422), exc.kind) from exc
    prep_time = time.perf_counter() - started

    started = time.perf_counter()
    try:
        extracted = (ask or llm.extract)(image)
    except llm.LLMError as exc:
        log.warning("збій моделі: %s", exc.kind)
        text = _LLM_TEXT.get(exc.kind) or (f"Мовна модель не налаштована: {exc.message}" if exc.kind == "config" else exc.message)
        raise ExtractionError(text, _LLM_STATUS.get(exc.kind, 502), exc.kind, exc.retry_after) from exc
    llm_time = time.perf_counter() - started

    started = time.perf_counter()
    analysis = rules.analyze(extracted["data"], today=today)
    decision, reasons = decide(analysis.document, analysis.issues)
    rules_time = time.perf_counter() - started

    log.info("рішення=%s; правила=%s; зображення %sx%s→%sx%s; токени=%s; час prep/llm/rules=%.2f/%.2f/%.3f",
             decision, ",".join(sorted({f"{i.rule}@{i.field}" for i in analysis.issues})) or "—",
             image.original["width"], image.original["height"], image.sent["width"], image.sent["height"],
             (extracted.get("usage") or {}).get("total_tokens"), prep_time, llm_time, rules_time)
    return Result(
        decision=decision, reasons=reasons, document=analysis.document, issues=analysis.issues,
        image={"original": image.original, "sent": image.sent, "notes": image.notes},
        model=extracted.get("model"),
        elapsed={"prep_time": prep_time, "llm_time": llm_time, "rules_time": rules_time},
        usage=extracted.get("usage"), raw_response=extracted.get("raw"), attempts=extracted.get("attempts", 1),
    )


def max_upload_bytes() -> int:
    """Скільки байтів веб-рівень має прочитати з завантаження (ліміт + 1)."""
    return images.MAX_FILE_BYTES + 1


def describe() -> dict:
    """Налаштування, які показує /api/status: чи є доступ до моделі й обмеження на файли."""
    ok, hint = llm.is_configured()
    return {"llm_configured": ok, "hint": hint, "model": llm.MODEL,
            "max_file_mb": images.MAX_FILE_SIZE_MB, "max_image_side": images.MAX_IMAGE_SIDE,
            "min_image": [images.MIN_IMAGE_SHORT_SIDE, images.MIN_IMAGE_LONG_SIDE],
            "image_format": images.IMAGE_FORMAT}


def jsonable(value):
    """Перетворити результат на JSON: `Decimal` → рядок (без втрати точності й без float)."""
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value
