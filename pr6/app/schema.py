"""Контракт відповіді моделі: що саме вона має повернути і як це
перевіряється.

Поля:

* `answer` — текст відповіді клієнтові; посилання на джерела в ньому
  стоять як `[1]`, `[2]`;
* `sources` — номери фрагментів контексту, на які відповідь спирається;
* `found` — чи відповідь підтверджена наданими фрагментами (хоча б
  частково). Заповнює модель, тож це лише *заява*; перевіряє її код у
  `app/rag.py`.

Схема описана JSON Schema й перевіряється власним невеликим
валідатором — без сторонніх пакетів. Додаткові поля в відповіді
ігноруються (схема для моделі їх забороняє, але зайве поле не причина
повторювати платний запит). Схема перевіряє лише *форму*; чи існують
названі номери й чи не «знайдено» без джерел — справа `app/rag.py`.
"""

import json
import re

MAX_ANSWER_CHARS = 4000


class SchemaError(ValueError):
    """Відповідь моделі не відповідає схемі; текст — пояснення для моделі й журналу."""


def output_schema() -> dict:
    """JSON Schema відповіді моделі (для `response_format` і перевірки)."""
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "Текст відповіді клієнтові з посиланнями [n]"},
            "sources": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Номери фрагментів контексту, на які спирається відповідь",
            },
            "found": {"type": "boolean", "description": "true, якщо відповідь (хоч частково) підтверджена фрагментами"},
        },
        "required": ["answer", "sources", "found"],
        "additionalProperties": False,
    }


def _extract_json(raw: str) -> str:
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith("{") and "{" in text and "}" in text:
        text = text[text.index("{"): text.rindex("}") + 1]
    return text


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі; повернути `{"answer", "sources", "found"}`.

    Піднімає `SchemaError` із поясненням, що саме не так.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise SchemaError("порожня відповідь: очікувався JSON-обʼєкт")
    try:
        data = json.loads(_extract_json(raw))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"відповідь не є коректним JSON ({exc.msg}, позиція {exc.pos})") from exc
    if not isinstance(data, dict):
        raise SchemaError("очікувався JSON-обʼєкт, а не " + type(data).__name__)

    schema = output_schema()
    missing = [k for k in schema["required"] if k not in data]
    if missing:
        raise SchemaError("відсутні обовʼязкові поля: " + ", ".join(missing))

    answer = data["answer"]
    if not isinstance(answer, str) or not answer.strip():
        raise SchemaError("поле answer має бути непорожнім рядком")
    if len(answer) > MAX_ANSWER_CHARS:
        raise SchemaError(f"поле answer задовге (понад {MAX_ANSWER_CHARS} символів)")

    found = data["found"]
    if not isinstance(found, bool):
        raise SchemaError("поле found має бути true або false (булеве значення)")

    sources = data["sources"]
    if not isinstance(sources, list):
        raise SchemaError("поле sources має бути масивом цілих чисел")
    clean: list[int] = []
    for item in sources:
        if isinstance(item, bool) or not isinstance(item, int):
            raise SchemaError(f"у sources мають бути цілі числа, а не {item!r}")
        if item not in clean:
            clean.append(item)
    return {"answer": answer.strip(), "sources": clean, "found": found}
