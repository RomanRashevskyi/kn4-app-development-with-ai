"""Контракт відповіді помічника: що саме модель має повернути і як це
перевіряється.

Схема описана pydantic-моделлю `SupportReply`; JSON Schema для моделі
генерується з неї (`output_schema`), а перевірка того, що повернулося,
робиться тією самою моделлю (`parse_response`). Тож опис і перевірка не
можуть розійтися.

Рішення, які тут закладено:

* Модель заповнює п'ять полів: `reply`, `topic`, `grounded_in_rules`,
  `needs_clarification`, `order_number`. Усі обов'язкові (також
  `order_number`: «не названо» — це явний `null`, а не пропущене поле).
* Рішення «передати оператору» модель НЕ приймає. `escalate_to_operator`
  обчислюється кодом за іншими полями (`should_escalate`). Оскільки
  `extra="forbid"`, спроба моделі самій надіслати таке поле — це
  помилка валідації.
* Так само `department` (відділ) виводиться з `topic` таблицею в коді.
* Схема перевіряє форму. Зміст частково перевіряє код: мова відповіді,
  номер замовлення має зустрічатися в повідомленнях клієнта, числа у
  відповіді мають мати джерело (`unsupported_numbers`).
"""

import json
import os
import re
from enum import Enum
from typing import Annotated

from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    computed_field,
    field_validator,
)

load_dotenv()

# Формат номера замовлення береться з context.md («шість цифр»). Кількість
# цифр — налаштування, щоб зміна правил не вимагала правки коду.
ORDER_NUMBER_DIGITS = int(os.getenv("ORDER_NUMBER_DIGITS", "6"))
ORDER_NUMBER_PATTERN = rf"^\d{{{ORDER_NUMBER_DIGITS}}}$"
_ORDER_NUMBER_FINDER = re.compile(rf"(?<!\d)\d{{{ORDER_NUMBER_DIGITS}}}(?!\d)")

REPLY_MAX_CHARS = int(os.getenv("REPLY_MAX_CHARS", "1200"))


class Topic(str, Enum):
    """Фіксований перелік тем: за ним звернення передається відділу."""

    order_status = "order_status"
    delivery = "delivery"
    payment = "payment"
    returns_refunds = "returns_refunds"
    warranty = "warranty"
    product_info = "product_info"
    complaint = "complaint"
    other = "other"


# Маршрутизація: тема → відділ. Це дані застосунку, а не рішення моделі.
DEPARTMENTS = {
    Topic.order_status: "Відділ обробки замовлень",
    Topic.delivery: "Служба доставки",
    Topic.payment: "Фінансовий відділ",
    Topic.returns_refunds: "Відділ повернень",
    Topic.warranty: "Гарантійний відділ",
    Topic.product_info: "Консультанти з товарів",
    Topic.complaint: "Відділ претензій",
    Topic.other: "Загальна підтримка",
}

# Підказки для системної інструкції: коли яку тему обирати.
TOPIC_HINTS = {
    Topic.order_status: "статус, скасування, склад або підтвердження замовлення",
    Topic.delivery: "строки та вартість доставки, відправлення",
    Topic.payment: "способи й умови оплати",
    Topic.returns_refunds: "повернення товару, повернення коштів",
    Topic.warranty: "гарантійний строк і гарантійні випадки",
    Topic.product_info: "характеристики, наявність, ціни товарів",
    Topic.complaint: "скарга чи претензія на роботу магазину, служби або "
                     "персоналу, вимога керівника; звичайне питання про "
                     "повернення чи гарантію скаргою НЕ є",
    Topic.other: "усе інше: вітання, незрозумілий ввід, питання поза "
                 "темами магазину",
}

OrderNumber = Annotated[str, StringConstraints(pattern=ORDER_NUMBER_PATTERN)]


def should_escalate(topic: Topic, grounded_in_rules: bool,
                    needs_clarification: bool) -> bool:
    """Правило передачі оператору. Чиста функція — її легко тестувати.

    Оператору передаємо, якщо:
    * скарга (`complaint`) — її не вирішують за правилами;
    * правила не містять відповіді (`grounded_in_rules=False`), і при цьому
      помічник не просто просить уточнити (`needs_clarification=False`):
      клієнт чекає на відповідь, якої в нас немає.
    """
    if topic == Topic.complaint:
        return True
    return (not grounded_in_rules) and (not needs_clarification)


class SupportReply(BaseModel):
    """Відповідь помічника, придатна для програмної обробки."""

    model_config = ConfigDict(extra="forbid", strict=True,
                              str_strip_whitespace=True)

    reply: str = Field(
        min_length=1,
        max_length=REPLY_MAX_CHARS,
        description="Текст відповіді клієнтові українською, без Markdown.",
    )
    topic: Topic = Field(
        description="Тема звернення з фіксованого переліку.",
    )
    grounded_in_rules: bool = Field(
        description="true, лише якщо кожне твердження у reply прямо "
                    "випливає з правил магазину; false, якщо правила "
                    "про це мовчать.",
    )
    needs_clarification: bool = Field(
        description="true, якщо запит неоднозначний або бракує даних, і "
                    "reply містить уточнювальне запитання.",
    )
    order_number: OrderNumber | None = Field(
        description=f"Номер замовлення ({ORDER_NUMBER_DIGITS} цифр), який "
                    "клієнт сам назвав у цій розмові; інакше null.",
    )

    @field_validator("reply")
    @classmethod
    def _reply_is_ukrainian(cls, value: str) -> str:
        """Поведінкова перевірка: відповідь має бути кирилицею."""
        letters = [ch for ch in value if ch.isalpha()]
        cyrillic = sum(1 for ch in letters if "\u0400" <= ch <= "\u04ff")
        if not letters or cyrillic / len(letters) < 0.5:
            raise ValueError("reply має бути українською мовою")
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def escalate_to_operator(self) -> bool:
        """Рішення коду, а не моделі."""
        return should_escalate(self.topic, self.grounded_in_rules,
                               self.needs_clarification)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def department(self) -> str:
        """Відділ, якому йде звернення (виведено з `topic`)."""
        return DEPARTMENTS[self.topic]

    def to_llm_dict(self) -> dict:
        """Лише ті поля, які заповнює модель (для прикладів в інструкції)."""
        data = self.model_dump(mode="json")
        return {k: v for k, v in data.items() if k in type(self).model_fields}


class SchemaValidationError(ValueError):
    """Відповідь моделі не пройшла перевірку. Текст помилки пояснює, що
    саме не так, і використовується у повторному запиті до моделі."""

    def __init__(self, problems: str, raw: str = ""):
        super().__init__(problems)
        self.problems = problems
        self.raw = raw


# ---------------------------------------------------------------- JSON Schema

def _inline_refs(node, defs: dict):
    """Підставити `$ref` їхніми визначеннями й прибрати службові `title`."""
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        target = defs[node["$ref"].rsplit("/", 1)[-1]]
        extra = {k: v for k, v in node.items() if k != "$ref"}
        return _inline_refs({**target, **extra}, defs)
    return {
        key: _inline_refs(value, defs)
        for key, value in node.items()
        if not (key == "title" and isinstance(value, str)) and key != "$defs"
    }


def _strip_keys(node, keys: frozenset):
    if isinstance(node, list):
        return [_strip_keys(item, keys) for item in node]
    if isinstance(node, dict):
        return {k: _strip_keys(v, keys) for k, v in node.items() if k not in keys}
    return node


def output_schema() -> dict:
    """Повна JSON Schema відповіді (згенерована з pydantic-моделі).

    Лише поля, які заповнює модель: обчислювані (`escalate_to_operator`,
    `department`) — режим `validation` їх не містить. `additionalProperties:
    false` походить від `extra="forbid"`.
    """
    raw = SupportReply.model_json_schema(mode="validation")
    return _inline_refs(raw, raw.get("$defs", {}))


# Ключові слова, які OpenAI-сумісні провайдери (зокрема Gemini) часто не
# приймають у `response_format`. Повну перевірку все одно робить наш код.
_PROVIDER_UNSUPPORTED = frozenset(
    {"additionalProperties", "pattern", "minLength", "maxLength"}
)


def provider_schema() -> dict:
    """Спрощена схема для `response_format`; суворий варіант — `output_schema`."""
    return _strip_keys(output_schema(), _PROVIDER_UNSUPPORTED)


# ------------------------------------------------------------------ валідація

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)\s*```", re.DOTALL)


def extract_json(raw: str) -> str:
    """Запасний парсер: дістати JSON-об'єкт із відповіді, навіть якщо
    провайдер обгорнув його в огорожу ``` або додав пояснення довкола."""
    text = (raw or "").strip()
    if not text:
        raise SchemaValidationError("відповідь порожня", raw or "")
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise SchemaValidationError(
                "у відповіді немає JSON-об'єкта", raw)
        text = text[start:end + 1]
    return text


def format_errors(exc: ValidationError) -> str:
    """Стислий опис помилок pydantic без значень (вони можуть бути довгими)."""
    parts = []
    for err in exc.errors():
        where = ".".join(str(x) for x in err.get("loc", ())) or "<корінь>"
        parts.append(f"{where}: {err.get('msg', 'помилка')}")
    return "; ".join(parts[:6])


def find_order_numbers(text: str) -> list[str]:
    """Усі номери замовлень у тексті (у порядку появи, без повторів)."""
    seen: list[str] = []
    for match in _ORDER_NUMBER_FINDER.findall(text or ""):
        if match not in seen:
            seen.append(match)
    return seen


def parse_response(raw: str, user_text: str | None = None) -> SupportReply:
    """Розібрати й перевірити сиру відповідь моделі.

    `user_text` — усе, що клієнт писав у цій розмові. Якщо його передано,
    додатково перевіряється, що `order_number` справді зустрічається в
    повідомленнях клієнта: схема цього не знає, а модель може вигадати номер.
    """
    text = extract_json(raw)
    try:
        reply = SupportReply.model_validate_json(text)
    except ValidationError as exc:
        raise SchemaValidationError(format_errors(exc), raw) from exc

    if user_text is not None and reply.order_number is not None:
        if reply.order_number not in find_order_numbers(user_text):
            raise SchemaValidationError(
                f"order_number «{reply.order_number}» клієнт не називав; "
                "став null, якщо номера в розмові немає", raw)
    return reply


def validate(raw: str, user_text: str | None = None) -> dict:
    """Перевірити сиру відповідь і повернути звичайний словник.

    Підіймає `SchemaValidationError`, якщо відповідь не відповідає схемі.
    У словнику є й обчислювані поля (`escalate_to_operator`, `department`).
    """
    return parse_response(raw, user_text).model_dump(mode="json")


def fallback_reply(order_number: str | None = None) -> SupportReply:
    """Безпечна відповідь, коли модель не дала валідного результату.

    Нічого не стверджує, не ґрунтується на правилах і за правилом
    `should_escalate` автоматично йде оператору.
    """
    return SupportReply(
        reply=("Вибачте, не вдалося сформувати надійну відповідь. Я передам "
               "ваше звернення оператору служби підтримки."),
        topic=Topic.other,
        grounded_in_rules=False,
        needs_clarification=False,
        order_number=order_number,
    )


# ----------------------------------------------- перевірка «ґрунтованості» числами

_THOUSANDS_SPACE = re.compile(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s+")


def _numbers(text: str, drop_list_markers: bool = False) -> set[str]:
    if drop_list_markers:
        text = _LIST_MARKER.sub("", text)
    return set(re.findall(r"\d+", _THOUSANDS_SPACE.sub("", text)))


def unsupported_numbers(reply: str, *sources: str) -> list[str]:
    """Числа з відповіді, яких немає в жодному з джерел (правила, слова клієнта).

    Це дешева детермінована перевірка поля `grounded_in_rules`: модель може
    поставити «ґрунтується на правилах» біля вигаданого строку чи суми, а
    вигадане число видно одразу. Нечислові вигадки вона не ловить.
    """
    allowed: set[str] = set()
    for source in sources:
        allowed |= _numbers(source or "")
    return sorted(_numbers(reply, drop_list_markers=True) - allowed, key=int)


def schema_json(indent: int | None = 2) -> str:
    return json.dumps(output_schema(), ensure_ascii=False, indent=indent)
