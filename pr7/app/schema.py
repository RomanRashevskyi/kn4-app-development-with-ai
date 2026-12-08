"""Контракт відповіді моделі: які поля вона має повернути й як це
перевіряється.

Схема — домовленість між моделлю та рештою застосунку; від провайдера вона не
залежить. `app/rules.py` і `app/extraction.py` працюють лише з тим, що пройшло
перевірку тут. Схема перевіряє ФОРМУ (типи, список позицій, null); чи справжній
IBAN і чи сходиться сума — зміст, його перевіряє `app/rules.py`.

Поля (усі обовʼязкові в JSON, але кожне може бути `null`):

* `doc_type` — «рахунок на оплату», «накладна» або «інше» (рядок; відповідність
  нормалізує `rules.py`);
* `invoice_number`, `invoice_date`, `due_date` — номер, дата рахунку й строк дії
  (`null`, якщо строку в документі немає);
* `supplier_name`, `supplier_code` (ЄДРПОУ або РНОКПП), `supplier_iban`;
* `buyer_name`, `buyer_code`;
* `items` — список позицій: `name`, `unit`, `quantity`, `price`, `total`;
* `subtotal_without_vat`, `vat_amount`, `total_amount` — разом без ПДВ, ПДВ, усього;
* `unreadable_fields` — імена полів, які на знімку Є, але прочитати їх не
  вдалося (відрізняється від «немає в документі» → `null` без позначки). Це
  заява моделі, їй не довіряють як доказу правильності, але вона може лише
  посилити перевірку: код, побачивши її, відправляє документ людині.

Рішення:

* **Значення — як надруковано, нормалізує код.** Дати, суми й IBAN модель
  повертає рядками такими, як вони на знімку («3 вересня 2026 р.», «12 570,00»);
  у `Decimal`, `YYYY-MM-DD` і IBAN без пробілів їх перетворює детерміновано
  `rules.normalize` — так модель не має ще одного місця, де помилитись.
* **Числа JSON не стають `float`.** Якщо модель все ж поверне суму числом,
  `validate` читає JSON із `parse_float=Decimal`, тож `0.1` лишається
  `Decimal("0.1")`, а не 0.1000000000000000055….
* **Поля без значення — `null`**, порожній рядок і «—» теж стають `None`.
  Відсутній ключ трактується як `null` (відсутнє не вигадується); зайві ключі
  ігноруються — у схемі немає поля, через яке документ міг би повідомити
  «затверджено».

Схема описана JSON Schema й перевіряється власним валідатором — без залежностей
(перенести на pydantic-модель механічно: ті самі поля й типи).
"""

import json
import re
from decimal import Decimal

TEXT_FIELDS = ("doc_type", "invoice_number", "invoice_date", "due_date", "supplier_name", "supplier_code",
               "supplier_iban", "buyer_name", "buyer_code")
AMOUNT_FIELDS = ("subtotal_without_vat", "vat_amount", "total_amount")
ITEM_TEXT_FIELDS = ("name", "unit")
ITEM_AMOUNT_FIELDS = ("quantity", "price", "total")
ALL_FIELDS = TEXT_FIELDS + ("items",) + AMOUNT_FIELDS
DOC_TYPES = ("рахунок на оплату", "накладна", "інше")
MAX_ITEMS = 200
MAX_TEXT = 500
_EMPTY_MARKS = {"", "-", "—", "–", "null", "none", "n/a", "н/д"}


class SchemaError(ValueError):
    """Відповідь моделі не відповідає схемі; текст — пояснення для журналу й повтору."""


def output_schema() -> dict:
    """JSON Schema відповіді моделі (для `response_format` і для перевірки)."""
    text = {"type": ["string", "null"]}
    amount = {"type": ["string", "number", "null"]}
    item = {
        "type": "object",
        "properties": {"name": text, "unit": text, "quantity": amount, "price": amount, "total": amount},
        "required": list(ITEM_TEXT_FIELDS + ITEM_AMOUNT_FIELDS),
        "additionalProperties": False,
    }
    properties = {name: text for name in TEXT_FIELDS}
    properties["doc_type"] = {"type": ["string", "null"], "description": " | ".join(DOC_TYPES)}
    properties["items"] = {"type": "array", "items": item}
    properties.update({name: amount for name in AMOUNT_FIELDS})
    properties["unreadable_fields"] = {"type": "array", "items": {"type": "string", "enum": list(ALL_FIELDS)}}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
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


def _text(value, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, str):
        # число замість рядка (наприклад, код без лапок) — приймаємо як текст, але не bool/обʼєкти
        if isinstance(value, (int, Decimal)) and not isinstance(value, bool):
            value = str(value)
        else:
            raise SchemaError(f"поле {name} має бути рядком або null, а не {type(value).__name__}")
    value = value.strip()
    if value.casefold() in _EMPTY_MARKS:
        return None
    if len(value) > MAX_TEXT:
        raise SchemaError(f"поле {name} задовге (понад {MAX_TEXT} символів)")
    return value


def _amount(value, name: str):
    """Сума/кількість: `Decimal`/`int` лишаються, рядок — рядком (розбере `rules`)."""
    if value is None:
        return None
    if isinstance(value, bool) or isinstance(value, (list, dict)):
        raise SchemaError(f"поле {name} має бути рядком, числом або null, а не {type(value).__name__}")
    if isinstance(value, float):          # не мало б статися (parse_float=Decimal), але не втрачаємо точність
        return Decimal(repr(value))
    if isinstance(value, (Decimal, int)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        return None if stripped.casefold() in _EMPTY_MARKS else stripped[:MAX_TEXT]
    raise SchemaError(f"поле {name} має неприпустимий тип {type(value).__name__}")


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі й повернути дані, яким можна довіряти структурно.

    Повертає словник з усіма полями схеми: текстові — `str | None`, суми й
    кількості — `str | int | Decimal | None` (як їх повернула модель),
    `items` — список словників, `unreadable_fields` — список імен.
    Піднімає `SchemaError` із поясненням, що саме не так.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise SchemaError("порожня відповідь: очікувався JSON-обʼєкт")
    try:
        data = json.loads(_extract_json(raw), parse_float=Decimal)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"відповідь не є коректним JSON ({exc.msg}, позиція {exc.pos})") from exc
    if not isinstance(data, dict):
        raise SchemaError(f"очікувався JSON-обʼєкт, а не {type(data).__name__}")

    out: dict = {}
    for name in TEXT_FIELDS:
        out[name] = _text(data.get(name), name)
    for name in AMOUNT_FIELDS:
        out[name] = _amount(data.get(name), name)

    items = data.get("items")
    if items is None:
        items = []
    if not isinstance(items, list):
        raise SchemaError("поле items має бути списком позицій")
    if len(items) > MAX_ITEMS:
        raise SchemaError(f"забагато позицій (понад {MAX_ITEMS})")
    out["items"] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise SchemaError(f"позиція {i + 1} має бути обʼєктом, а не {type(item).__name__}")
        row = {n: _text(item.get(n), f"items.{i}.{n}") for n in ITEM_TEXT_FIELDS}
        row.update({n: _amount(item.get(n), f"items.{i}.{n}") for n in ITEM_AMOUNT_FIELDS})
        out["items"].append(row)

    unreadable = data.get("unreadable_fields")
    if unreadable is None:
        unreadable = []
    if not isinstance(unreadable, list) or any(not isinstance(x, str) for x in unreadable):
        raise SchemaError("поле unreadable_fields має бути списком рядків")
    out["unreadable_fields"] = [x for x in dict.fromkeys(unreadable) if x in ALL_FIELDS]
    return out
