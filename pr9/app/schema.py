"""Контракт кроку розбору звернення клієнта (structured output)."""

import json
import jsonschema

INTENTS = ["return", "cancel", "order_status", "other", "unknown"]
REASONS = ["defect", "not_suitable", "wrong_item", "damaged", "other", None]


def request_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": INTENTS,
                "description": "Вид звернення: return (повернення), cancel (скасування), order_status (де посилка/стан), other (інше), unknown (неможливо зрозуміти).",
            },
            "order_id": {
                "type": ["string", "null"],
                "description": "Номер замовлення, якщо клієнт його назвав; інакше null.",
            },
            "item": {
                "type": ["string", "null"],
                "description": "Назва або опис товару зі слів клієнта; інакше null.",
            },
            "reason": {
                "type": ["string", "null"],
                "enum": REASONS,
                "description": "Категорія причини повернення/скасування, якщо вказано; інакше null.",
            },
            "reason_text": {
                "type": ["string", "null"],
                "description": "Причина повернення словами клієнта; інакше null.",
            },
        },
        "required": ["kind", "order_id", "item", "reason", "reason_text"],
        "additionalProperties": False,
    }


def validate(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Невалідний JSON від моделі: {e}") from e

    jsonschema.validate(instance=data, schema=request_schema())

    order_id = data.get("order_id")
    if isinstance(order_id, str):
        order_id = order_id.strip() or None
        data["order_id"] = order_id

    return data
