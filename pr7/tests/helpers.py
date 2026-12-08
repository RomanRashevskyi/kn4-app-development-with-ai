"""Спільне для тестів і для перевірки без API: «ідеальна модель» з expected.json.

Модель-оракул повертає те, що записано в еталоні (за потреби — спотворене
заданою функцією), у форматі, який повернула б справжня модель: плоскі поля
схеми, суми рядками. Так перевіряються правила й рішення без звернень до API.
"""
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import schema  # noqa: E402

SAMPLES = ROOT / "samples"
TODAY = date(2026, 9, 30)
DOC_TYPE_MAP = {"рахунок": "рахунок на оплату", "видаткова накладна": "накладна"}


def load_expected() -> dict:
    return json.loads((SAMPLES / "expected.json").read_text(encoding="utf-8"))


def to_model_payload(fields: dict) -> dict:
    """Еталон (вкладений) → відповідь моделі у плоскому форматі схеми."""
    sup, buy = fields.get("supplier") or {}, fields.get("buyer") or {}
    return {
        "doc_type": DOC_TYPE_MAP.get(fields.get("document_type"), fields.get("document_type")),
        "invoice_number": fields.get("number"), "invoice_date": fields.get("date"), "due_date": fields.get("valid_until"),
        "supplier_name": sup.get("name"), "supplier_code": sup.get("code"), "supplier_iban": sup.get("iban"),
        "buyer_name": buy.get("name"), "buyer_code": buy.get("code"),
        "items": [{"name": i.get("name"), "unit": i.get("unit"), "quantity": i.get("quantity"),
                   "price": i.get("price"), "total": i.get("amount")} for i in (fields.get("items") or [])],
        "subtotal_without_vat": fields.get("total_without_vat"), "vat_amount": fields.get("vat"),
        "total_amount": fields.get("total"), "unreadable_fields": [],
    }


def oracle(fields: dict, mutate=None):
    """Повертає `ask(image)`, що віддає еталон (після `mutate(payload)`, якщо задано)."""
    def ask(image):
        payload = to_model_payload(fields)
        if mutate:
            mutate(payload)
        raw = json.dumps(payload, ensure_ascii=False)
        return {"data": schema.validate(raw), "raw": raw, "model": "oracle", "attempts": 1,
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}}
    return ask
