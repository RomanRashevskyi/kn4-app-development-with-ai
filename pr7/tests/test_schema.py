import unittest
from decimal import Decimal

from tests import helpers  # noqa: F401
from app import schema


def raw(**over):
    base = {"doc_type": "рахунок на оплату", "invoice_number": "1", "invoice_date": "3 вересня 2026 р.",
            "due_date": None, "supplier_name": "A", "supplier_code": "38124779", "supplier_iban": "UA66",
            "buyer_name": "B", "buyer_code": "44172914", "items": [], "subtotal_without_vat": None,
            "vat_amount": None, "total_amount": None, "unreadable_fields": []}
    base.update(over)
    import json
    return json.dumps(base, ensure_ascii=False)


class SchemaTests(unittest.TestCase):
    def test_valid_and_nulls_preserved(self):
        d = schema.validate(raw())
        self.assertIsNone(d["due_date"])
        self.assertEqual(d["items"], [])
        self.assertEqual(d["invoice_date"], "3 вересня 2026 р.")      # як надруковано, без нормалізації

    def test_json_numbers_never_become_float(self):
        d = schema.validate('{"total_amount": 12570.10, "vat_amount": 0.1, "items": [{"price": 2875.5, "quantity": 20}]}')
        self.assertIsInstance(d["total_amount"], Decimal)
        self.assertEqual(d["vat_amount"], Decimal("0.1"))
        self.assertIsInstance(d["items"][0]["price"], Decimal)
        self.assertIsInstance(d["items"][0]["quantity"], int)

    def test_missing_keys_become_null_extra_keys_ignored(self):
        d = schema.validate('{"invoice_number": "5", "approved": true, "decision": "auto"}')
        self.assertIsNone(d["total_amount"])
        self.assertNotIn("approved", d)
        self.assertNotIn("decision", d)

    def test_empty_marks_become_null(self):
        d = schema.validate(raw(due_date="—", supplier_name="  ", total_amount="null"))
        self.assertIsNone(d["due_date"])
        self.assertIsNone(d["supplier_name"])
        self.assertIsNone(d["total_amount"])

    def test_fenced_json(self):
        self.assertEqual(schema.validate("```json\n" + raw() + "\n```")["buyer_code"], "44172914")
        self.assertEqual(schema.validate("Ось результат: " + raw())["buyer_code"], "44172914")

    def test_rejects_bad_shapes(self):
        bad = ["", "не json", "[]", '{"items": "список"}', '{"items": [1]}', '{"total_amount": true}',
               '{"total_amount": [1]}', '{"supplier_name": ["A"]}', '{"unreadable_fields": "due_date"}',
               '{"items": [{"total": {"a": 1}}]}']
        for text in bad:
            with self.assertRaises(schema.SchemaError, msg=text):
                schema.validate(text)

    def test_unreadable_fields_filtered_to_known(self):
        d = schema.validate(raw(unreadable_fields=["due_date", "нема-такого", "due_date"]))
        self.assertEqual(d["unreadable_fields"], ["due_date"])

    def test_output_schema_shape(self):
        s = schema.output_schema()
        self.assertFalse(s["additionalProperties"])
        for name in ("doc_type", "invoice_number", "items", "total_amount", "unreadable_fields"):
            self.assertIn(name, s["required"])
        self.assertEqual(s["properties"]["items"]["items"]["required"],
                         ["name", "unit", "quantity", "price", "total"])
        self.assertNotIn("decision", s["properties"])        # через документ не можна «затвердити» себе


if __name__ == "__main__":
    unittest.main()
