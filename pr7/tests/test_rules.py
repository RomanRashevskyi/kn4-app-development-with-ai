import unittest
from datetime import date
from decimal import Decimal

from tests import helpers  # noqa: F401
from app import rules

TODAY = date(2026, 9, 30)


def good_doc(**over):
    doc = {
        "doc_type": "рахунок на оплату", "invoice_number": "ОА-0917", "invoice_date": "3 вересня 2026 р.",
        "due_date": "10.09.2026", "supplier_name": "ТОВ «Оріон Аудіо Дистрибуція»", "supplier_code": "38124779",
        "supplier_iban": "UA66 3510 0500 0002 6004 0177 2356 1", "buyer_name": "ТОВ «Сузір'я Рітейл»",
        "buyer_code": "44172914",
        "items": [{"name": "Навушники", "unit": "шт", "quantity": "20", "price": "2 875,00", "total": "57 500,00"},
                  {"name": "Чохол", "unit": "шт", "quantity": 15, "price": "412,50", "total": "6187,50"}],
        "subtotal_without_vat": "63 687,50", "vat_amount": "12 737,50", "total_amount": "76 425,00",
        "unreadable_fields": [],
    }
    doc.update(over)
    return doc


def rules_of(a, severity=None):
    return {(i.rule, i.field) for i in a.issues if severity in (None, i.severity)}


class IbanTests(unittest.TestCase):
    def test_valid_reference_ibans(self):
        _, suppliers = rules.load_reference()
        for s in suppliers:
            self.assertTrue(rules.iban_format_ok(s["iban"]), s["name"])
            self.assertTrue(rules.iban_checksum_ok(s["iban"]), s["name"])

    def test_iso_example(self):
        self.assertTrue(rules.iban_checksum_ok("GB82WEST12345698765432"))   # приклад зі стандарту
        self.assertFalse(rules.iban_checksum_ok("GB82WEST12345698765433"))

    def test_single_wrong_digit_and_swap_detected(self):
        good = "UA663510050000026004017723561"
        self.assertTrue(rules.iban_checksum_ok(good))
        for i in range(4, len(good)):
            mutated = good[:i] + str((int(good[i]) + 1) % 10) + good[i + 1:]
            self.assertFalse(rules.iban_checksum_ok(mutated), i)
        swapped = "UA663510050000206004017723561"            # rahunok-06: сусідні цифри
        self.assertFalse(rules.iban_checksum_ok(swapped))

    def test_format(self):
        self.assertFalse(rules.iban_format_ok("UA66351005000002600401772356"))     # 28
        self.assertFalse(rules.iban_format_ok("PL663510050000026004017723561"))
        self.assertFalse(rules.iban_format_ok("UA66351005000002600401772356A"))

    def test_normalize_iban(self):
        self.assertEqual(rules.normalize_iban("ua66 3510 0500"), "UA6635100500")


class CodeTests(unittest.TestCase):
    def test_edrpou_real_public_codes_both_ranges(self):
        for code in ("00032106", "20077720", "21560045", "40075815", "21673832", "00032129"):
            self.assertTrue(rules.edrpou_valid(code), code)
        self.assertFalse(rules.edrpou_valid("40075816"))
        self.assertFalse(rules.edrpou_valid("21560046"))

    def test_edrpou_reference(self):
        for code in ("44172914", "38124779", "42506386", "41088343", "45312760"):
            self.assertTrue(rules.edrpou_valid(code))
        self.assertFalse(rules.edrpou_valid("44172915"))

    def test_rnokpp(self):
        self.assertTrue(rules.rnokpp_valid("3128704592"))
        self.assertFalse(rules.rnokpp_valid("3128704593"))
        self.assertFalse(rules.rnokpp_valid("312870459"))

    def test_code_valid_messages(self):
        self.assertEqual(rules.code_valid("44172914"), (True, ""))
        self.assertFalse(rules.code_valid("4417291")[0])
        self.assertFalse(rules.code_valid("44A72914")[0])
        self.assertIn("ЄДРПОУ", rules.code_valid("44172915")[1])


class ParsingTests(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(rules.parse_date("3 вересня 2026 р."), date(2026, 9, 3))
        self.assertEqual(rules.parse_date("«03» вересня 2026 року"), date(2026, 9, 3))
        self.assertEqual(rules.parse_date("03.09.2026"), date(2026, 9, 3))
        self.assertEqual(rules.parse_date("2026-09-03"), date(2026, 9, 3))
        for bad in ("31.02.2026", "3 вервня 2026", "03.09.26", "вчора", "2026-13-01"):
            with self.assertRaises(ValueError, msg=bad):
                rules.parse_date(bad)

    def test_amounts_are_decimal(self):
        self.assertEqual(rules.parse_amount("12 570,00"), Decimal("12570.00"))
        self.assertEqual(rules.parse_amount("12570.00"), Decimal("12570.00"))
        self.assertEqual(rules.parse_amount(12570), Decimal("12570"))
        self.assertEqual(rules.parse_amount("1\u00a0234,50 грн"), Decimal("1234.50"))
        self.assertIsInstance(rules.parse_amount("0,1"), Decimal)
        self.assertEqual(rules.parse_amount("0,1") + rules.parse_amount("0,2"), Decimal("0.3"))
        for bad in ("12 5?0", "", "1,234,567", "abc", True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                rules.parse_amount(bad)

    def test_doc_type(self):
        self.assertEqual(rules.normalize_doc_type("Рахунок на оплату"), rules.DOC_INVOICE)
        self.assertEqual(rules.normalize_doc_type("Видаткова накладна до рахунку"), rules.DOC_WAYBILL)
        self.assertEqual(rules.normalize_doc_type("Акт виконаних робіт"), rules.DOC_OTHER)

    def test_name_normalization(self):
        self.assertEqual(rules.norm_name("ТОВ «Сузірʼя Рітейл»"), rules.norm_name("Сузір'я  рітейл"))


class CheckTests(unittest.TestCase):
    def analyze(self, **over):
        return rules.analyze(good_doc(**over), today=TODAY)

    def test_clean_document_has_no_issues_and_decimal_money(self):
        a = self.analyze()
        self.assertEqual(a.issues, [])
        d = a.document
        self.assertEqual(d["invoice_date"], "2026-09-03")
        self.assertEqual(d["supplier_iban"], "UA663510050000026004017723561")
        for k in ("subtotal_without_vat", "vat_amount", "total_amount"):
            self.assertIsInstance(d[k], Decimal)
        self.assertIsInstance(d["items"][0]["price"], Decimal)
        self.assertEqual(d["items"][1]["quantity"], Decimal(15))

    def test_line_arithmetic(self):
        items = good_doc()["items"]
        items[0]["total"] = "57 570,00"
        a = self.analyze(items=items)
        self.assertIn(("arithmetic_line", "items.0.total"), rules_of(a, "error"))

    def test_tolerance_is_one_kopeck(self):
        items = good_doc()["items"]
        items[0]["total"] = "57 500,01"
        self.assertNotIn("arithmetic_line", {i.rule for i in self.analyze(items=items).issues})
        items[0]["total"] = "57 500,02"
        self.assertIn("arithmetic_line", {i.rule for i in self.analyze(items=items).issues})

    def test_decimal_fractions_do_not_drift(self):
        items = [{"name": "x", "unit": "шт", "quantity": "3", "price": "0,10", "total": "0,30"}]
        a = self.analyze(items=items, subtotal_without_vat="0,30", vat_amount="0,06", total_amount="0,36")
        self.assertEqual(a.issues, [])

    def test_subtotal_vat_total(self):
        self.assertIn(("arithmetic_subtotal", "subtotal_without_vat"),
                      rules_of(self.analyze(subtotal_without_vat="63 687,00")))
        self.assertIn(("arithmetic_vat", "vat_amount"), rules_of(self.analyze(vat_amount="12 700,00")))
        self.assertIn(("arithmetic_total", "total_amount"), rules_of(self.analyze(total_amount="76 000,00")))

    def test_vat_nonpayer_and_zero_for_payer(self):
        # платник ПДВ з нульовим ПДВ — помилка
        a = self.analyze(vat_amount="0,00", total_amount="63 687,50")
        self.assertIn(("arithmetic_vat", "vat_amount"), rules_of(a, "error"))

    def test_nonpayer_supplier_vat_must_be_zero(self):
        doc = good_doc(supplier_name="ФОП Коваленко Ірина Петрівна", supplier_code="3128704592",
                       supplier_iban="UA133220010000026007315204418",
                       subtotal_without_vat="63 687,50", vat_amount="0,00", total_amount="63 687,50")
        self.assertEqual(rules.analyze(doc, today=TODAY).issues, [])
        doc["vat_amount"], doc["total_amount"] = "12 737,50", "76 425,00"
        self.assertIn("arithmetic_vat", {i.rule for i in rules.analyze(doc, today=TODAY).issues})

    def test_invoice_type(self):
        a = self.analyze(doc_type="Видаткова накладна")
        self.assertIn(("document_type", "doc_type"), rules_of(a, "error"))
        self.assertIn("document_type", {i.rule for i in self.analyze(doc_type=None).issues})

    def test_required_fields(self):
        for name in ("invoice_number", "invoice_date", "supplier_name", "supplier_code", "supplier_iban",
                     "buyer_name", "buyer_code", "total_amount"):
            a = self.analyze(**{name: None})
            self.assertIn(("missing_required", name), rules_of(a, "error"), name)
        self.assertIn(("missing_required", "items"), rules_of(self.analyze(items=[]), "error"))

    def test_dates(self):
        self.assertIn(("date_future", "invoice_date"), rules_of(self.analyze(invoice_date="2026-10-15")))
        self.assertIn(("date_order", "due_date"), rules_of(self.analyze(due_date="01.09.2026")))
        self.assertIn(("date_valid", "invoice_date"), rules_of(self.analyze(invoice_date="31.02.2026")))
        self.assertEqual(self.analyze(due_date=None).issues, [])           # строку дії може не бути

    def test_codes_and_iban_rules(self):
        self.assertIn(("code_checksum", "buyer_code"), rules_of(self.analyze(buyer_code="44172915")))
        a = self.analyze(supplier_iban="UA663510050000206004017723561")
        self.assertIn(("iban_checksum", "supplier_iban"), rules_of(a, "error"))
        self.assertIn(("iban_registry", "supplier_iban"), rules_of(a, "error"))
        self.assertIn(("iban_format", "supplier_iban"), rules_of(self.analyze(supplier_iban="UA6635100500")))

    def test_valid_but_replaced_iban_is_registry_error(self):
        a = self.analyze(supplier_iban="UA703808050000026200904417330")      # коректний IBAN іншого рахунку
        self.assertTrue(rules.iban_checksum_ok("UA703808050000026200904417330"))
        self.assertEqual({r for r, _ in rules_of(a, "error")}, {"iban_registry"})

    def test_buyer(self):
        a = self.analyze(buyer_name="ТОВ «Полярна Техніка»", buyer_code="43881695")
        self.assertIn(("buyer", "buyer_code"), rules_of(a, "error"))
        self.assertIn(("buyer", "buyer_name"), rules_of(a, "error"))
        a = self.analyze(buyer_name="Сузір Рітейл")                         # код правильний — лише попередження
        self.assertEqual(rules_of(a, "error"), set())
        self.assertIn(("buyer", "buyer_name"), rules_of(a, "warning"))

    def test_unknown_supplier(self):
        self.assertIn(("supplier_registry", "supplier_code"), rules_of(self.analyze(supplier_code="44172914")))

    def test_unreadable_field_sends_to_review(self):
        a = self.analyze(unreadable_fields=["due_date"])
        self.assertIn(("unreadable", "due_date"), rules_of(a, "error"))

    def test_unparseable_amount_is_flagged_not_hidden(self):
        a = self.analyze(total_amount="76 4?5,00")
        self.assertIn(("amount_format", "total_amount"), rules_of(a, "error"))
        self.assertEqual(a.document["total_amount"], "76 4?5,00")

    def test_mask_iban(self):
        self.assertNotIn("3510", rules.mask_iban("UA663510050000026004017723561"))


if __name__ == "__main__":
    unittest.main()
