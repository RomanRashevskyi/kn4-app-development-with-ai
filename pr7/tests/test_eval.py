import importlib.util
import unittest
from decimal import Decimal
from pathlib import Path

from tests import helpers
from app import extraction

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

EXP = helpers.load_expected()


def run(key, mutate=None):
    r = extraction.process((helpers.SAMPLES / key).read_bytes(), ask=helpers.oracle(EXP[key]["fields"], mutate),
                           today=helpers.TODAY)
    fields = ev.compare_document(EXP[key]["fields"], r.document)
    return r, fields


def statuses(fields):
    return {f["field"]: f["status"] for f in fields}


class JudgeTests(unittest.TestCase):
    def test_four_statuses(self):
        self.assertEqual(ev.judge("money", "100.00", Decimal("100")), "правильно")
        self.assertEqual(ev.judge("money", "100.00", Decimal("101")), "помилка")
        self.assertEqual(ev.judge("money", "100.00", None), "пропуск")
        self.assertEqual(ev.judge("money", None, Decimal("5")), "вигадка")
        self.assertEqual(ev.judge("date", None, None), "правильно")

    def test_normalization_hides_formatting_not_digits(self):
        self.assertEqual(ev.judge("text", "ТОВ «Оріон Аудіо»", "тов 'оріон аудіо'"), "правильно")
        self.assertEqual(ev.judge("iban", "UA66 3510", "ua663510"), "правильно")
        self.assertEqual(ev.judge("iban", "UA663510", "UA663511"), "помилка")
        self.assertEqual(ev.judge("money", "12570.00", "12 570,00"), "правильно")
        self.assertEqual(ev.judge("money", "12570.00", "12 5?0,00"), "помилка")
        self.assertEqual(ev.judge("id", "ОА-0917", "оа – 0917"), "правильно")
        self.assertEqual(ev.judge("doctype", "рахунок", "рахунок на оплату"), "правильно")
        self.assertEqual(ev.judge("qty", 20, Decimal("20.0")), "правильно")


class CompareTests(unittest.TestCase):
    def test_perfect_reading_all_correct(self):
        _, fields = run("clean/rahunok-03.png")
        self.assertEqual({f["status"] for f in fields}, {"правильно"})
        self.assertEqual(len([f for f in fields if f["field"].startswith("items.")]), 11 * 5)

    def test_crop_nulls_are_correct_and_invention_is_flagged(self):
        _, fields = run("degraded/rahunok-01-crop.jpg")
        self.assertEqual({f["status"] for f in fields}, {"правильно"})

        def invent(p):
            p["total_amount"] = "110925.00"
        _, fields = run("degraded/rahunok-01-crop.jpg", invent)
        self.assertEqual(statuses(fields)["total_amount"], "вигадка")

    def test_missing_and_extra_items(self):
        def drop_and_add(p):
            p["items"].pop()
            p["items"].append({"name": "x", "unit": "шт", "quantity": 1, "price": 1, "total": 1})
            p["items"].append({"name": "y", "unit": None, "quantity": None, "price": None, "total": None})
        _, fields = run("clean/rahunok-01.png", drop_and_add)
        st = statuses(fields)
        n = len(EXP["clean/rahunok-01.png"]["fields"]["items"])
        self.assertEqual(st[f"items.{n - 1}.name"], "помилка")
        self.assertEqual(st[f"items.{n}.name"], "вигадка")

    def test_critical_flags(self):
        _, fields = run("clean/rahunok-01.png")
        crit = {f["field"] for f in fields if f["critical"]}
        self.assertIn("supplier_iban", crit)
        self.assertNotIn("due_date", crit)
        self.assertNotIn("items.0.name", crit)


class SummaryTests(unittest.TestCase):
    def record(self, key, mutate=None):
        r, fields = run(key, mutate)
        return {"key": key, "variant": EXP[key]["variant"], "expected_decision": EXP[key]["expected_decision"],
                "expected_checks": EXP[key]["expected_checks"], "error": None, "decision": r.decision, "fields": fields,
                "issues": [{"field": i.field, "rule": i.rule, "severity": i.severity, "message": i.message} for i in r.issues],
                "fired": sorted({i.rule for i in r.issues if i.severity == "error"}), "usage": r.usage,
                "elapsed": r.elapsed, "image": r.image, "reasons": r.reasons}

    def test_silent_vs_caught(self):
        def name_error(p):                       # правила не бачать
            p["items"][0]["name"] = "Інша назва"

        def iban_digit(p):                       # правила бачать
            p["supplier_iban"] = p["supplier_iban"][:-1] + "0"
        files = {"a": self.record("clean/rahunok-01.png", name_error),
                 "b": self.record("clean/rahunok-02.png", iban_digit),
                 "c": self.record("clean/rahunok-04.png")}
        s = ev.summarize(files)
        self.assertEqual(s["silent_docs"], ["clean/rahunok-01.png"])
        self.assertEqual(s["silent_crit_docs"], [])
        self.assertEqual(s["with_wrong"], 2)
        self.assertEqual(s["caught"], 1)
        self.assertEqual(files["b"]["decision"], "review")
        self.assertEqual(s["decision_ok"], 2)               # b очікувався auto, отримано review

    def test_perfect_reader_all_samples_has_no_silent_errors_and_full_decision_match(self):
        files = {k: self.record(k) for k in EXP}
        s = ev.summarize(files)
        self.assertEqual(s["silent_docs"], [])
        self.assertEqual(s["decision_ok"], 27)
        self.assertEqual(s["fields"]["помилка"] + s["fields"]["вигадка"] + s["fields"]["пропуск"], 0)
        self.assertEqual(s["missed_rules"], 0)
        self.assertEqual(set(ev.by_variant(files)), {"clean", "blur", "lowres", "jpeg", "faded", "photo", "crop"})

    def test_report_builds_from_results(self):
        import datetime
        files = {k: self.record(k) for k in EXP}
        ctx = {"when": "тест", "today": helpers.TODAY, "base_options": {}, "base": {"files": files, "stats": {"calls": 0, "cached": 27, "missing": 0}}}
        text = ev.build_report(ctx)
        for header in ("## 1.", "## 3. Матриця", "## 5. Тихі", "## 9. Висновки"):
            self.assertIn(header, text)
        self.assertNotIn("UA66", text)


class ParseVaryTests(unittest.TestCase):
    def test_vary(self):
        self.assertEqual(ev.parse_vary("max_side=800", {})[:2], ("max_side", 800))
        name, value, options = ev.parse_vary("format=jpeg", {})
        self.assertEqual((name, value, options), ("format", "JPEG", {"fmt": "JPEG"}))
        with self.assertRaises(SystemExit):
            ev.parse_vary("temperature=1", {})
        with self.assertRaises(SystemExit):
            ev.parse_vary("format=PNG", {})                # уже дорівнює базі


if __name__ == "__main__":
    unittest.main()
