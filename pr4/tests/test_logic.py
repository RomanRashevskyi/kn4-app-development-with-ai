"""Тести логіки без мережі: схема, бюджет, повтори, фолбек, збої, сесії.

Запуск з папки pr4:  python -m unittest discover -s tests -v
Модель підмінено фальшивим клієнтом, тож ключ і мережа не потрібні.
"""

import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LLM_BASE_URL", "http://fake")
os.environ.setdefault("LLM_API_KEY", "fake")
os.environ.setdefault("LLM_MODEL", "fake-model")

import openai  # noqa: E402

from app import llm, schema  # noqa: E402
from app.session import SessionStore  # noqa: E402

CONTEXT = (ROOT / "context.md").read_text(encoding="utf-8")


def good(**over) -> str:
    data = {"reply": "Доставка до 2000 грн оплачується покупцем за тарифами перевізника.",
            "topic": "delivery", "grounded_in_rules": True,
            "needs_clarification": False, "order_number": None}
    data.update(over)
    return json.dumps(data, ensure_ascii=False)


class FakeClient:
    """Повертає по черзі заготовлені відповіді або кидає виняток."""

    def __init__(self, *items):
        self.items = list(items)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        msg = SimpleNamespace(content=item)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=50))


def use(client):
    llm._calib.update(factor=1.0, samples=0)
    llm._client = client
    llm._format_mode = "json_schema"


class SchemaTests(unittest.TestCase):
    def test_valid(self):
        r = schema.validate(good())
        self.assertEqual(r["topic"], "delivery")
        self.assertFalse(r["escalate_to_operator"])
        self.assertEqual(r["department"], "Служба доставки")

    def test_markdown_fence_and_chatter(self):
        self.assertEqual(schema.validate("```json\n" + good() + "\n```")["topic"], "delivery")
        self.assertEqual(schema.validate("Ось: " + good() + " Гарного дня")["topic"], "delivery")

    def test_rejects(self):
        bad = [
            "не json",
            "",
            good(topic="weather"),
            good(order_number="12345"),
            good(reply="Hello, how can I help you today?"),
            json.dumps({**json.loads(good()), "escalate_to_operator": True}),  # модель не вирішує
            json.dumps({k: v for k, v in json.loads(good()).items() if k != "order_number"}),
            good(grounded_in_rules="true"),  # strict: рядок не є булевим
        ]
        for raw in bad:
            with self.assertRaises(schema.SchemaValidationError, msg=raw):
                schema.validate(raw)

    def test_invented_order_number_rejected(self):
        raw = good(order_number="482913")
        with self.assertRaises(schema.SchemaValidationError):
            schema.validate(raw, user_text="замовлення не називаю")
        self.assertEqual(schema.validate(raw, user_text="Замовлення 482913")["order_number"], "482913")

    def test_escalation_rule(self):
        T = schema.Topic
        self.assertTrue(schema.should_escalate(T.complaint, True, False))
        self.assertTrue(schema.should_escalate(T.other, False, False))
        self.assertFalse(schema.should_escalate(T.other, False, True))
        self.assertFalse(schema.should_escalate(T.delivery, True, False))

    def test_fallback_escalates(self):
        fb = schema.fallback_reply("123456").model_dump(mode="json")
        self.assertTrue(fb["escalate_to_operator"])
        self.assertEqual(fb["order_number"], "123456")

    def test_schema_export(self):
        s = schema.output_schema()
        self.assertEqual(set(s["required"]), {"reply", "topic", "grounded_in_rules",
                                              "needs_clarification", "order_number"})
        self.assertIs(s.get("additionalProperties"), False)
        self.assertNotIn("escalate_to_operator", s["properties"])
        self.assertNotIn("$ref", json.dumps(s))
        self.assertNotIn("additionalProperties", json.dumps(schema.provider_schema()))

    def test_unsupported_numbers(self):
        self.assertEqual(schema.unsupported_numbers("Повернення протягом 14 днів", CONTEXT), [])
        self.assertEqual(schema.unsupported_numbers("Гарантія 36 місяців", CONTEXT, ""), ["36"])
        self.assertIn("30", schema.unsupported_numbers("Повернення за 30 днів", CONTEXT))
        self.assertEqual(schema.unsupported_numbers("Від 2 000 грн безкоштовно", CONTEXT), [])


class PromptTests(unittest.TestCase):
    def setUp(self):
        llm._calib.update(factor=1.0, samples=0)

    def test_examples_match_schema(self):
        for question, answer in llm._examples():
            schema.validate(json.dumps(answer.to_llm_dict(), ensure_ascii=False), question)

    def test_three_boundary_examples(self):
        ex = [a for _, a in llm._examples()]
        self.assertTrue(ex[0].grounded_in_rules and not ex[0].needs_clarification)
        self.assertFalse(ex[1].grounded_in_rules)
        self.assertTrue(ex[2].needs_clarification)

    def test_messages_are_separate_parts(self):
        hist = [{"role": "user", "content": "Привіт"}, {"role": "assistant", "content": "Добрий день"}]
        m = llm.build_messages("Яка доставка?", hist, CONTEXT)
        self.assertEqual([x["role"] for x in m], ["system", llm.RULES_ROLE, "user", "assistant", "user"])
        self.assertIn("ПРАВИЛА МАГАЗИНУ", m[1]["content"])
        self.assertNotIn("Приклад 1", json.dumps(m[2:], ensure_ascii=False))  # приклади не в історії
        self.assertEqual(m[-1]["content"], "Яка доставка?")


class BudgetTests(unittest.TestCase):
    def setUp(self):
        llm._calib.update(factor=1.0, samples=0)
        self.hist = []
        for i in range(10):
            self.hist += [{"role": "user", "content": f"питання {i} " + "а" * 100},
                          {"role": "assistant", "content": f"відповідь {i} " + "б" * 100}]

    def test_keeps_newest_and_first_drops_middle(self):
        one = llm.estimate_tokens(self.hist[0]["content"]) + llm.estimate_tokens(self.hist[1]["content"]) + 8
        kept = llm.fit_budget(self.hist, one * 3 + 1)
        texts = [t["content"] for t in kept]
        self.assertTrue(texts[0].startswith("питання 0"))
        self.assertTrue(texts[-1].startswith("відповідь 9"))
        self.assertEqual(len(kept), 6)
        self.assertEqual([t["role"] for t in kept], ["user", "assistant"] * 3)

    def test_zero_budget(self):
        self.assertEqual(llm.fit_budget(self.hist, 0), [])
        self.assertEqual(llm.fit_budget(self.hist, 5), [])

    def test_everything_fits(self):
        self.assertEqual(llm.fit_budget(self.hist, 10**6), self.hist)

    def test_never_drops_mandatory_parts(self):
        old = llm.TOKEN_BUDGET
        llm.TOKEN_BUDGET = 10  # менше за інструкцію
        try:
            m = llm.build_messages("Що з доставкою?", self.hist, CONTEXT)
        finally:
            llm.TOKEN_BUDGET = old
        self.assertEqual(m[0]["role"], "system")
        self.assertIn("ПРАВИЛА МАГАЗИНУ", m[1]["content"])
        self.assertEqual(m[-1]["content"], "Що з доставкою?")
        self.assertEqual(len(m), 3)

    def test_pinned_facts_survive_trimming(self):
        old = llm.TOKEN_BUDGET
        llm.TOKEN_BUDGET = 10
        try:
            m = llm.build_messages("А що далі?", self.hist, CONTEXT, order_numbers=["482913"])
        finally:
            llm.TOKEN_BUDGET = old
        self.assertIn("482913", m[1]["content"])


class AskTests(unittest.TestCase):
    def test_happy_path_and_usage(self):
        c = FakeClient(good())
        use(c)
        out = llm.ask("Замовлення на 1500 грн. Доставка?", [], CONTEXT)
        self.assertEqual(out["attempts"], 1)
        self.assertFalse(out["fallback"])
        self.assertEqual(out["usage"]["prompt_tokens"], 1000)
        self.assertEqual(out["usage"]["completion_tokens"], 50)
        self.assertIn("response_format", c.calls[0])
        self.assertIn("latency_ms", out)

    def test_retry_with_error_feedback(self):
        c = FakeClient("не json", good())
        use(c)
        out = llm.ask("Доставка?", [], CONTEXT)
        self.assertEqual(out["attempts"], 2)
        self.assertFalse(out["fallback"])
        self.assertEqual(len(out["validation_errors"]), 1)
        retry_msgs = c.calls[1]["messages"]
        self.assertEqual(retry_msgs[-2]["content"], "не json")
        self.assertIn("не пройшла автоматичну перевірку", retry_msgs[-1]["content"])
        self.assertEqual(out["usage"]["prompt_tokens"], 2000)  # сума по спробах

    def test_fallback_after_retries_and_counter(self):
        before = llm.get_stats()["fallbacks"]
        use(FakeClient("зламано"))
        out = llm.ask("Доставка?", [], CONTEXT)
        self.assertTrue(out["fallback"])
        self.assertEqual(out["attempts"], llm.VALIDATION_RETRIES + 1)
        self.assertTrue(out["result"]["escalate_to_operator"])
        self.assertEqual(llm.get_stats()["fallbacks"], before + 1)

    def test_grounding_downgrade_on_invented_number(self):
        use(FakeClient(good(reply="Повернення можливе протягом 30 днів.",
                            topic="returns_refunds", grounded_in_rules=True)))
        out = llm.ask("Скільки днів на повернення?", [], CONTEXT)
        self.assertFalse(out["result"]["grounded_in_rules"])
        self.assertTrue(out["grounding"]["downgraded"])
        self.assertTrue(out["result"]["escalate_to_operator"])

    def test_order_number_carried_from_session(self):
        use(FakeClient(good()))
        out = llm.ask("А що надати?", [], CONTEXT, order_numbers=["482913"])
        self.assertEqual(out["result"]["order_number"], "482913")
        self.assertTrue(out["order_number_carried"])

    def test_format_downgrade(self):
        bad = openai.BadRequestError("no schema", response=_resp(400), body=None)
        c = FakeClient(bad, good())
        use(c)
        out = llm.ask("Доставка?", [], CONTEXT)
        self.assertEqual(out["context"]["response_format"], "json_object")
        self.assertFalse(out["fallback"])

    def test_structured_config_has_no_rules_or_history(self):
        c = FakeClient(good())
        use(c)
        llm.ask("Доставка?", [{"role": "user", "content": "раніше"}], CONTEXT, config="structured")
        roles = [m["role"] for m in c.calls[0]["messages"]]
        self.assertEqual(roles, ["system", "user"])

    def test_api_errors_mapped(self):
        cases = [
            (openai.APITimeoutError(request=_req()), "timeout"),
            (openai.RateLimitError("limit", response=_resp(429), body=None), "rate_limit"),
            (openai.AuthenticationError("key", response=_resp(401), body=None), "auth"),
            (openai.PermissionDeniedError("no", response=_resp(403), body=None), "auth"),
            (openai.InternalServerError("boom", response=_resp(503), body=None), "unavailable"),
        ]
        for exc, kind in cases:
            use(FakeClient(exc))
            with self.assertRaises(llm.LLMError) as cm:
                llm.ask("Доставка?", [], CONTEXT)
            self.assertEqual(cm.exception.kind, kind)
            self.assertNotIn("fake", str(cm.exception))  # ключ не витікає


def _req():
    import httpx
    return httpx.Request("POST", "http://fake")


def _resp(status):
    import httpx
    return httpx.Response(status, request=_req())


class SessionTests(unittest.TestCase):
    def test_server_side_history_and_ids(self):
        store = SessionStore()
        s, expired = store.get_or_create(None)
        self.assertFalse(expired)
        s.commit("Замовлення 482913, тріщина", "Зрозуміло")
        self.assertEqual(s.order_numbers, ["482913"])
        self.assertEqual([t["role"] for t in s.history], ["user", "assistant"])
        s2, again = store.get_or_create(s.id)
        self.assertIs(s, s2)
        s3, expired = store.get_or_create("підроблений-id")
        self.assertTrue(expired)
        self.assertIsNot(s3, s)

    def test_storage_is_bounded(self):
        store = SessionStore()
        s, _ = store.get_or_create(None)
        for i in range(100):
            s.commit(f"q{i}", f"a{i}")
        self.assertLessEqual(len(s.history), 60)
        self.assertEqual(s.history[0]["content"], "q0")
        self.assertEqual(s.history[-1]["content"], "a99")


if __name__ == "__main__":
    unittest.main()
