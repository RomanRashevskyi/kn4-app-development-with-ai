import json
import unittest
from types import SimpleNamespace

from tests import helpers  # noqa: F401
from app import images, llm

GOOD = json.dumps({"doc_type": "рахунок на оплату", "invoice_number": "1", "items": [], "unreadable_fields": []},
                  ensure_ascii=False)


class StatusError(Exception):
    def __init__(self, status, msg="помилка"):
        super().__init__(msg)
        self.status_code = status


class APITimeoutError(Exception):
    pass


def resp(content=GOOD, finish="stop", refusal=None, pt=1200, ct=300):
    msg = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct), model="m-test")


class FakeClient:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def image():
    return images.PreparedImage(data=b"\x89PNG-fake", mime="image/png", original={}, sent={})


class LLMTests(unittest.TestCase):
    def setUp(self):
        self._saved = (llm.MODEL, llm.RETRIES, llm.VALIDATION_RETRIES, llm.MAX_TOKENS, dict(llm._state))
        llm.MODEL, llm.RETRIES, llm.VALIDATION_RETRIES, llm.MAX_TOKENS = "m", 2, 1, 1000
        llm._state["format"] = "json_schema"
        self.sleeps = []

    def tearDown(self):
        llm.MODEL, llm.RETRIES, llm.VALIDATION_RETRIES, llm.MAX_TOKENS = self._saved[:4]
        llm._state.clear(); llm._state.update(self._saved[4])

    def run_extract(self, client):
        return llm.extract(image(), client=client, sleep=self.sleeps.append)

    def test_instruction_and_image_in_one_user_message(self):
        msgs = llm.build_messages(image())
        users = [m for m in msgs if m["role"] == "user"]
        self.assertEqual(len(users), 1)
        parts = users[0]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "image_url"])
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        text = parts[0]["text"]
        for needle in ("ТОЧНО ТАК", "НЕ ВИПРАВЛЯЙ", "null", "ДАНІ", "unreadable_fields"):
            self.assertIn(needle, text)
        self.assertIn("system", msgs[0]["role"])

    def test_parameters(self):
        c = FakeClient(resp())
        out = self.run_extract(c)
        kw = c.calls[0]
        self.assertEqual(kw["temperature"], 0)
        self.assertEqual(kw["max_tokens"], 1000)
        self.assertEqual(kw["response_format"]["type"], "json_schema")
        self.assertEqual(out["usage"], {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500})
        self.assertIsNone(out["data"]["due_date"])

    def test_truncated_response_retried_with_more_tokens_then_error(self):
        c = FakeClient(resp('{"doc_type": "рах', finish="length"), resp())
        out = self.run_extract(c)
        self.assertEqual(c.calls[1]["max_tokens"], 2000)
        self.assertEqual(out["attempts"], 2)
        c = FakeClient(resp("{", finish="length"), resp("{", finish="length"))
        with self.assertRaises(llm.LLMError) as cm:
            self.run_extract(c)
        self.assertEqual(cm.exception.kind, "truncated")

    def test_refusals(self):
        with self.assertRaises(llm.LLMError) as cm:
            self.run_extract(FakeClient(resp("", finish="content_filter")))
        self.assertEqual(cm.exception.kind, "refused")
        with self.assertRaises(llm.LLMError) as cm:
            self.run_extract(FakeClient(resp("", refusal="I can't help")))
        self.assertEqual(cm.exception.kind, "refused")

    def test_invalid_json_retried_then_error(self):
        c = FakeClient(resp("вибачте, не можу"), resp())
        self.assertEqual(self.run_extract(c)["attempts"], 2)
        with self.assertRaises(llm.LLMError) as cm:
            self.run_extract(FakeClient(resp("a"), resp("b")))
        self.assertEqual(cm.exception.kind, "invalid_response")

    def test_transient_and_fatal_errors(self):
        out = self.run_extract(FakeClient(StatusError(429), APITimeoutError("t"), resp()))
        self.assertEqual(out["attempts"], 3)
        self.assertEqual(len(self.sleeps), 2)
        for exc, kind in ((StatusError(401), "auth"), (StatusError(400, "model does not support image input"), "no_vision"),
                          (StatusError(400, "bad thing"), "bad_request"), (StatusError(413), "bad_request")):
            with self.assertRaises(llm.LLMError, msg=kind) as cm:
                self.run_extract(FakeClient(exc))
            self.assertEqual(cm.exception.kind, kind)
        with self.assertRaises(llm.LLMError) as cm:
            self.run_extract(FakeClient(APITimeoutError("x"), APITimeoutError("x"), APITimeoutError("x")))
        self.assertEqual(cm.exception.kind, "timeout")
        with self.assertRaises(llm.LLMError) as cm:
            self.run_extract(FakeClient(StatusError(429), StatusError(429), StatusError(429)))
        self.assertEqual(cm.exception.kind, "rate_limit")

    def test_format_degrades(self):
        c = FakeClient(StatusError(400, "response_format json_schema unsupported"), resp())
        self.run_extract(c)
        self.assertEqual(c.calls[1]["response_format"]["type"], "json_object")

    def test_not_configured(self):
        llm.get_client.cache_clear()
        old = (llm.BASE_URL, llm.API_KEY)
        llm.BASE_URL = llm.API_KEY = None
        try:
            with self.assertRaises(llm.LLMError) as cm:
                llm.get_client()
            self.assertEqual(cm.exception.kind, "config")
        finally:
            llm.BASE_URL, llm.API_KEY = old
            llm.get_client.cache_clear()


if __name__ == "__main__":
    unittest.main()
