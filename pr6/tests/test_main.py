import tempfile
import unittest
from pathlib import Path

from tests import helpers

try:
    from fastapi.testclient import TestClient
except Exception:  # fastapi/httpx не встановлено
    TestClient = None

helpers.install_fake_embeddings()

from app import documents, embeddings, index, llm  # noqa: E402


@unittest.skipIf(TestClient is None, "потрібні fastapi та httpx")
class WebTests(unittest.TestCase):
    def setUp(self):
        from app import main
        self.main = main
        self.tmp = tempfile.TemporaryDirectory()
        self._old_dir, self._old_ask = index.INDEX_DIR, llm.ask
        index.INDEX_DIR = Path(self.tmp.name) / "idx"

    def tearDown(self):
        index.INDEX_DIR, llm.ask = self._old_dir, self._old_ask
        self.tmp.cleanup()

    def build(self):
        chunks = documents.load_chunks()
        vecs = embeddings.embed_passages([c.embed_text for c in chunks])
        index.save(index.build(chunks, vecs, embeddings.MODEL_NAME, extra={"prefixes": embeddings.USE_PREFIXES}),
                   index.INDEX_DIR)

    def test_starts_without_index(self):
        with TestClient(self.main.app) as c:
            self.assertEqual(c.get("/").status_code, 200)
            st = c.get("/api/status").json()
            self.assertFalse(st["ready"])
            self.assertIn("ingest.py", st["hint"])
            r = c.post("/api/ask", json={"question": "доставка"})
            self.assertEqual(r.status_code, 503)
            self.assertIn("ingest.py", r.json()["detail"])

    def test_validation(self):
        self.build()
        with TestClient(self.main.app) as c:
            cases = [({"question": "  "}, 400), ({"question": "x" * 2000}, 400),
                     ({"question": "q", "filters": {"audience": "персонал"}}, 400),
                     ({"question": "q", "filters": {"status": "архів"}}, 400),
                     ({"question": "q", "filters": {"колір": "x"}}, 400),
                     ({}, 422), ({"question": 5}, 422)]
            for body, code in cases:
                r = c.post("/api/ask", json=body)
                self.assertEqual(r.status_code, code, body)
                self.assertIsInstance(r.json()["detail"], str)

    def test_ask_success_and_errors(self):
        self.build()
        def fake(q, ctx):
            return {"data": {"answer": "Відповідь [1]", "sources": [1], "found": True}, "raw": "",
                    "model": "fake", "attempts": 1,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        llm.ask = fake
        with TestClient(self.main.app) as c:
            r = c.post("/api/ask", json={"question": "від якої суми безкоштовна доставка"})
            self.assertEqual(r.status_code, 200)
            d = r.json()
            for key in ("answer", "found", "status", "sources", "retrieved", "model", "elapsed",
                        "retrieval_time", "llm_time", "usage"):
                self.assertIn(key, d)
            self.assertEqual(d["sources"][0]["ref"], 1)
            def boom(q, ctx):
                raise llm.LLMError("rate_limit", "x", retry_after=7)
            llm.ask = boom
            r = c.post("/api/ask", json={"question": "доставка"})
            self.assertEqual(r.status_code, 429)
            self.assertEqual(r.headers.get("retry-after"), "7")
            def bad(q, ctx):
                raise llm.LLMError("invalid_response", "x")
            llm.ask = bad
            self.assertEqual(c.post("/api/ask", json={"question": "доставка"}).status_code, 502)


if __name__ == "__main__":
    unittest.main()
