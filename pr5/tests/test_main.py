import tempfile
import unittest
from pathlib import Path

from tests import helpers

try:
    from fastapi.testclient import TestClient
except Exception:  # fastapi/httpx не встановлено
    TestClient = None

helpers.install_fake_embeddings()

from app import documents, embeddings, index, keyword  # noqa: E402


@unittest.skipIf(TestClient is None, "потрібні fastapi та httpx")
class WebTests(unittest.TestCase):
    def setUp(self):
        from app import main
        self.main = main
        self.tmp = tempfile.TemporaryDirectory()
        self._old_dir = index.INDEX_DIR
        index.INDEX_DIR = Path(self.tmp.name) / "idx"          # порожньо

    def tearDown(self):
        index.INDEX_DIR = self._old_dir
        self.tmp.cleanup()

    def with_index(self):
        chunks = documents.load_chunks()
        vecs = embeddings.embed_passages([c.embed_text for c in chunks])
        idx = index.build(chunks, vecs, embeddings.MODEL_NAME,
                          extra={"prefixes": embeddings.USE_PREFIXES})
        index.save(idx, index.INDEX_DIR)

    def test_starts_without_index(self):
        with TestClient(self.main.app) as c:
            self.assertEqual(c.get("/").status_code, 200)
            st = c.get("/api/status").json()
            self.assertFalse(st["ready"])
            self.assertIn("ingest.py", st["hint"])
            r = c.post("/api/search", json={"query": "доставка"})
            self.assertEqual(r.status_code, 503)
            self.assertIn("ingest.py", r.json()["detail"])

    def test_validation_errors_are_4xx(self):
        self.with_index()
        with TestClient(self.main.app) as c:
            self.assertTrue(c.get("/api/status").json()["ready"])
            cases = [
                ({"query": "   "}, 400),
                ({"query": "x", "mode": "fuzzy"}, 400),
                ({"query": "x", "top_k": 0}, 400),
                ({"query": "x", "top_k": 999}, 400),
                ({"query": "x", "threshold": 5}, 400),
                ({"query": "x", "filters": {"колір": "червоний"}}, 400),
                ({"query": "x", "filters": {"status": 5}}, 400),
                ({"query": "x", "top_k": "багато"}, 422),
                ({}, 422),
            ]
            for body, code in cases:
                r = c.post("/api/search", json=body)
                self.assertEqual(r.status_code, code, body)
                self.assertIsInstance(r.json()["detail"], str)

    def test_search_both_modes_and_safety(self):
        self.with_index()
        with TestClient(self.main.app) as c:
            r = c.post("/api/search", json={"query": "бонуси вибачення", "top_k": 3})
            self.assertEqual(r.status_code, 200)
            data = r.json()
            for key in ("semantic", "keyword"):
                self.assertLessEqual(len(data[key]), 3)
                for h in data[key]:
                    self.assertEqual(h["metadata"]["audience"], "клієнти")
                    self.assertEqual(h["metadata"]["status"], "чинний")
            self.assertIn("semantic", data["elapsed"])
            self.assertIn("keyword", data["elapsed"])
            r = c.post("/api/search", json={"query": "бонуси вибачення", "mode": "keyword",
                                            "filters": {"audience": "персонал"}})
            self.assertEqual(r.json()["keyword"][0]["source"], "внутрішня-інструкція-оператора.md")
            self.assertIsNone(r.json()["semantic"])

    def test_model_mismatch_starts_with_hint(self):
        self.with_index()
        old = embeddings.MODEL_NAME
        embeddings.MODEL_NAME = "інша-модель"
        try:
            with TestClient(self.main.app) as c:
                st = c.get("/api/status").json()
                self.assertFalse(st["ready"])
                self.assertIn("ingest.py", st["hint"])
        finally:
            embeddings.MODEL_NAME = old


if __name__ == "__main__":
    unittest.main()
