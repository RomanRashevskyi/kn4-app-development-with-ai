import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests import helpers  # noqa: F401
from app import index
from app.documents import Chunk


def make_chunk(i, audience="клієнти", status="чинний", category="правила", product=""):
    return Chunk(text=f"текст {i}", source=f"f{i}.md", context=f"Док {i}",
                 metadata={"title": f"Док {i}", "audience": audience, "status": status,
                           "category": category, "product": product})


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


class IndexTests(unittest.TestCase):
    def test_build_checks_counts_and_normalizes(self):
        chunks = [make_chunk(0), make_chunk(1)]
        with self.assertRaises(ValueError):
            index.build(chunks, np.ones((3, 2)), "m")
        idx = index.build(chunks, np.array([[3.0, 4.0], [0.0, 2.0]]), "m")
        np.testing.assert_allclose(np.linalg.norm(idx.vectors, axis=1), 1.0, atol=1e-6)

    def test_save_load_roundtrip(self):
        chunks = [make_chunk(0), make_chunk(1, product="Оріон X2")]
        idx = index.build(chunks, np.eye(2, 3), "model-a", extra={"chunk_size": 600, "prefixes": False})
        with tempfile.TemporaryDirectory() as tmp:
            index.save(idx, Path(tmp))
            self.assertTrue((Path(tmp) / "vectors.npy").exists())
            back = index.load(Path(tmp), expected_model="model-a", expected_prefixes=False)
        self.assertEqual(back.model_name, "model-a")
        self.assertEqual(back.extra["chunk_size"], 600)
        self.assertEqual([c.text for c in back.chunks], [c.text for c in chunks])
        self.assertEqual(back.chunks[1].metadata["product"], "Оріон X2")
        self.assertEqual(back.chunks[0].context, "Док 0")
        np.testing.assert_allclose(back.vectors, idx.vectors)

    def test_model_mismatch_is_clear_error(self):
        idx = index.build([make_chunk(0)], np.ones((1, 2)), "model-a")
        with tempfile.TemporaryDirectory() as tmp:
            index.save(idx, Path(tmp))
            with self.assertRaises(index.IndexModelMismatchError) as cm:
                index.load(Path(tmp), expected_model="model-b")
        msg = str(cm.exception)
        self.assertIn("model-a", msg)
        self.assertIn("model-b", msg)
        self.assertIn("ingest.py", msg)

    def test_prefix_mismatch(self):
        idx = index.build([make_chunk(0)], np.ones((1, 2)), "m", extra={"prefixes": True})
        with tempfile.TemporaryDirectory() as tmp:
            index.save(idx, Path(tmp))
            with self.assertRaises(index.IndexModelMismatchError):
                index.load(Path(tmp), expected_model="m", expected_prefixes=False)

    def test_missing_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(index.IndexNotBuiltError) as cm:
                index.load(Path(tmp) / "nope", expected_model="m")
        self.assertIn("ingest.py", str(cm.exception))

    def test_corrupt_index(self):
        idx = index.build([make_chunk(0)], np.ones((1, 2)), "m")
        with tempfile.TemporaryDirectory() as tmp:
            index.save(idx, Path(tmp))
            (Path(tmp) / "index.json").write_text("{не json", encoding="utf-8")
            with self.assertRaises(index.IndexCorruptError):
                index.load(Path(tmp), expected_model="m")


class SearchTests(unittest.TestCase):
    def setUp(self):
        # 8 найближчих до запиту — архівні/внутрішні; 2 дозволені — далі
        q = unit(1, 0)
        self.q = q
        chunks, vecs = [], []
        for i in range(4):
            chunks.append(make_chunk(i, status="архів")); vecs.append(unit(1, 0.01 * i))
        for i in range(4, 8):
            chunks.append(make_chunk(i, audience="персонал")); vecs.append(unit(1, 0.02 * i))
        chunks.append(make_chunk(8, category="гарантія", product="Вега S")); vecs.append(unit(1, 1))
        chunks.append(make_chunk(9, category="інструкція", product="Оріон X2")); vecs.append(unit(1, 2))
        self.idx = index.build(chunks, np.array(vecs), "m")

    def test_defaults_hide_internal_and_archive(self):
        hits = index.search(self.idx, self.q, top_k=10, threshold=None)
        self.assertEqual({h.chunk.source for h in hits}, {"f8.md", "f9.md"})

    def test_filter_before_topk_keeps_results(self):
        hits = index.search(self.idx, self.q, top_k=2, threshold=None)
        self.assertEqual(len(hits), 2)  # після ранжування лишився б 0

    def test_explicit_override(self):
        hits = index.search(self.idx, self.q, top_k=20, threshold=None,
                            filters={"status": "архів"})
        self.assertEqual({h.chunk.metadata["status"] for h in hits}, {"архів"})
        hits = index.search(self.idx, self.q, top_k=20, threshold=None,
                            filters={"audience": "персонал"})
        self.assertEqual(len(hits), 4)
        hits = index.search(self.idx, self.q, top_k=20, threshold=None,
                            filters={"audience": "*", "status": "*"})
        self.assertEqual(len(hits), 10)

    def test_metadata_filters(self):
        hits = index.search(self.idx, self.q, top_k=5, threshold=None, filters={"product": "Оріон X2"})
        self.assertEqual([h.chunk.source for h in hits], ["f9.md"])
        hits = index.search(self.idx, self.q, top_k=5, threshold=None, filters={"category": "гарантія"})
        self.assertEqual([h.chunk.source for h in hits], ["f8.md"])
        self.assertEqual(index.search(self.idx, self.q, filters={"product": "Немає"}, threshold=None), [])

    def test_unknown_filter_field(self):
        with self.assertRaises(index.UnknownFilterError):
            index.search(self.idx, self.q, filters={"колір": "червоний"})

    def test_sorted_desc_and_threshold(self):
        hits = index.search(self.idx, self.q, top_k=10, threshold=None, filters={"audience": "*", "status": "*"})
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        cut = scores[3]
        hits = index.search(self.idx, self.q, top_k=10, threshold=cut, filters={"audience": "*", "status": "*"})
        self.assertTrue(all(h.score >= cut for h in hits))
        self.assertLess(len(hits), 10)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            index.search(self.idx, self.q, top_k=0)
        with self.assertRaises(ValueError):
            index.search(self.idx, np.ones(5))


if __name__ == "__main__":
    unittest.main()
