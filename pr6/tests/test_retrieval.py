import unittest
from dataclasses import replace
from unittest import mock

from tests import helpers
from app import documents, embeddings, index, retrieval
from app.documents import Chunk
from app.index import Hit
from app.retrieval import RagConfig

helpers.install_fake_embeddings()


def build_real_index():
    chunks = documents.load_chunks()
    vecs = embeddings.embed_passages([c.embed_text for c in chunks])
    return index.build(chunks, vecs, embeddings.MODEL_NAME)


def mk(text, source="a.md", heading="Розділ", audience="клієнти", status="чинний", n=0):
    return Chunk(text=text, source=source, context="",
                 metadata={"title": "Назва", "heading": heading, "date": "2026-08-01",
                           "audience": audience, "status": status, "chunk_index": n})


class SafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = build_real_index()
        cls.cfg = RagConfig(search_top_k=50, max_context_chunks=50, context_token_budget=10 ** 6,
                            max_chunks_per_document=0)

    def test_internal_and_archive_never_reach_context(self):
        for q in ("скільки бонусів оператор може нарахувати як вибачення",
                  "від якої суми безкоштовна доставка", "діяла до 1 серпня 2026"):
            hits = retrieval.retrieve(q, self.idx, None, config=self.cfg)
            self.assertTrue(hits)
            for h in hits:
                self.assertEqual(h.chunk.metadata["audience"], "клієнти")
                self.assertEqual(h.chunk.metadata["status"], "чинний")
                self.assertNotIn(h.chunk.source, retrieval.DENIED_SOURCES)

    def test_user_cannot_override_audience_or_status(self):
        for f in ({"audience": "персонал"}, {"status": "архів"}, {"audience": "*"}, {"status": "*"}):
            with self.assertRaises(retrieval.FilterError):
                retrieval.retrieve("бонуси", self.idx, None, f, config=self.cfg)

    def test_unknown_filter_field_rejected(self):
        with self.assertRaises(retrieval.FilterError):
            retrieval.safe_filters({"колір": "червоний"})
        with self.assertRaises(retrieval.FilterError):
            retrieval.safe_filters({"product": 5})

    def test_product_filter_narrows(self):
        hits = retrieval.retrieve("скидання до заводських налаштувань", self.idx, None,
                                  {"product": "Альтаїр AX3"}, config=self.cfg)
        self.assertTrue(hits)
        self.assertEqual({h.chunk.metadata["product"] for h in hits}, {"Альтаїр AX3"})

    def test_second_line_of_defence_catches_leak_from_search(self):
        leaked = Hit(chunk=mk("внутрішнє", source="внутрішня-інструкція-оператора.md", audience="персонал"), score=0.99)
        archived = Hit(chunk=mk("старе", status="архів"), score=0.98)
        fine = Hit(chunk=mk("публічне", n=1), score=0.5)
        with mock.patch.object(retrieval.vindex, "search", return_value=[leaked, archived, fine]):
            hits = retrieval.retrieve("q", self.idx, None, config=self.cfg)
        self.assertEqual([h.chunk.text for h in hits], ["публічне"])

    def test_safe_filters_always_force_client_values(self):
        f = retrieval.safe_filters({"product": "Вега S", "category": "*"})
        self.assertEqual(f, {"product": "Вега S", "audience": "клієнти", "status": "чинний"})

    def test_threshold_empties_result(self):
        cfg = replace(self.cfg, similarity_threshold=0.999)
        self.assertEqual(retrieval.retrieve("кредит на автомобіль", self.idx, None, config=cfg), [])

    def test_hybrid_returns_same_set_as_semantic_candidates(self):
        sem = retrieval.retrieve("помилка E3", self.idx, None, config=replace(self.cfg, search_top_k=6))
        from app import keyword
        kw = keyword.build(self.idx.chunks)
        hyb = retrieval.retrieve("помилка E3", self.idx, kw,
                                 config=replace(self.cfg, search_top_k=6, retrieval_mode="hybrid"))
        self.assertEqual({id(h.chunk) for h in sem}, {id(h.chunk) for h in hyb})


class ContextTests(unittest.TestCase):
    def hits(self, n, size=300):
        return [Hit(chunk=mk(f"Текст{i} " + "слово " * (size // 6), source=f"d{i}.md", n=i), score=1 - i / 10)
                for i in range(n)]

    def cfg(self, **kw):
        base = dict(max_context_chunks=3, context_token_budget=10 ** 6, context_order="score")
        base.update(kw)
        return RagConfig(**base)

    def test_label_format_and_verbatim_text(self):
        h = Hit(chunk=mk("Дослівний текст.\n| a | b |", heading="Вартість"), score=0.9)
        ctx, src = retrieval.build_context([h], config=self.cfg())
        self.assertEqual(ctx, "[1] Назва > Вартість (редакція: 2026-08-01): «Дослівний текст.\n| a | b |»")
        self.assertEqual(src[0].ref, 1)

    def test_max_chunks(self):
        _, src = retrieval.build_context(self.hits(6), config=self.cfg(max_context_chunks=2))
        self.assertEqual(len(src), 2)

    def test_budget_is_respected_and_best_always_included(self):
        hits = self.hits(5, size=600)
        cfg = self.cfg(max_context_chunks=5, context_token_budget=450)
        ctx, src = retrieval.build_context(hits, config=cfg)
        total = sum(retrieval.estimate_tokens(retrieval.format_fragment(s.ref, s.chunk)) for s in src)
        self.assertLessEqual(total, 450)
        self.assertGreaterEqual(len(src), 1)
        self.assertLess(len(src), 5)
        tiny = retrieval.build_context(hits, config=self.cfg(context_token_budget=5))
        self.assertEqual(len(tiny[1]), 1)           # найкращий — завжди
        self.assertEqual(tiny[1][0].chunk.source, "d0.md")

    def test_skipped_big_chunk_lets_smaller_fit(self):
        big = Hit(chunk=mk("слово " * 400, source="big.md"), score=0.9)
        small = Hit(chunk=mk("мало", source="small.md", n=1), score=0.8)
        top = Hit(chunk=mk("перший", source="top.md", n=2), score=0.95)
        _, src = retrieval.build_context([top, big, small], config=self.cfg(max_context_chunks=3, context_token_budget=100))
        self.assertEqual([s.chunk.source for s in src], ["top.md", "small.md"])

    def test_order_ends_puts_best_first_and_second_last(self):
        hits = self.hits(4)
        _, src = retrieval.build_context(hits, config=self.cfg(max_context_chunks=4, context_order="ends"))
        self.assertEqual([s.chunk.source for s in src], ["d0.md", "d2.md", "d3.md", "d1.md"])
        self.assertEqual([s.ref for s in src], [1, 2, 3, 4])
        _, src = retrieval.build_context(hits, config=self.cfg(max_context_chunks=4, context_order="reverse"))
        self.assertEqual(src[-1].chunk.source, "d0.md")

    def test_collapse_duplicates(self):
        a = Hit(chunk=mk("Повернення протягом чотирнадцяти днів з дня отримання товару", n=0), score=0.9)
        dup = Hit(chunk=mk("Повернення протягом чотирнадцяти днів з дня отримання товару", n=1), score=0.8)
        other = Hit(chunk=mk("Зовсім інша тема про заряджання навушників у кейсі", source="b.md"), score=0.7)
        out = retrieval.collapse_duplicates([a, dup, other], self.cfg())
        self.assertEqual(len(out), 2)

    def test_per_document_limit(self):
        hits = [Hit(chunk=mk(f"унікальний {w} " * 5, n=i), score=1 - i / 10)
                for i, w in enumerate(["альфа", "бета", "гамма"])]
        out = retrieval.collapse_duplicates(hits, self.cfg(max_chunks_per_document=2))
        self.assertEqual(len(out), 2)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            RagConfig(max_context_chunks=0)
        with self.assertRaises(ValueError):
            RagConfig(context_order="випадково")
        with self.assertRaises(ValueError):
            RagConfig(similarity_threshold=3)


if __name__ == "__main__":
    unittest.main()
