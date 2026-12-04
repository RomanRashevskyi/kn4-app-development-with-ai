import unittest
from dataclasses import replace

from tests import helpers
from app import documents, embeddings, index, llm, rag, retrieval
from app.documents import Chunk
from app.retrieval import RagConfig, Source

helpers.install_fake_embeddings()


def src(ref, text, source="d.md"):
    return Source(ref=ref, chunk=Chunk(text=text, source=source, metadata={"title": "T", "heading": "H"}), score=0.9)


SOURCES = [src(1, "Повернення протягом 14 днів з дня отримання."), src(2, "Кошти повертаються за 7 банківських днів.")]


def data(answer, sources, found=True):
    return {"answer": answer, "sources": sources, "found": found}


class CheckAnswerTests(unittest.TestCase):
    def test_valid_answer_kept(self):
        c = rag.check_answer(data("14 днів [1].", [1]), SOURCES)
        self.assertTrue(c.found)
        self.assertEqual(c.refs, [1])
        self.assertEqual(c.warnings, [])
        self.assertEqual(c.reason, "ok")

    def test_nonexistent_ref_99_removed_from_sources_and_text(self):
        c = rag.check_answer(data("14 днів [1] і ще щось [99].", [1, 99]), SOURCES)
        self.assertTrue(c.found)
        self.assertEqual(c.refs, [1])
        self.assertEqual(c.invalid_refs, [99])
        self.assertNotIn("99", c.text)
        self.assertTrue(c.warnings)
        self.assertEqual(c.reason, "invalid_refs_removed")

    def test_only_invalid_refs_means_not_found(self):
        c = rag.check_answer(data("Так [99].", [99]), SOURCES)
        self.assertFalse(c.found)
        self.assertEqual(c.refs, [])
        self.assertEqual(c.text, rag.UNVERIFIED_TEXT)
        self.assertNotIn("99", c.text)

    def test_found_true_without_sources_is_downgraded(self):
        c = rag.check_answer(data("Безкоштовно для всіх.", [], True), SOURCES)
        self.assertFalse(c.found)
        self.assertEqual(c.reason, "found_without_sources")
        self.assertEqual(c.text, rag.UNVERIFIED_TEXT)

    def test_found_false_clears_sources_and_replaces_text(self):
        c = rag.check_answer(data("Ціна приблизно 3000 грн [1]", [1], False), SOURCES)
        self.assertFalse(c.found)
        self.assertEqual(c.refs, [])
        self.assertEqual(c.text, rag.NO_ANSWER_TEXT)

    def test_inline_ref_without_sources_list_counts(self):
        c = rag.check_answer(data("Кошти за 7 днів [2].", []), SOURCES)
        self.assertTrue(c.found)
        self.assertEqual(c.refs, [2])

    def test_ungrounded_number_warns_but_keeps(self):
        c = rag.check_answer(data("Повернення протягом 30 днів [1].", [1]), SOURCES)
        self.assertTrue(c.found)
        self.assertEqual(c.ungrounded_numbers, ["30"])
        self.assertTrue(c.warnings)

    def test_number_formats_match(self):
        s = [src(1, "Безкоштовно від 2 000 грн.")]
        c = rag.check_answer(data("Від 2000 грн [1].", [1]), s)
        self.assertEqual(c.ungrounded_numbers, [])

    def test_number_only_in_uncited_source_is_flagged(self):
        c = rag.check_answer(data("Кошти за 14 днів [2].", [2]), SOURCES)
        self.assertEqual(c.ungrounded_numbers, ["14"])

    def test_marker_lists(self):
        text, seen, bad = rag.clean_markers("Так [1, 9] і [2].", {1, 2})
        self.assertEqual((text, seen, bad), ("Так [1] і [2].", [1, 2], [9]))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chunks = documents.load_chunks()
        cls.idx = index.build(chunks, embeddings.embed_passages([c.embed_text for c in chunks]), embeddings.MODEL_NAME)
        cls.cfg = RagConfig(search_top_k=8, max_context_chunks=3, context_token_budget=1500)

    def fake_ask(self, payload):
        self.calls = []
        def ask(question, context):
            self.calls.append((question, context))
            return {"data": payload, "raw": "", "model": "fake", "attempts": 1,
                    "usage": {"prompt_tokens": 500, "completion_tokens": 40, "total_tokens": 540}}
        return ask

    def test_empty_retrieval_means_no_llm_call(self):
        calls = []
        cfg = replace(self.cfg, similarity_threshold=0.999)
        res = rag.answer("чи можна кредит на автомобіль", self.idx, None, config=cfg,
                         ask=lambda q, c: calls.append(1))
        self.assertEqual(calls, [])
        self.assertFalse(res.found)
        self.assertEqual(res.text, rag.NO_ANSWER_TEXT)
        self.assertEqual(res.usage["prompt_tokens"] + res.usage["completion_tokens"], 0)
        self.assertEqual(res.reason, "no_context")
        self.assertEqual(res.sources, [])
        self.assertEqual(res.elapsed["generation"], 0.0)
        self.assertIsNone(res.model)

    def test_full_flow_with_fake_model(self):
        res = rag.answer("від якої суми безкоштовна доставка", self.idx, None, config=self.cfg,
                         ask=self.fake_ask(data("Від 2000 грн [1].", [1])))
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(res.context.startswith("[1] "))
        self.assertEqual([s.ref for s in res.sources], [1])
        self.assertEqual(len(res.retrieved), 3)
        self.assertEqual(res.usage["prompt_tokens"], 500)
        self.assertIn("retrieval", res.elapsed)
        self.assertIn("generation", res.elapsed)
        self.assertEqual(res.status, rag.LABEL_FOUND)

    def test_fabricated_ref_not_shown_to_client(self):
        res = rag.answer("доставка", self.idx, None, config=self.cfg,
                         ask=self.fake_ask(data("Так [1] і [9].", [1, 9])))
        self.assertEqual([s.ref for s in res.sources], [1])
        self.assertEqual(res.invalid_refs, [9])
        self.assertNotIn("[9]", res.text)

    def test_found_true_no_sources_becomes_not_found(self):
        res = rag.answer("доставка", self.idx, None, config=self.cfg, ask=self.fake_ask(data("Так.", [], True)))
        self.assertFalse(res.found)
        self.assertEqual(res.sources, [])
        self.assertEqual(res.status, rag.LABEL_MISSING)

    def test_internal_text_never_in_context(self):
        rag.answer("скільки бонусів оператор може нарахувати як вибачення", self.idx, None, config=self.cfg,
                   ask=self.fake_ask(data("x [1]", [1])))
        ctx = self.calls[0][1]
        self.assertNotIn("Внутрішня інструкція оператора", ctx)
        self.assertNotIn("правила-доставка-2025", ctx)

    def test_errors(self):
        for q in ("", "   "):
            with self.assertRaises(rag.BadRequestError):
                rag.answer(q, self.idx, None)
        with self.assertRaises(rag.BadRequestError):
            rag.answer("x" * 2000, self.idx, None)
        with self.assertRaises(rag.BadRequestError):
            rag.answer("питання", self.idx, None, filters={"audience": "персонал"}, config=self.cfg)
        with self.assertRaises(rag.BadRequestError):
            rag.answer("питання", self.idx, None, filters={"немає": "x"}, config=self.cfg)
        with self.assertRaises(rag.NotReadyError):
            rag.answer("питання", None, None)

    def test_llm_errors_mapped_to_statuses(self):
        for kind, status in (("timeout", 504), ("rate_limit", 429), ("unavailable", 503),
                             ("invalid_response", 502), ("auth", 503), ("config", 503)):
            def boom(q, c, kind=kind):
                raise llm.LLMError(kind, "x")
            with self.assertRaises(rag.UpstreamError) as cm:
                rag.answer("доставка", self.idx, None, config=self.cfg, ask=boom)
            self.assertEqual(cm.exception.status_code, status, kind)


if __name__ == "__main__":
    unittest.main()
