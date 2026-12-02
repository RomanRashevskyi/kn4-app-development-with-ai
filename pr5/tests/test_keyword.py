import unittest

from tests import helpers  # noqa: F401
from app import documents, keyword
from app.documents import Chunk


def ch(text, **meta):
    m = {"title": "T", "audience": "клієнти", "status": "чинний", "category": "правила", "product": ""}
    m.update(meta)
    return Chunk(text=text, source="a.md", metadata=m)


class KeywordTests(unittest.TestCase):
    def test_tokenize_keeps_codes_and_apostrophes(self):
        t = keyword.tokenize("Артикул OR-X2-BLK, помилка E04, звʼязок")
        self.assertIn("or-x2-blk", t)
        self.assertIn("x2", t)
        self.assertIn("e04", t)
        self.assertEqual(keyword.tokenize("звʼязок"), keyword.tokenize("звязок"))
        self.assertEqual(keyword.tokenize("Е3"), keyword.tokenize("е3"))

    def test_same_tokenizer_for_query_and_index(self):
        idx = keyword.build([ch("Код помилки E3 — контейнер"), ch("Інше про доставку")])
        hits = keyword.search(idx, "помилка e3", filters={"status": "*"})
        self.assertEqual(hits[0].chunk.text.split()[0], "Код")

    def test_filters_and_defaults(self):
        chunks = [ch("бонуси вибачення", audience="персонал"),
                  ch("бонуси програма"),
                  ch("бонуси архів", status="архів")]
        idx = keyword.build(chunks)
        self.assertEqual(len(keyword.search(idx, "бонуси")), 1)
        self.assertEqual(len(keyword.search(idx, "бонуси", filters={"audience": "*", "status": "*"})), 3)
        self.assertEqual(keyword.search(idx, "бонуси", filters={"audience": "персонал"})[0].chunk.metadata["audience"], "персонал")
        with self.assertRaises(ValueError):
            keyword.search(idx, "бонуси", filters={"nope": "x"})

    def test_no_match_returns_empty_and_sorted(self):
        idx = keyword.build([ch("доставка доставка"), ch("доставка")])
        self.assertEqual(keyword.search(idx, "кредит"), [])
        hits = keyword.search(idx, "доставка")
        self.assertEqual([h.score for h in hits], sorted([h.score for h in hits], reverse=True))

    def test_stemming_option_bridges_forms(self):
        chunks = [ch("повернення коштів протягом семи днів")]
        self.assertEqual(keyword.search(keyword.build(chunks, stem_len=0), "повернути"), [])
        self.assertEqual(len(keyword.search(keyword.build(chunks, stem_len=6), "повернути")), 1)

    def test_real_collection_error_code(self):
        idx = keyword.build(documents.load_chunks())
        top = keyword.search(idx, "помилка E3", top_k=1)[0]
        self.assertEqual(top.chunk.source, "інструкція-робот-пилосос-сіріус-r10.md")


if __name__ == "__main__":
    unittest.main()
