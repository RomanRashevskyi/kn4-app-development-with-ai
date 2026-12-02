import unittest

from tests import helpers  # noqa: F401
from app import documents as d


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = d.load_chunks()

    def by_source(self, name):
        return [c for c in self.chunks if c.source == name]

    def test_every_chunk_has_source_and_metadata(self):
        self.assertGreater(len(self.chunks), 50)
        for c in self.chunks:
            self.assertTrue(c.source.endswith(".md"))
            for key in ("source", "title", "category", "audience", "status", "date", "heading"):
                self.assertIn(key, c.metadata, (c.source, key))
            self.assertTrue(c.text.strip())

    def test_size_within_hard_limit(self):
        for c in self.chunks:
            self.assertLessEqual(len(c.embed_text), d.CHUNK_MAX + 200, c.context)

    def test_service_center_table_not_split(self):
        rows = [c for c in self.by_source("сервісні-центри.md") if "| Місто |" in c.text]
        self.assertEqual(len(rows), 1)
        text = rows[0].text
        for city in ("Кременчук", "Полтава", "Харків", "Дніпро", "Київ", "Львів", "Одеса"):
            self.assertIn(city, text)

    def test_error_codes_list_not_split(self):
        ch = [c for c in self.by_source("інструкція-робот-пилосос-сіріус-r10.md")
              if c.metadata["heading"] == "Коди помилок"][0]
        for code in ("E1", "E2", "E3", "E4", "E5", "E6"):
            self.assertIn(f"**{code}**", ch.text)

    def test_context_goes_to_embed_text_not_text(self):
        c = self.by_source("інструкція-навушники-оріон-x2.md")[1]
        self.assertTrue(c.embed_text.startswith(c.context + "\n"))
        self.assertIn(" | ", c.context)
        self.assertNotIn(c.context, c.text)

    def test_archive_note_attached_to_first_section(self):
        first = self.by_source("правила-доставка-2025.md")[0]
        self.assertIn("діяла до 1 серпня 2026", first.text)
        self.assertEqual(first.metadata["status"], "архів")

    def test_oversize_table_split_repeats_header(self):
        rows = "\n".join(f"| місто{i} | адреса{i} |" for i in range(40))
        text = "## Таблиця\n\n| Місто | Адреса |\n|---|---|\n" + rows
        parts = d.split(text, "t.md", {"title": "T"}, chunk_size=300, chunk_max=400)
        self.assertGreater(len(parts), 1)
        for p in parts:
            self.assertTrue(p.text.startswith("| Місто | Адреса |\n|---|---|"))
            self.assertLessEqual(len(p.text), 400)
        joined = "\n".join(p.text for p in parts)
        self.assertIn("місто39", joined)

    def test_overlap_between_paragraphs(self):
        paras = [f"Абзац номер {i} " + "слово " * 8 for i in range(6)]
        text = "## Розділ\n\n" + "\n\n".join(p.strip() for p in paras)
        parts = d.split(text, "o.md", {"title": "O"}, chunk_size=130, overlap=80, chunk_max=300)
        self.assertGreater(len(parts), 2)
        self.assertTrue(any(
            parts[i].text.split("\n\n")[-1] == parts[i + 1].text.split("\n\n")[0]
            for i in range(len(parts) - 1)))

    def test_intro_ending_with_colon_stays_with_list(self):
        text = "## Коди\n\nОсь коди:\n\n- A1 — перше\n- A2 — друге\n"
        parts = d.split(text, "c.md", {"title": "C"})
        self.assertEqual(len(parts), 1)
        self.assertIn("Ось коди:", parts[0].text)

    def test_front_matter_parse(self):
        meta, body = d.parse_front_matter("---\ntitle: X\nproduct:\n---\n\n# H\n")
        self.assertEqual(meta, {"title": "X", "product": ""})
        self.assertTrue(body.startswith("# H"))


if __name__ == "__main__":
    unittest.main()
