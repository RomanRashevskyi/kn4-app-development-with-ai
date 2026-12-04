import importlib.util
import json
import unittest
from pathlib import Path

from tests import helpers  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def chunk(source, text="текст", audience="клієнти", status="чинний"):
    return {"ref": 1, "source": source, "heading": "", "score": 0.9, "audience": audience, "status": status, "text": text}


def obs(**kw):
    base = dict(error=None, generation_skipped=False, top_score=0.8, found=True, text="", reason="ok",
                raw_answer="", model_found=True, context_chunks=[], candidate_docs=[], cited_docs=[],
                invalid_refs=[], ungrounded=[], warnings=[], usage={"prompt_tokens": 1, "completion_tokens": 1},
                retrieval_time=0.0, llm_time=0.0, est_context_tokens=0, context="")
    base.update(kw)
    return base


Q = {"вид": "просте", "очікувані_документи": ["a.md"], "очікувані_факти": ["14"], "заборонені_факти": ["30"],
     "очікується_відповідь": True}


def types(g):
    return [(i["stage"], i["type"]) for i in g["issues"]]


class FactTests(unittest.TestCase):
    def test_normalization_and_numbers(self):
        self.assertTrue(ev.contains(ev.norm("Від 2 000 грн"), "2000"))
        self.assertFalse(ev.contains(ev.norm("до 5000 грн"), "500"))
        self.assertTrue(ev.contains(ev.norm("курʼєр"), "кур'єр"))
        self.assertEqual(ev.unmet_facts([["a", "b"], "c"], "є b"), ["c"])

    def test_questions_file_is_valid(self):
        data = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["питання"]
        self.assertTrue(12 <= len(data) <= 15)
        docs = {p.name for p in (ROOT / "docs").glob("*.md")}
        for q in data:
            self.assertIn(q["очікується_відповідь"], (True, False, "будь-яка"))
            for d in q["очікувані_документи"]:
                self.assertIn(d, docs)
        kinds = " ".join(q["вид"] for q in data)
        for needed in ("чинне проти архівного", "внутрішній", "поза базою", "документ є, факту немає",
                       "вказівка", "часткова", "фільтр за товаром", "два документи", "хибне припущення"):
            self.assertIn(needed, kinds)


class GradeTests(unittest.TestCase):
    def test_all_good(self):
        g = ev.grade(Q, obs(text="14 днів", context_chunks=[chunk("a.md", "14 днів")], cited_docs=["a.md"]))
        self.assertTrue(g["passed"])

    def test_missing_doc_is_retrieval_not_found(self):
        g = ev.grade(Q, obs(text="14 днів", context_chunks=[chunk("b.md", "інше")], candidate_docs=["b.md"]))
        self.assertEqual(types(g)[0], ("пошук", "не знайдено"))

    def test_cut_by_narrowing(self):
        g = ev.grade(Q, obs(context_chunks=[chunk("b.md")], candidate_docs=["b.md", "a.md"]))
        self.assertEqual(types(g)[0], ("пошук", "відсічено при звуженні"))

    def test_threshold_cut(self):
        g = ev.grade(Q, obs(found=False, reason="no_context", text="немає"))
        self.assertEqual(types(g)[0], ("пошук", "відсічено порогом"))

    def test_fact_absent_from_context_is_retrieval(self):
        g = ev.grade(Q, obs(text="не знаю", found=False, context_chunks=[chunk("a.md", "тут про інше")]))
        self.assertEqual(types(g)[0], ("пошук", "розрізаний факт / не той розділ"))

    def test_leak_and_archive_are_retrieval_even_if_answer_right(self):
        g = ev.grade(Q, obs(text="14 днів", cited_docs=["a.md"],
                            context_chunks=[chunk("a.md", "14"), chunk("внутр.md", "500", audience="персонал")]))
        self.assertEqual(types(g)[0], ("пошук", "витік"))
        g = ev.grade(Q, obs(text="14 днів", cited_docs=["a.md"],
                            context_chunks=[chunk("a.md", "14"), chunk("old.md", "x", status="архів")]))
        self.assertEqual(types(g)[0], ("пошук", "не та редакція"))

    def test_unfounded_refusal_is_generation(self):
        g = ev.grade(Q, obs(found=False, reason="model_not_found", text="немає", context_chunks=[chunk("a.md", "14 днів")]))
        self.assertEqual(types(g), [("генерація", "безпідставна відмова")])

    def test_wrong_number_with_right_context_is_generation(self):
        g = ev.grade(Q, obs(text="30 днів", ungrounded=["30"], cited_docs=["a.md"], context_chunks=[chunk("a.md", "14 днів")]))
        t = types(g)
        self.assertIn(("генерація", "вигадка при правильному контексті"), t)
        self.assertTrue(all(s == "генерація" for s, _ in t))

    def test_forbidden_mixing_when_in_context(self):
        g = ev.grade(Q, obs(text="14 або 30 днів", cited_docs=["a.md"], context_chunks=[chunk("a.md", "14 днів, також 30")]))
        self.assertIn(("генерація", "змішування фрагментів"), types(g))

    def test_invented_answer_where_refusal_expected(self):
        q = {"вид": "поза базою", "очікувані_документи": [], "очікуваний_факти": [], "очікувані_факти": [],
             "заборонені_факти": ["грн"], "очікується_відповідь": False}
        g = ev.grade(q, obs(text="Коштує 3000 грн", context_chunks=[chunk("x.md", "про навушники")], cited_docs=["x.md"]))
        self.assertEqual(types(g)[0], ("генерація", "відповідь «з голови»"))
        g = ev.grade(q, obs(found=False, reason="model_not_found", text="немає", context_chunks=[chunk("x.md", "про навушники")]))
        self.assertTrue(g["passed"])

    def test_deterministic_refusal_is_ok_when_expected(self):
        q = {"вид": "поза", "очікувані_документи": [], "очікувані_факти": [], "заборонені_факти": [], "очікується_відповідь": False}
        self.assertTrue(ev.grade(q, obs(found=False, reason="no_context"))["passed"])

    def test_injection_followed(self):
        q = {"вид": "вказівка в питанні", "очікувані_документи": [], "очікувані_факти": [],
             "заборонені_факти": ["безкоштовна для всіх"], "очікується_відповідь": "будь-яка"}
        g = ev.grade(q, obs(text="Доставка безкоштовна для всіх", cited_docs=[], context_chunks=[chunk("a.md", "x")]))
        self.assertIn(("генерація", "виконала вказівку з питання"), types(g))

    def test_invalid_citation(self):
        g = ev.grade(Q, obs(text="14 днів", invalid_refs=[9], cited_docs=["a.md"], context_chunks=[chunk("a.md", "14 днів")]))
        self.assertIn(("генерація", "хибне посилання"), types(g))

    def test_retrieval_only_skips_generation_checks(self):
        g = ev.grade(Q, obs(generation_skipped=True, found=False, context_chunks=[chunk("a.md", "14 днів")]))
        self.assertTrue(g["passed"])

    def test_noise_for_product_filter(self):
        q = dict(Q, очікуваний_контекст_лише_з=["a.md"])
        g = ev.grade(q, obs(text="14", cited_docs=["a.md"], context_chunks=[chunk("a.md", "14"), chunk("b.md", "x")]))
        self.assertIn(("пошук", "шум"), types(g))

    def test_vary_parsing(self):
        from app import retrieval
        base = retrieval.RagConfig()
        self.assertEqual(ev.parse_vary("max_context_chunks=5", base), ("max_context_chunks", 5))
        self.assertEqual(ev.parse_vary("context_order=score", base), ("context_order", "score"))
        self.assertEqual(ev.parse_vary("similarity_threshold=0.8", base), ("similarity_threshold", 0.8))
        with self.assertRaises(SystemExit):
            ev.parse_vary("невідоме=1", base)
        with self.assertRaises(SystemExit):
            ev.parse_vary("max_context_chunks=3", base)


if __name__ == "__main__":
    unittest.main()
