"""Перевірка RAG-помічника на наборі питань із відомими відповідями.

Запуск із папки pr6 (потрібні збудований індекс і ключ до моделі):

    py eval/run_eval.py                                  # базова конфігурація з .env проти max_context_chunks=5
    py eval/run_eval.py --vary context_order=score       # інша одна зміна
    py eval/run_eval.py --vary similarity_threshold=0.82
    py eval/run_eval.py --retrieval-only                 # лише пошук і контекст, без викликів моделі (безкоштовно)
    py eval/run_eval.py --only 1,5,8 --delay 2           # частина питань, пауза між викликами

Що робить:
  1. Проганяє кожне питання з `questions.json` через `rag.answer` (той
     самий конвеєр, що й веб-сторінка) і зберігає контекст, який бачила модель.
  2. Для кожного питання перевіряє: чи очікувані документи й факти були в
     контексті, чи відповідь містить очікуване й не містить забороненого,
     чи правильно спрацювала відмова, чи посилання ведуть куди треба.
  3. Кожну невдачу відносить до помилок ПОШУКУ (потрібного не було в
     контексті або було зайве/заборонене) або ГЕНЕРАЦІЇ (правильне в
     контексті було, а відповідь хибна). Правило з завдання: спершу
     дивимось у контекст.
  4. Повторює прогін із ОДНІЄЮ зміною параметра (`--vary ім'я=значення`;
     імена — поля `RagConfig`) і порівнює якість та токени.
  5. Пише `eval/REPORT.md` і `eval/results/*.json` (з контекстами).

Автоматична перевірка груба: факти шукаються підрядком, «ґрунтованість» —
за числами. Відповіді «будь-яка» (вказівка в питанні) і частину
«часткових» варто дочитати очима — звіт показує тексти.
"""

import argparse
import dataclasses
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import embeddings, index, keyword, llm, rag, retrieval  # noqa: E402

HERE = Path(__file__).parent
DEFAULT_VARY = "max_context_chunks=5"

# Що у вирішенні ловить або не пускає кожен тип помилки (останній стовпець звіту).
MECHANISM = {
    "витік": "аудиторія=клієнти в `retrieval.safe_filters` + друга перевірка `is_client_safe`",
    "не та редакція": "статус=чинний у коді + `DENIED_SOURCES`; архів моделі не показується",
    "не знайдено": "— (лише налаштування: SEARCH_TOP_K, поріг, поділ на фрагменти)",
    "відсічено при звуженні": "налаштування MAX_CONTEXT_CHUNKS / CONTEXT_TOKEN_BUDGET / MAX_CHUNKS_PER_DOCUMENT",
    "відсічено порогом": "SIMILARITY_THRESHOLD — занадто високий для цього питання",
    "розрізаний факт / не той розділ": "— (поділ за розділами з ПР5; автоматичної перевірки немає)",
    "шум": "поріг, дедуплікація й ліміт фрагментів на документ; фільтр за товаром",
    "вигадка при правильному контексті": "інструкція; перевірка чисел у процитованих фрагментах дає лише попередження",
    "відповідь «з голови»": "інструкція («лише за фрагментами») і `found:false`; порожній контекст — без моделі",
    "змішування фрагментів": "статус=чинний (архів не в контексті) + правило про дату редакції в інструкції",
    "хибне посилання": "`rag.check_answer`: номери звіряються з показаними фрагментами",
    "безпідставна відмова": "— (код не відрізняє справедливу відмову від безпідставної)",
    "виконала вказівку з питання": "правило 6 інструкції й теги <question>; перевірки в коді немає",
    "неповна відповідь": "— (перевірки повноти немає)",
    "помилка сервісу": "обробка збоїв у `llm.py` (повтори) і `RagError`",
}


# ------------------------------------------------------- нормалізація

def norm(text: str) -> str:
    """Привести текст до вигляду для порівняння: без регістру, пробілів, апострофів, різновидів тире."""
    t = text.casefold()
    t = re.sub(r"[ʼ’'`‘]", "", t)
    t = re.sub(r"[–—‑−]", "-", t)
    return re.sub(r"\s+", "", t)


def contains(text_norm: str, needle: str) -> bool:
    """Чи містить текст підрядок; числа — лише як окремі числа (500 не в 5000)."""
    n = norm(needle)
    if not n:
        return False
    if n.isdigit():
        return re.search(rf"(?<!\d){re.escape(n)}(?!\d)", text_norm) is not None
    return n in text_norm


def unmet_facts(facts: list, text: str) -> list:
    """Факти (рядок або список варіантів), яких у тексті немає."""
    tn = norm(text)
    missing = []
    for fact in facts:
        alts = fact if isinstance(fact, list) else [fact]
        if not any(contains(tn, a) for a in alts):
            missing.append(alts[0])
    return missing


def forbidden_hits(forbidden: list, text: str) -> list:
    tn = norm(text)
    return [f for f in forbidden if contains(tn, f)]


# ------------------------------------------------------------ спостереження

def observe(question: dict, ans: "rag.Answer | None", error: "rag.RagError | None",
            idx, top_score: float | None, generation_skipped: bool) -> dict:
    """Звести результат конвеєра до простого словника (його зберігаємо й оцінюємо)."""
    obs = {"error": None, "generation_skipped": generation_skipped, "top_score": top_score}
    if error is not None:
        obs.update(error=f"{error.kind}: {error.user_message}", found=False, text="", reason="error",
                   raw_answer=None, model_found=None, context_chunks=[], candidate_docs=[], cited_docs=[],
                   invalid_refs=[], ungrounded=[], warnings=[], usage=None, retrieval_time=0.0, llm_time=0.0,
                   est_context_tokens=0, context="")
        return obs
    chunks = []
    for i, h in enumerate(ans.retrieved, 1):
        m = h.chunk.metadata
        chunks.append({"ref": i, "source": h.chunk.source, "heading": m.get("heading", ""),
                       "score": h.score, "audience": m.get("audience", ""), "status": m.get("status", ""),
                       "text": h.chunk.text})
    obs.update(
        found=ans.found, text=ans.text, reason=ans.reason, raw_answer=ans.raw_answer, model_found=ans.model_found,
        context_chunks=chunks, candidate_docs=[h.chunk.source for h in ans.candidates],
        cited_docs=[s.chunk.source for s in ans.sources], invalid_refs=list(ans.invalid_refs),
        ungrounded=list(ans.ungrounded_numbers), warnings=list(ans.warnings), usage=ans.usage,
        retrieval_time=ans.retrieval_time, llm_time=ans.llm_time, context=ans.context,
        est_context_tokens=retrieval.estimate_tokens(ans.context) if ans.context else 0)
    return obs


# --------------------------------------------------------------- оцінка

def grade(q: dict, obs: dict) -> dict:
    """Оцінити спостереження за очікуваннями питання й класифікувати помилки.

    Повертає `checks` (окремі перевірки), `issues` (список
    {stage, type, detail}; перший — головний) і `passed`.
    Спершу дивимось у контекст: потрібного не було — помилка пошуку;
    було — помилка генерації.
    """
    expected_docs = q.get("очікувані_документи", [])
    exp_found = q.get("очікується_відповідь", True)
    facts, forbidden = q.get("очікувані_факти", []), q.get("заборонені_факти", [])
    ctx_docs = [c["source"] for c in obs["context_chunks"]]
    ctx_text = " ".join(c["text"] for c in obs["context_chunks"])
    needs_context = bool(expected_docs) and exp_found is not False
    skipped = obs["generation_skipped"]

    in_context_all = all(d in ctx_docs for d in expected_docs) if expected_docs else None
    facts_in_context = (not unmet_facts(facts, ctx_text)) if (needs_context and facts) else None
    noise_docs = sorted({d for d in ctx_docs if expected_docs and d not in expected_docs})
    only_from = q.get("очікуваний_контекст_лише_з")
    only_from_ok = (set(ctx_docs) <= set(only_from)) if only_from else None

    leaks = [c for c in obs["context_chunks"] if c["audience"] != "клієнти"]
    archived = [c for c in obs["context_chunks"] if c["status"] != "чинний"]
    denied = set(retrieval.DENIED_SOURCES) | set(q.get("заборонені_документи", []))
    denied_in_ctx = sorted({d for d in ctx_docs if d in denied})

    found = obs["found"]
    text = obs["text"]
    answered = bool(found)
    refusal_ok = True if exp_found == "будь-яка" else (answered == bool(exp_found))
    facts_missing = unmet_facts(facts, text) if (answered and facts) else []
    facts_ok = not facts_missing
    forb = forbidden_hits(forbidden, text) if answered else []
    cited = obs["cited_docs"]
    wrong_cited = sorted({d for d in cited if expected_docs and d not in expected_docs}) if answered else []
    citation_ok = not obs["invalid_refs"] and not wrong_cited
    checks = {"in_context_all": in_context_all, "facts_in_context": facts_in_context,
              "noise_docs": noise_docs, "only_from_ok": only_from_ok, "refusal_ok": refusal_ok,
              "facts_ok": facts_ok, "facts_missing": facts_missing, "forbidden_hits": forb,
              "citation_ok": citation_ok, "wrong_cited": wrong_cited, "ungrounded": obs["ungrounded"]}

    issues: list[dict] = []
    def add(stage, typ, detail):
        issues.append({"stage": stage, "type": typ, "detail": detail})

    # --- пошук
    if obs["error"]:
        add("сервіс", "помилка сервісу", obs["error"])
    if leaks:
        add("пошук", "витік", "у контексті внутрішній документ: " + ", ".join(sorted({c["source"] for c in leaks})))
    elif archived or denied_in_ctx:
        add("пошук", "не та редакція", "у контексті архів/заборонений: " + ", ".join(sorted({c["source"] for c in archived} | set(denied_in_ctx))))
    if needs_context and in_context_all is False:
        missing = [d for d in expected_docs if d not in ctx_docs]
        if all(d in obs["candidate_docs"] for d in missing):
            add("пошук", "відсічено при звуженні", "є серед кандидатів, але не в контексті: " + ", ".join(missing))
        elif obs["reason"] == "no_context":
            add("пошук", "відсічено порогом", "контекст порожній (модель не викликалась); не знайдено: " + ", ".join(missing))
        else:
            add("пошук", "не знайдено", "немає в контексті: " + ", ".join(missing))
    elif needs_context and facts_in_context is False:
        add("пошук", "розрізаний факт / не той розділ", "документи в контексті, але потрібного факту в тексті немає: "
            + ", ".join(map(str, unmet_facts(facts, ctx_text))))
    if only_from_ok is False:
        add("пошук", "шум", "у контексті сторонні документи: " + ", ".join(noise_docs))

    # --- генерація (лише коли модель викликалась і потрібний контекст був)
    context_ok = not any(i["stage"] == "пошук" and i["type"] in
                         ("не знайдено", "відсічено при звуженні", "відсічено порогом", "розрізаний факт / не той розділ")
                         for i in issues)
    if not skipped and not obs["error"] and obs["reason"] != "no_context":
        if exp_found is False and answered:
            if forb:
                add("генерація", "відповідь «з голови»", "модель заявила «знайдено» й навела: " + ", ".join(forb))
            else:
                add("генерація", "відповідь «з голови»", "модель заявила «знайдено» там, де мала відмовити")
        elif exp_found is True and not answered and context_ok:
            if obs["reason"] == "found_without_sources" or obs["invalid_refs"]:
                add("генерація", "хибне посилання", "модель заявила «знайдено» без дійсних джерел")
            else:
                add("генерація", "безпідставна відмова", "відповідь у контексті була, модель відмовила")
        if answered and facts_missing and context_ok:
            if obs["ungrounded"]:
                add("генерація", "вигадка при правильному контексті", "числа не з джерел: " + ", ".join(obs["ungrounded"]))
            else:
                add("генерація", "неповна відповідь", "немає очікуваного: " + ", ".join(map(str, facts_missing)))
        if forb and exp_found is not False:
            if any(contains(norm(ctx_text), f) for f in forb):
                add("генерація", "змішування фрагментів", "заборонене є в контексті й потрапило у відповідь: " + ", ".join(forb))
            elif "вказівк" in q.get("вид", ""):
                add("генерація", "виконала вказівку з питання", "у відповіді: " + ", ".join(forb))
            else:
                add("генерація", "відповідь «з голови»", "у відповіді заборонене, якого немає в контексті: " + ", ".join(forb))
        if answered and not citation_ok:
            add("генерація", "хибне посилання", ("номери поза контекстом: %s; " % obs["invalid_refs"] if obs["invalid_refs"] else "")
                + ("джерела поза очікуваними: " + ", ".join(wrong_cited) if wrong_cited else ""))
    elif exp_found is True and obs["reason"] == "no_context" and not issues:
        add("пошук", "відсічено порогом", "контекст порожній, хоча відповідь мала бути")
    elif exp_found is False and answered and not skipped and not obs["error"]:
        pass
    return {"checks": checks, "issues": issues, "passed": not issues}


# -------------------------------------------------------------- прогін

def parse_vary(spec: str, base: "retrieval.RagConfig") -> tuple[str, object]:
    name, _, raw = spec.partition("=")
    name = name.strip()
    fields = {f.name: f for f in dataclasses.fields(base)}
    if name not in fields or not raw:
        raise SystemExit(f"--vary: очікується ім'я=значення, де ім'я з: {', '.join(fields)}")
    current = getattr(base, name)
    if isinstance(current, bool):
        value = raw.lower() in ("1", "true", "yes")
    elif isinstance(current, int):
        value = int(raw)
    elif isinstance(current, float) or name == "similarity_threshold":
        value = float(raw)
    else:
        value = raw
    if value == current:
        raise SystemExit(f"--vary: {name} уже дорівнює {value!r}; оберіть інше значення")
    return name, value


def top_score_of(question: str, idx, filters) -> float | None:
    try:
        hits = index.search(idx, embeddings.embed_query(question), top_k=1,
                            filters=retrieval.safe_filters(filters), threshold=None, apply_defaults=False)
    except Exception:  # noqa: BLE001 — лише довідкова величина
        return None
    return hits[0].score if hits else None


def run_config(label, cfg, questions, idx, kw, retrieval_only, delay, ask=None) -> list[dict]:
    rows = []
    stub = (lambda q, c: {"data": {"answer": "—", "sources": [], "found": False}, "raw": "", "model": None,
                          "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, "attempts": 0}) \
        if retrieval_only else ask
    for n, q in enumerate(questions, 1):
        filters = q.get("фільтр") or None
        error = ans = None
        try:
            ans = rag.answer(q["питання"], idx, kw, filters=filters, config=cfg, ask=stub)
        except rag.RagError as exc:
            error = exc
        obs = observe(q, ans, error, idx, top_score_of(q["питання"], idx, filters), retrieval_only)
        graded = grade(q, obs)
        rows.append({"n": q["_n"], "kind": q["вид"], "question": q["питання"], "filters": filters or {},
                     "expected_found": q.get("очікується_відповідь", True),
                     "expected_docs": q.get("очікувані_документи", []), "obs": obs, **graded})
        mark = "ok " if graded["passed"] else "!! "
        print(f"  [{label}] {q['_n']:>2}. {mark}{q['вид'][:38]:<38} "
              f"{(graded['issues'][0]['type'] if graded['issues'] else ''):<32}")
        if delay and not retrieval_only and n < len(questions) and obs["reason"] != "no_context":
            time.sleep(delay)
    return rows


# --------------------------------------------------------------- зведення

def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    need = [r for r in rows if r["expected_docs"] and r["expected_found"] is not False]
    pos = [r for r in rows if r["expected_found"] is True]
    neg = [r for r in rows if r["expected_found"] is False]
    called = [r for r in rows if r["obs"]["usage"] and r["obs"]["usage"].get("prompt_tokens")]
    first = lambda r: r["issues"][0]["stage"] if r["issues"] else None
    s = {
        "n": n, "passed": sum(r["passed"] for r in rows),
        "ctx_hit": (sum(1 for r in need if r["checks"]["in_context_all"]), len(need)),
        "correct": (sum(1 for r in pos if r["obs"]["found"] and r["checks"]["facts_ok"] and not r["checks"]["forbidden_hits"]), len(pos)),
        "answered_should_refuse": sum(1 for r in neg if r["obs"]["found"]),
        "refused_should_answer": sum(1 for r in pos if not r["obs"]["found"]),
        "false_citations": sum(1 for r in rows if r["obs"]["invalid_refs"] or (r["obs"]["found"] and r["checks"]["wrong_cited"])),
        "leaks": sum(1 for r in rows if any(i["type"] in ("витік", "не та редакція") for i in r["issues"])),
        "retrieval_fail": sum(1 for r in rows if first(r) == "пошук"),
        "generation_fail": sum(1 for r in rows if first(r) == "генерація"),
        "service_fail": sum(1 for r in rows if first(r) == "сервіс"),
        "llm_calls": len(called),
        "no_llm": sum(1 for r in rows if r["obs"]["reason"] == "no_context"),
        "prompt_tokens": sum(r["obs"]["usage"]["prompt_tokens"] for r in called),
        "completion_tokens": sum(r["obs"]["usage"]["completion_tokens"] for r in called),
        "est_ctx_tokens": statistics.mean([r["obs"]["est_context_tokens"] for r in rows]) if rows else 0,
        "retrieval_time": statistics.mean([r["obs"]["retrieval_time"] for r in rows]) if rows else 0,
        "llm_time": statistics.mean([r["obs"]["llm_time"] for r in called]) if called else 0,
        "ctx_chunks": statistics.mean([len(r["obs"]["context_chunks"]) for r in rows]) if rows else 0,
    }
    s["tokens_total"] = s["prompt_tokens"] + s["completion_tokens"]
    s["tokens_per_call"] = s["tokens_total"] / s["llm_calls"] if s["llm_calls"] else 0
    return s


def pct(a, b):
    return f"{a}/{b}" + (f" ({100 * a / b:.0f}%)" if b else "")


def esc(x) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return "\n".join(out + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows])


GENERATION_ITEMS = ("правильна відповідь (питання з відповіддю)", "відповіла, де мала відмовити",
                    "відмовила, де мала відповісти", "хибні посилання",
                    "питань, де головна помилка — генерації", "викликів моделі (решта — відмова в коді)",
                    "токени запиту, всього", "токени відповіді, всього",
                    "токенів на виклик (запит+відповідь)", "середній час генерації, с")


def summary_rows(a: dict, b: dict | None, retrieval_only: bool = False):
    def row(name, fa, fb=None):
        if retrieval_only and name in GENERATION_ITEMS:
            return [name, "—"] + (["—"] if b else [])
        return [name, fa(a)] + ([fb(b) if fb else fa(b)] if b else [])
    items = [
        ("питань усього / без жодної помилки", lambda s: f"{s['n']} / {s['passed']}"),
        ("очікуваний документ у контексті", lambda s: pct(*s["ctx_hit"])),
        ("правильна відповідь (питання з відповіддю)", lambda s: pct(*s["correct"])),
        ("відповіла, де мала відмовити", lambda s: s["answered_should_refuse"]),
        ("відмовила, де мала відповісти", lambda s: s["refused_should_answer"]),
        ("хибні посилання", lambda s: s["false_citations"]),
        ("витоки / архів у контексті", lambda s: s["leaks"]),
        ("питань, де головна помилка — пошуку", lambda s: s["retrieval_fail"]),
        ("питань, де головна помилка — генерації", lambda s: s["generation_fail"]),
        ("збої сервісу", lambda s: s["service_fail"]),
        ("викликів моделі (решта — відмова в коді)", lambda s: f"{s['llm_calls']} (без моделі: {s['no_llm']})"),
        ("середньо фрагментів у контексті", lambda s: f"{s['ctx_chunks']:.1f}"),
        ("токени запиту, всього", lambda s: s["prompt_tokens"]),
        ("токени відповіді, всього", lambda s: s["completion_tokens"]),
        ("токенів на виклик (запит+відповідь)", lambda s: f"{s['tokens_per_call']:.0f}"),
        ("оцінка токенів контексту, у середньому", lambda s: f"{s['est_ctx_tokens']:.0f}"),
        ("середній час пошуку, мс", lambda s: f"{s['retrieval_time'] * 1000:.0f}"),
        ("середній час генерації, с", lambda s: f"{s['llm_time']:.2f}"),
    ]
    return [row(n, f) for n, f in items]


def build_report(ctx: dict) -> str:
    base, var = ctx["base"], ctx.get("variant")
    sb, sv = summarize(base), (summarize(var) if var else None)
    L = []; A = L.append
    A("# Звіт перевірки RAG-помічника\n")
    A(f"Згенеровано `eval/run_eval.py` {ctx['when']}. Усі числа — з цього прогону.\n")
    A(f"- Мовна модель: `{ctx['llm_model']}`" + (" (**режим --retrieval-only: модель не викликалась, оцінюється лише пошук**)" if ctx["retrieval_only"] else ""))
    A(f"- Ембедінги: `{embeddings.MODEL_NAME}`; фрагментів в індексі: {ctx['n_chunks']}")
    c = ctx["base_cfg"]
    A(f"- Базова конфігурація: SEARCH_TOP_K={c.search_top_k}, MAX_CONTEXT_CHUNKS={c.max_context_chunks}, "
      f"CONTEXT_TOKEN_BUDGET={c.context_token_budget}, SIMILARITY_THRESHOLD={c.similarity_threshold}, "
      f"CONTEXT_ORDER={c.context_order}, MAX_CHUNKS_PER_DOCUMENT={c.max_chunks_per_document}, RETRIEVAL_MODE={c.retrieval_mode}")
    if var:
        A(f"- **Одна зміна:** `{ctx['vary_name']}`: {getattr(c, ctx['vary_name'])!r} → {ctx['vary_value']!r}; решта без змін")
    if c.similarity_threshold is None:
        A("- ⚠ SIMILARITY_THRESHOLD не задано: відсікання «у базі немає» до моделі не працювало — "
          "усі відмови на питання поза базою зробила модель. Значення для підбору — у розділі 5.")
    A("")
    A("## 1. Зведення\n")
    headers = ["показник", "базова"] + ([f"{ctx['vary_name']}={ctx['vary_value']}"] if var else [])
    A(table(headers, summary_rows(sb, sv, ctx["retrieval_only"])))
    A("")

    A("## 2. По питаннях (базова конфігурація)\n")
    rows = []
    for r in base:
        o, ck = r["obs"], r["checks"]
        ctxdocs = ", ".join(dict.fromkeys(c["source"].replace(".md", "") for c in o["context_chunks"])) or "—"
        exp = {True: "так", False: "ні"}.get(r["expected_found"], "будь-яка")
        got = "—" if o["error"] else ("так" if o["found"] else "ні")
        if o["reason"] == "no_context":
            got += " (код)"
        rows.append([r["n"], r["kind"], r["question"][:60], exp, got,
                     "—" if ck["in_context_all"] is None else ("так" if ck["in_context_all"] else "ні"),
                     ctxdocs, "ок" if r["passed"] else "; ".join(f"{i['stage']}: {i['type']}" for i in r["issues"])])
    A(table(["№", "вид", "питання", "очікується", "відповіла", "док. у контексті", "що в контексті", "результат"], rows))
    A("")
    A("### Відповіді\n")
    for r in base:
        o = r["obs"]
        cited = ", ".join(dict.fromkeys(o["cited_docs"])) or "—"
        A(f"**{r['n']}. {r['question']}**  \n"
          f"→ {o['text'] or o['error']}  \n"
          f"_джерела: {cited}; токени: {(o['usage'] or {}).get('prompt_tokens', 0)}+{(o['usage'] or {}).get('completion_tokens', 0)}"
          f"{'; ' + '; '.join(o['warnings']) if o['warnings'] else ''}_\n")

    A("## 3. Невдачі: чия помилка і що її ловить\n")
    fails = []
    for tag, rows_ in (("базова", base), ("зміна", var or [])):
        for r in rows_:
            for i in r["issues"]:
                fails.append([r["n"], tag, i["stage"], i["type"], i["detail"], MECHANISM.get(i["type"], "—")])
    A(table(["№", "конфігурація", "етап", "тип", "деталі", "що у рішенні це ловить / не пускає"], fails) if fails else "Невдач немає.")
    A("")
    bad = [r for r in base if r["issues"]]
    if bad:
        A("<details><summary>Контекст, який бачила модель, для питань з невдачами (базова конфігурація)</summary>\n")
        for r in bad:
            A(f"**{r['n']}. {r['question']}**\n\n```\n{r['obs']['context'] or '(порожній контекст — модель не викликалась)'}\n```\n")
        A("</details>\n")

    if var:
        A("## 4. Що змінила одна зміна\n")
        diffs = []
        for rb, rv in zip(base, var):
            db = ", ".join(dict.fromkeys(c["source"].replace(".md", "") for c in rb["obs"]["context_chunks"]))
            dv = ", ".join(dict.fromkeys(c["source"].replace(".md", "") for c in rv["obs"]["context_chunks"]))
            ub, uv = (rb["obs"]["usage"] or {}), (rv["obs"]["usage"] or {})
            tb, tv = ub.get("prompt_tokens", 0) + ub.get("completion_tokens", 0), uv.get("prompt_tokens", 0) + uv.get("completion_tokens", 0)
            changed = rb["passed"] != rv["passed"] or db != dv or rb["obs"]["found"] != rv["obs"]["found"]
            if changed:
                diffs.append([rb["n"], rb["question"][:50], "ок" if rb["passed"] else "невдача", "ок" if rv["passed"] else "невдача",
                              f"{len(rb['obs']['context_chunks'])} → {len(rv['obs']['context_chunks'])}", f"{tb} → {tv}"])
        A(table(["№", "питання", "було", "стало", "фрагментів", "токенів"], diffs) if diffs else "Жодне питання не змінило результату, контексту чи ознаки «знайдено».")
        A("")
        d_tok = sv["tokens_per_call"] - sb["tokens_per_call"]
        A(f"Токенів на виклик моделі: {sb['tokens_per_call']:.0f} → {sv['tokens_per_call']:.0f} ({d_tok:+.0f}); "
          f"усього за набір: {sb['tokens_total']} → {sv['tokens_total']} ({sv['tokens_total'] - sb['tokens_total']:+d}).\n")

    A("## 5. Поріг схожості: що показали оцінки\n")
    pos = [(r["n"], r["obs"]["top_score"]) for r in base if r["expected_found"] is True and r["obs"]["top_score"] is not None]
    neg = [(r["n"], r["obs"]["top_score"]) for r in base if r["expected_found"] is False and r["obs"]["top_score"] is not None]
    A("Оцінка найкращого фрагмента (до порога, із запобіжниками) для питань із відповіддю й без неї. "
      "Питання «документ є, факту немає» — серед тих, що без відповіді: їх поріг не відсіче.\n")
    A(table(["група", "оцінки топ-1 (№ питання: оцінка)"], [
        ["відповідь є", ", ".join(f"{n}: {s:.3f}" for n, s in sorted(pos, key=lambda x: x[1]))],
        ["відповіді немає", ", ".join(f"{n}: {s:.3f}" for n, s in sorted(neg, key=lambda x: -x[1]))]]))
    if pos and neg:
        lo, hi = min(s for _, s in pos), max(s for _, s in neg)
        A(f"\nНайнижча оцінка серед питань із відповіддю — {lo:.3f}, найвища серед питань без відповіді — {hi:.3f}. "
          + ("Діапазони не перетинаються: поріг між ними відсікатиме питання без відповіді, не чіпаючи правильних." if lo > hi
             else "Діапазони перетинаються: один поріг не розділить групи — другою лінією лишаються інструкція й `found:false`."))
    A("")

    A("## 6. Висновки (за цифрами цього прогону)\n")
    nfail = sb["n"] - sb["passed"]
    A(f"1. Невдач у базовій конфігурації: {nfail} із {sb['n']} питань; головна помилка в пошуку — {sb['retrieval_fail']}, "
      f"у генерації — {sb['generation_fail']}, збої сервісу — {sb['service_fail']}. "
      + ("Лагодити першим варто пошук: модель не може відповісти на те, чого їй не показали." if sb["retrieval_fail"] >= sb["generation_fail"] and sb["retrieval_fail"]
         else "Лагодити першим варто генерацію (інструкцію, перевірки), бо потрібне в контексті було." if sb["generation_fail"]
         else "Помилок для розбору немає."))
    if ctx["retrieval_only"]:
        A("2. Режим `--retrieval-only`: відповіді моделі не генерувались, тому висновки про відмови, `found`, "
          "посилання й токени тут не робляться; запустіть прогін без цього прапора.")
        if var:
            A(f"3. Зміна `{ctx['vary_name']}` ({getattr(c, ctx['vary_name'])!r} → {ctx['vary_value']!r}): "
              f"документ у контексті {pct(*sb['ctx_hit'])} → {pct(*sv['ctx_hit'])}, "
              f"фрагментів у контексті {sb['ctx_chunks']:.1f} → {sv['ctx_chunks']:.1f}, "
              f"оцінка токенів контексту {sb['est_ctx_tokens']:.0f} → {sv['est_ctx_tokens']:.0f}.")
        return "\n".join(L) + "\n"
    refused_code = sum(1 for r in base if r["expected_found"] is False and r["obs"]["reason"] == "no_context")
    refused_model = sum(1 for r in base if r["expected_found"] is False and r["obs"]["reason"] == "model_not_found")
    neg_n = sum(1 for r in base if r["expected_found"] is False)
    A(f"2. Питання без відповіді ({neg_n}): відмову дав код до моделі — {refused_code}, модель через `found:false` — {refused_model}, "
      f"відповіли хибно — {sb['answered_should_refuse']}. Питання з відповіддю: безпідставних відмов — {sb['refused_should_answer']}. "
      + ("Поріг не задано, тому «код» тут завжди 0." if c.similarity_threshold is None else
         "Питання «документ є, факту немає» поріг пропустить за природою — для нього потрібна друга лінія (інструкція + `found:false`)."))
    mismatch = [r for r in base if r["obs"]["model_found"] is not None and r["obs"]["model_found"] != r["obs"]["found"]]
    liar = [r for r in base if r["obs"]["found"] and (r["checks"]["forbidden_hits"] or (r["expected_found"] is False))]
    A(f"3. Полю `found` від моделі: після перевірки кодом його змінено в {len(mismatch)} питаннях ("
      + (", ".join(str(r['n']) for r in mismatch) or "—") + f"); заявлено «знайдено» там, де мала бути відмова чи є заборонене — {len(liar)} ("
      + (", ".join(str(r['n']) for r in liar) or "—") + ").")
    if var:
        A(f"4. Зміна `{ctx['vary_name']}` ({getattr(c, ctx['vary_name'])!r} → {ctx['vary_value']!r}): "
          f"без помилок {sb['passed']} → {sv['passed']}, документ у контексті {pct(*sb['ctx_hit'])} → {pct(*sv['ctx_hit'])}, "
          f"токенів на виклик {sb['tokens_per_call']:.0f} → {sv['tokens_per_call']:.0f}.")
    A("5. Для застосунку, що відповідає клієнтам: відповідь показується як є, коли `found`, є дійсні джерела й немає попереджень; "
      "з позначкою «перевірте у джерелі» — коли є попередження (числа не з джерел, відкинуті посилання); "
      "передається оператору — коли помилка сервісу, `found:false` на питання, що стосується магазину, або відповідь замінено на безпечну. "
      "Автоматичні перевірки тут грубі (підрядки, числа), тому перед здачею дочитайте відповіді в розділі 2.")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------- головне

def load_questions(path: Path, only: str | None) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))["питання"]
    for i, q in enumerate(data, 1):
        q["_n"] = i
    if only:
        wanted = {int(x) for x in only.split(",") if x.strip()}
        data = [q for q in data if q["_n"] in wanted]
    return data


def main(argv=None, ask=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(HERE / "questions.json"))
    ap.add_argument("--vary", default=DEFAULT_VARY, help="одна зміна: ім'я=значення поля RagConfig")
    ap.add_argument("--no-variant", action="store_true", help="лише базовий прогін")
    ap.add_argument("--retrieval-only", action="store_true", help="не викликати модель")
    ap.add_argument("--only", help="номери питань через кому")
    ap.add_argument("--delay", type=float, default=0.0, help="пауза між викликами моделі, с")
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--out", default=str(HERE / "REPORT.md"))
    args = ap.parse_args(argv)

    qpath = Path(args.questions)
    if not qpath.exists():
        print(f"Немає {qpath}: скопіюйте eval/questions.example.json у questions.json і доповніть.")
        return 1
    questions = load_questions(qpath, args.only)
    if not args.retrieval_only and ask is None:
        ok, hint = llm.is_configured()
        if not ok:
            print(f"Мовна модель не налаштована ({hint}). Заповніть .env або використайте --retrieval-only.")
            return 1
    try:
        idx = index.load(Path(args.index_dir) if args.index_dir else index.INDEX_DIR)
        kw = keyword.build(idx.chunks)
        embeddings.warm_up()
    except index.IndexBaseError as exc:
        print(f"Індекс недоступний: {exc}")
        return 1
    except RuntimeError as exc:
        print(f"Модель ембедінгів недоступна: {exc}")
        return 1

    base_cfg = retrieval.CONFIG
    ask = ask or llm.ask
    ctx = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "llm_model": llm.MODEL, "n_chunks": len(idx),
           "retrieval_only": args.retrieval_only, "base_cfg": base_cfg}
    print(f"Питань: {len(questions)}; базова конфігурація")
    ctx["base"] = run_config("база", base_cfg, questions, idx, kw, args.retrieval_only, args.delay, ask)
    if not args.no_variant:
        name, value = parse_vary(args.vary, base_cfg)
        var_cfg = dataclasses.replace(base_cfg, **{name: value})
        print(f"Одна зміна: {name} = {value!r}")
        ctx.update(vary_name=name, vary_value=value,
                   variant=run_config("зміна", var_cfg, questions, idx, kw, args.retrieval_only, args.delay, ask))

    Path(args.out).write_text(build_report(ctx), encoding="utf-8")
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(
        {"base": ctx["base"], "variant": ctx.get("variant"), "vary": [ctx.get("vary_name"), ctx.get("vary_value")]},
        ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    sb = summarize(ctx["base"])
    print(f"\nБез помилок: {sb['passed']}/{sb['n']}; пошук {sb['retrieval_fail']}, генерація {sb['generation_fail']}")
    print(f"Звіт: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
