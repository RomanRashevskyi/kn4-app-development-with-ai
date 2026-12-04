"""Конвеєр відповіді за базою знань: від питання до відповіді з джерелами.

Єдине місце, яке знає всі кроки: знайти фрагменти (`retrieval.retrieve`),
зібрати контекст (`retrieval.build_context`), спитати модель
(`llm.ask`), перевірити повернуте й скласти результат для веб-рівня.

Рішення:

* **Порожній контекст → модель не викликається.** Якщо після фільтрів і
  порога фрагментів немає, відповідь відома наперед (`NO_ANSWER_TEXT`):
  це детерміновано, коштує 0 токенів і не залежить від настрою моделі.
  Поріг, однак, не ловить питань на кшталт «скільки коштують Оріон X2»
  (документ про товар є, ціни немає) — для них друга лінія: інструкція
  моделі + `found: false`.
* **Полю `found` від моделі не довіряємо** (`check_answer`):
  - номер, якого не було в контексті, відкидається (і з `sources`, і з
    тексту), подія пишеться в журнал;
  - `found: true` без жодного дійсного джерела → відповідь замінюється
    безпечною (`UNVERIFIED_TEXT`), `found = false`;
  - `found: false` → джерела очищаються, а текст замінюється
    стандартною відмовою (текст моделі — лише в `raw_answer` для
    діагностики: за відмови модель теж може «пояснити» вигадкою);
  - число у відповіді, якого немає в процитованих фрагментах, не
    блокує відповідь, але дає `warnings` і `verified = False`: сторінка
    показує «перевірте у джерелі».
* **Джерела для клієнта** — лише підтверджені (процитовані й дійсні).
  **`retrieved`** — усі фрагменти, які бачила модель (для налагодження).
* Окремо міряються час пошуку (з кодуванням запиту) і час генерації
  (з повторами).
* Збої перетворюються на `RagError` із HTTP-статусом і зрозумілим
  повідомленням — веб-рівень не знає про `llm` чи `retrieval`.
"""

import logging
import re
import time
from dataclasses import dataclass, field

from . import llm, retrieval
from .index import Hit, SearchIndex
from .keyword import KeywordIndex
from .retrieval import RagConfig, Source

log = logging.getLogger("rag")

NO_ANSWER_TEXT = ("У базі знань магазину інформації з цього питання немає. "
                  "Спробуйте сформулювати питання інакше або зверніться до оператора підтримки.")
UNVERIFIED_TEXT = ("Не вдалося підтвердити відповідь документами бази знань, тому я не наводжу її. "
                   "Спробуйте уточнити питання або зверніться до оператора підтримки.")
LABEL_FOUND = "за базою знань"
LABEL_MISSING = "у базі немає"
MAX_QUESTION_LEN = 1000


# ------------------------------------------------------------- помилки

class RagError(Exception):
    """Помилка конвеєра, зрозуміла веб-рівню: статус і текст для користувача."""

    status_code = 500

    def __init__(self, message: str, *, kind: str = "error", retry_after: float | None = None):
        super().__init__(message)
        self.user_message = message
        self.kind = kind
        self.retry_after = retry_after


class BadRequestError(RagError):
    status_code = 400


class NotReadyError(RagError):
    status_code = 503


class UpstreamError(RagError):
    """Збій мовної моделі: статус залежить від виду збою."""

    _STATUS = {"timeout": 504, "rate_limit": 429, "auth": 503, "config": 503,
               "unavailable": 503, "bad_request": 502, "invalid_response": 502}

    def __init__(self, message: str, *, kind: str, retry_after: float | None = None):
        super().__init__(message, kind=kind, retry_after=retry_after)
        self.status_code = self._STATUS.get(kind, 502)


# ----------------------------------------------------------- результат

@dataclass
class Answer:
    """Результат конвеєра — те, з чим працює веб-рівень.

    `text` — відповідь для клієнта; `found` — чи вона ґрунтується на базі
    знань *після нашої перевірки*; `sources` — підтверджені джерела;
    `retrieved` — усе, що бачила модель (у порядку контексту);
    `elapsed` — `{"retrieval", "generation"}`; `usage` — токени.
    Діагностика: `reason`, `warnings`, `invalid_refs`, `raw_answer`,
    `candidates` (до звуження), `context` (точний текст контексту).
    """

    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None
    reason: str = "ok"
    warnings: list[str] = field(default_factory=list)
    invalid_refs: list[int] = field(default_factory=list)
    ungrounded_numbers: list[str] = field(default_factory=list)
    raw_answer: str | None = None
    model_found: bool | None = None
    candidates: list[Hit] = field(default_factory=list)
    context: str = ""
    attempts: int = 0

    @property
    def status(self) -> str:
        return LABEL_FOUND if self.found else LABEL_MISSING

    @property
    def verified(self) -> bool:
        return not self.warnings

    @property
    def retrieval_time(self) -> float:
        return self.elapsed.get("retrieval", 0.0)

    @property
    def llm_time(self) -> float:
        return self.elapsed.get("generation", 0.0)


# ------------------------------------------------------------- перевірка

_MARKER_RE = re.compile(r"\s?\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")
_NUM_RE = re.compile(r"\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?")


def _normalize_number(token: str) -> str:
    return re.sub(r"[ \u00a0\u202f]", "", token).replace(",", ".")


def extract_numbers(text: str) -> list[str]:
    """Числа з тексту в нормалізованому вигляді (`2 000` → `2000`, `2,5` → `2.5`)."""
    return [_normalize_number(m) for m in _NUM_RE.findall(text)]


def clean_markers(text: str, valid: set[int]) -> tuple[str, list[int], list[int]]:
    """Прибрати з тексту посилання на номери поза `valid`.

    Повертає (очищений текст, номери з дійсних, що трапились у тексті,
    недійсні номери). Маркер `[1, 9]` лишається як `[1]`.
    """
    seen: list[int] = []
    bad: list[int] = []

    def repl(match: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", match.group(1))]
        good = [n for n in nums if n in valid]
        for n in nums:
            if n in valid and n not in seen:
                seen.append(n)
            elif n not in valid and n not in bad:
                bad.append(n)
        return f" [{', '.join(map(str, good))}]" if good else ""

    return _MARKER_RE.sub(repl, text).strip(), seen, bad


@dataclass
class Checked:
    """Результат програмної перевірки відповіді моделі."""

    found: bool
    text: str
    refs: list[int]
    invalid_refs: list[int]
    reason: str
    warnings: list[str]
    ungrounded_numbers: list[str]


def check_answer(data: dict, sources: list[Source]) -> Checked:
    """Перевірити відповідь моделі за показаними їй джерелами.

    `data` — результат `schema.validate`. Правила — у докстрингу модуля.
    """
    shown = {s.ref: s for s in sources}
    declared = list(data["sources"])
    text, inline_ok, inline_bad = clean_markers(data["answer"], set(shown))
    invalid = sorted({r for r in declared if r not in shown} | set(inline_bad))
    warnings: list[str] = []
    if invalid:
        warnings.append(f"модель послалася на фрагменти, яких їй не показували: {invalid}")
        log.warning("хибні посилання моделі: %s (показано 1..%d)", invalid, len(shown))

    if not data["found"]:
        return Checked(False, NO_ANSWER_TEXT, [], invalid, "model_not_found", [], [])

    refs = sorted({r for r in declared if r in shown} | set(inline_ok))
    if not refs:
        log.warning("found=true без жодного дійсного джерела — відповідь замінено")
        return Checked(False, UNVERIFIED_TEXT, [], invalid, "found_without_sources",
                       warnings + ["модель заявила «знайдено», але не підтвердила джерелами"], [])

    cited_numbers = set()
    for r in refs:
        cited_numbers.update(extract_numbers(shown[r].chunk.text))
    body = _MARKER_RE.sub("", text)
    ungrounded = sorted({n for n in extract_numbers(body) if n not in cited_numbers})
    if ungrounded:
        warnings.append("у відповіді є числа, яких немає в процитованих джерелах: " + ", ".join(ungrounded))
        log.warning("неґрунтовані числа у відповіді: %s", ungrounded)
    reason = "ok" if not warnings else ("invalid_refs_removed" if invalid else "ungrounded_numbers")
    return Checked(True, text, refs, invalid, reason, warnings, ungrounded)


# --------------------------------------------------------------- конвеєр

def answer(
    question: str,
    index: SearchIndex | None,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
    *,
    config: RagConfig | None = None,
    ask=None,
) -> Answer:
    """Відповісти на питання за базою знань.

    `filters` — що обрав користувач (лише `product`/`category`);
    запобіжники — у `retrieval.retrieve`. `config` і `ask` потрібні
    перевірці й тестам (інша конфігурація, підміна моделі).
    Піднімає `RagError` та його нащадків.
    """
    cfg = config or retrieval.CONFIG
    ask = ask or llm.ask
    question = (question or "").strip()
    if not question:
        raise BadRequestError("порожнє питання — напишіть, що вас цікавить")
    if len(question) > MAX_QUESTION_LEN:
        raise BadRequestError(f"питання задовге: понад {MAX_QUESTION_LEN} символів")
    if index is None:
        raise NotReadyError("індекс не збудовано — виконайте у папці pr6: py ingest.py", kind="no_index")

    started = time.perf_counter()
    try:
        candidates = retrieval.retrieve(question, index, keyword_index, filters, config=cfg)
    except retrieval.FilterError as exc:
        raise BadRequestError(str(exc), kind="filter") from exc
    except RuntimeError as exc:           # модель ембедінгів не завантажилась
        raise NotReadyError(f"пошук недоступний: {exc}", kind="embeddings") from exc
    except ValueError as exc:
        raise BadRequestError(str(exc)) from exc
    context, sources = retrieval.build_context(candidates, config=cfg)
    t_retrieval = time.perf_counter() - started
    seen = [Hit(chunk=s.chunk, score=s.score) for s in sources]

    if not sources:                        # детерміновано, без моделі: 0 токенів
        return Answer(text=NO_ANSWER_TEXT, found=False, retrieved=[], model=None,
                      elapsed={"retrieval": t_retrieval, "generation": 0.0},
                      usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                      reason="no_context", candidates=candidates, context="")

    started = time.perf_counter()
    try:
        result = ask(question, context)
    except llm.LLMError as exc:
        raise UpstreamError(_upstream_message(exc), kind=exc.kind, retry_after=exc.retry_after) from exc
    t_generation = time.perf_counter() - started

    checked = check_answer(result["data"], sources)
    shown_sources = [s for s in sources if s.ref in checked.refs]
    return Answer(
        text=checked.text, found=checked.found, sources=shown_sources, retrieved=seen,
        model=result.get("model"), elapsed={"retrieval": t_retrieval, "generation": t_generation},
        usage=result.get("usage"), reason=checked.reason, warnings=checked.warnings,
        invalid_refs=checked.invalid_refs, ungrounded_numbers=checked.ungrounded_numbers,
        raw_answer=result["data"]["answer"], model_found=result["data"]["found"],
        candidates=candidates, context=context, attempts=result.get("attempts", 1),
    )


def _upstream_message(exc: "llm.LLMError") -> str:
    hints = {
        "timeout": "Модель не відповіла вчасно. Спробуйте ще раз за хвилину.",
        "rate_limit": "Перевищено ліміт запитів до моделі. Спробуйте трохи пізніше.",
        "auth": "Сервіс моделі недоступний через помилку доступу — зверніться до адміністратора.",
        "config": f"Мовна модель не налаштована: {exc.message}",
        "unavailable": "Сервіс моделі тимчасово недоступний. Спробуйте пізніше.",
        "bad_request": "Сервіс моделі відхилив запит — зверніться до адміністратора.",
        "invalid_response": "Модель повернула відповідь у неправильному форматі. Спробуйте ще раз.",
    }
    return hints.get(exc.kind, exc.message)


def is_ready() -> tuple[bool, str]:
    """Чи налаштована мовна модель (для /api/status)."""
    return llm.is_configured()
