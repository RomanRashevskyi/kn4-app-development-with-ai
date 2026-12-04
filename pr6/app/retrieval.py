"""Відбір фрагментів для моделі та збирання контексту.

Між пошуком із ПР5 і мовною моделлю стоїть шар, який вирішує, *що саме*
модель побачить. Пошук повертає влучення з оцінками; модель потребує
тексту — обмеженого за розміром, упорядкованого, з позначками джерел.

Рішення цього модуля:

* **Запобіжник безпеки — тут, у коді.** Для клієнтського запиту завжди
  діють `audience = клієнти` і `status = чинний`. Користувацькі фільтри
  дозволені лише за `product` і `category`; спроба передати `audience`,
  `status` чи невідоме поле — помилка (`FilterError`), а не мовчазне
  ігнорування. Крім того, після пошуку кожне влучення перевіряється ще
  раз (`is_client_safe`) — навіть якщо `index.py` колись зміниться.
* **Архівні редакції моделі не показуємо взагалі.** Показ обох редакцій —
  запрошення до суперечності («1500 чи 2000?»), а модель не відрізняє
  чинне від старого надійно. Ціна рішення: клієнт із замовленням 2025
  року отримає відповідь за чинними правилами; інструкція (`llm.py`)
  велить називати дату редакції.
* **Широкий пошук, вузький контекст.** Пошук бере `SEARCH_TOP_K`
  кандидатів, `build_context` лишає з них `MAX_CONTEXT_CHUNKS` у межах
  `CONTEXT_TOKEN_BUDGET`.
* **Поріг** `SIMILARITY_THRESHOLD` відсікає слабкі влучення; порожній
  результат означає «у базі знань немає» і модель не викликається.
* **Згортання дублікатів:** фрагмент, майже повністю охоплений уже
  відібраним (перекриття поділу), і понад `MAX_CHUNKS_PER_DOCUMENT`
  фрагментів одного документа відкидаються.
* **Порядок** (`CONTEXT_ORDER`): `ends` — найкращий першим, другий за
  якістю останнім, решта посередині (проти «lost in the middle»);
  `score` — за спаданням; `reverse` — найкращий останнім.
* Бюджет рахується оцінкою `символи / CHARS_PER_TOKEN`; найкращий
  фрагмент потрапляє в контекст завжди, навіть якщо він сам більший за
  бюджет, — порожній контекст за наявності влучень означав би хибне
  «у базі немає».
"""

import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass

from dotenv import load_dotenv

from . import embeddings
from . import index as vindex
from . import keyword as kwsearch
from .documents import Chunk
from .index import Hit, SearchIndex
from .keyword import KeywordIndex

load_dotenv()
log = logging.getLogger("rag.retrieval")

CLIENT_AUDIENCE = "клієнти"
CLIENT_STATUS = "чинний"
USER_FILTER_FIELDS = ("product", "category")
FORBIDDEN_USER_FILTERS = ("audience", "status")
# Друга лінія оборони: файли, які не можуть дійти до моделі, що б не стояло в метаданих.
DENIED_SOURCES = frozenset({"внутрішня-інструкція-оператора.md", "правила-доставка-2025.md"})

ORDERS = ("ends", "score", "reverse")
MODES = ("semantic", "hybrid")
RRF_K = 60


class FilterError(ValueError):
    """Недозволений або невідомий фільтр у запиті користувача."""


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


@dataclass(frozen=True)
class RagConfig:
    """Параметри відбору й збирання контексту (усі — з `.env`)."""

    search_top_k: int = 8
    max_context_chunks: int = 3
    context_token_budget: int = 1500
    similarity_threshold: float | None = None
    context_order: str = "ends"
    max_chunks_per_document: int = 2
    retrieval_mode: str = "semantic"
    chars_per_token: float = 3.0
    duplicate_overlap: float = 0.8

    def __post_init__(self) -> None:
        if self.search_top_k < 1 or self.max_context_chunks < 1 or self.context_token_budget < 1:
            raise ValueError("SEARCH_TOP_K, MAX_CONTEXT_CHUNKS і CONTEXT_TOKEN_BUDGET мають бути додатними")
        if self.context_order not in ORDERS:
            raise ValueError(f"CONTEXT_ORDER: {', '.join(ORDERS)}")
        if self.retrieval_mode not in MODES:
            raise ValueError(f"RETRIEVAL_MODE: {', '.join(MODES)}")
        if self.similarity_threshold is not None and not -1.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("SIMILARITY_THRESHOLD має бути в межах від -1 до 1")
        if self.chars_per_token <= 0:
            raise ValueError("CHARS_PER_TOKEN має бути додатним")

    @classmethod
    def from_env(cls) -> "RagConfig":
        th = _env("SIMILARITY_THRESHOLD")
        return cls(
            search_top_k=int(_env("SEARCH_TOP_K", default="8")),
            max_context_chunks=int(_env("MAX_CONTEXT_CHUNKS", "RAG_CONTEXT_CHUNKS", default="3")),
            context_token_budget=int(_env("CONTEXT_TOKEN_BUDGET", "RAG_CONTEXT_BUDGET", default="1500")),
            similarity_threshold=float(th) if th else None,
            context_order=_env("CONTEXT_ORDER", default="ends"),
            max_chunks_per_document=int(_env("MAX_CHUNKS_PER_DOCUMENT", default="2")),
            retrieval_mode=_env("RETRIEVAL_MODE", default="semantic"),
            chars_per_token=float(_env("CHARS_PER_TOKEN", default="3.0")),
        )


CONFIG = RagConfig.from_env()


@dataclass
class Source:
    """Джерело, показане моделі й користувачеві.

    `ref` — номер у контексті, на який модель посилається у відповіді.
    `chunk` — фрагмент із метаданими; `score` — косинусна оцінка пошуку.
    """

    ref: int
    chunk: Chunk
    score: float


def estimate_tokens(text: str, chars_per_token: float | None = None) -> int:
    """Груба оцінка кількості токенів: символи / CHARS_PER_TOKEN.

    Для кирилиці токенайзери дають ≈ 2–3 символи на токен, тож 3.0 —
    скоріше оптимістична оцінка; еталон — `usage` відповіді API.
    """
    cpt = CONFIG.chars_per_token if chars_per_token is None else chars_per_token
    return max(1, math.ceil(len(text) / cpt))


# ------------------------------------------------------------ безпека

def safe_filters(user_filters: dict | None) -> dict:
    """Перетворити фільтри користувача на фільтри пошуку.

    Користувач може лише звузити за `product`/`category`. Аудиторія й
    статус задаються тут і не змінюються. Значення `*` і порожні
    значення означають «без обмеження» для дозволених полів.
    """
    user = dict(user_filters or {})
    for key in user:
        if key in FORBIDDEN_USER_FILTERS:
            raise FilterError(f"фільтр «{key}» недоступний: він задається системою й не змінюється із запиту")
        if key not in USER_FILTER_FIELDS:
            raise FilterError(f"невідоме поле фільтра: {key}; доступні: {', '.join(USER_FILTER_FIELDS)}")
    safe: dict = {}
    for key, value in user.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        if any(not isinstance(v, str) for v in values):
            raise FilterError(f"значення фільтра «{key}» має бути рядком")
        values = [v.strip() for v in values if v.strip()]
        if not values or "*" in values:
            continue
        safe[key] = values if len(values) > 1 else values[0]
    safe["audience"] = CLIENT_AUDIENCE
    safe["status"] = CLIENT_STATUS
    return safe


def is_client_safe(chunk: Chunk) -> bool:
    """Чи можна показувати фрагмент моделі, коли питає клієнт."""
    meta = chunk.metadata
    return (
        str(meta.get("audience", "")).strip().casefold() == CLIENT_AUDIENCE
        and str(meta.get("status", "")).strip().casefold() == CLIENT_STATUS
        and chunk.source not in DENIED_SOURCES
    )


# ------------------------------------------------------------- відбір

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _is_duplicate(a: str, b: str, threshold: float) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return a.strip() == b.strip()
    return len(wa & wb) / min(len(wa), len(wb)) >= threshold


def collapse_duplicates(hits: list[Hit], config: RagConfig | None = None) -> list[Hit]:
    """Прибрати фрагменти, що майже повністю повторюють уже відібрані, і
    ті, що перевищують ліміт фрагментів одного документа. Порядок
    релевантності зберігається: лишається той, що вищий у видачі."""
    cfg = config or CONFIG
    selected: list[Hit] = []
    per_doc: Counter = Counter()
    for hit in hits:
        if cfg.max_chunks_per_document and per_doc[hit.chunk.source] >= cfg.max_chunks_per_document:
            continue
        if any(_is_duplicate(hit.chunk.text, s.chunk.text, cfg.duplicate_overlap) for s in selected):
            continue
        selected.append(hit)
        per_doc[hit.chunk.source] += 1
    return selected


def _key(chunk: Chunk) -> tuple:
    return (chunk.source, chunk.metadata.get("chunk_index"), chunk.text[:40])


def retrieve(
    query: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
    config: RagConfig | None = None,
) -> list[Hit]:
    """Знайти фрагменти, які варто показати моделі.

    Порядок: безпечні фільтри (до ранжування) → семантичний пошук з
    порогом → друга перевірка безпеки → [за `RETRIEVAL_MODE=hybrid`
    переупорядкування злиттям із BM25 (RRF) — лише серед тих, що пройшли
    поріг] → згортання дублікатів. Повертає до `SEARCH_TOP_K` влучень у
    порядку релевантності; порожній список — «у базі знань немає».
    `Hit.score` завжди косинусна оцінка. Піднімає `FilterError`.
    """
    cfg = config or CONFIG
    safe = safe_filters(filters)
    vector = embeddings.embed_query(query)
    hits = vindex.search(index, vector, top_k=cfg.search_top_k, filters=safe,
                         threshold=cfg.similarity_threshold, apply_defaults=False)
    allowed = [h for h in hits if is_client_safe(h.chunk)]
    if len(allowed) != len(hits):
        log.error("запобіжник спрацював: пошук повернув %d недозволених фрагментів", len(hits) - len(allowed))
    hits = allowed

    if cfg.retrieval_mode == "hybrid" and keyword_index is not None and len(hits) > 1:
        kw_hits = kwsearch.search(keyword_index, query, top_k=len(keyword_index.chunks),
                                  filters=safe, apply_defaults=False)
        kw_rank = {_key(h.chunk): r for r, h in enumerate(kw_hits, 1)}
        def fused(item: tuple[int, Hit]) -> float:
            r_sem, hit = item
            r_kw = kw_rank.get(_key(hit.chunk))
            return 1 / (RRF_K + r_sem) + (1 / (RRF_K + r_kw) if r_kw else 0.0)
        ranked = sorted(enumerate(hits, 1), key=fused, reverse=True)
        hits = [h for _, h in ranked]

    return collapse_duplicates(hits, cfg)


# ----------------------------------------------------------- контекст

def format_fragment(ref: int, chunk: Chunk) -> str:
    """`[1] Назва > Розділ (редакція: дата): «дослівний текст»`."""
    meta = chunk.metadata
    title = meta.get("title") or chunk.source
    heading = meta.get("heading") or ""
    date = meta.get("date") or meta.get("updated") or ""
    label = f"[{ref}] {title}" + (f" > {heading}" if heading else "") + (f" (редакція: {date})" if date else "")
    return f"{label}: «{chunk.text}»"


def order_hits(hits: list[Hit], order: str) -> list[Hit]:
    """Розташувати відібрані (у порядку релевантності) фрагменти в контексті."""
    if order == "score":
        return list(hits)
    if order == "reverse":
        return list(reversed(hits))
    front, back = [], []
    for i, hit in enumerate(hits):
        (front if i % 2 == 0 else back).append(hit)
    return front + back[::-1]


def build_context(
    hits: list[Hit],
    budget: int | None = None,
    max_chunks: int | None = None,
    config: RagConfig | None = None,
) -> tuple[str, list[Source]]:
    """Зібрати контекст для моделі й перелік джерел у тому самому порядку.

    Відбір: у порядку релевантності беремо фрагменти, доки не набрано
    `max_chunks`; фрагмент, що не вміщується в залишок бюджету, пропускаємо
    (менший, нижчий у списку, ще може вміститися); найкращий беремо
    завжди. Далі — упорядкування (`CONTEXT_ORDER`) і нумерація 1..n за
    місцем у тексті. Текст фрагментів — дослівно.
    """
    cfg = config or CONFIG
    budget = cfg.context_token_budget if budget is None else budget
    limit = cfg.max_context_chunks if max_chunks is None else max_chunks
    selected: list[Hit] = []
    used = 0
    for hit in hits:
        if len(selected) >= limit:
            break
        cost = estimate_tokens(format_fragment(len(selected) + 1, hit.chunk), cfg.chars_per_token)
        if selected and used + cost > budget:
            log.info("фрагмент %s не вміщується в бюджет (%d + %d > %d)", hit.chunk.source, used, cost, budget)
            continue
        selected.append(hit)
        used += cost
    ordered = order_hits(selected, cfg.context_order)
    sources = [Source(ref=i, chunk=h.chunk, score=h.score) for i, h in enumerate(ordered, 1)]
    context = "\n\n".join(format_fragment(s.ref, s.chunk) for s in sources)
    return context, sources
