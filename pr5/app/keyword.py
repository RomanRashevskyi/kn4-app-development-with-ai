"""Пошук за ключовими словами (BM25) — точка порівняння для семантичного.

Той самий набір фрагментів, той самий формат влучень (`Hit`), ті самі
фільтри й ті самі запобіжники — інший спосіб ранжувати.

Рішення:

* BM25 (Okapi, k1=1.5, b=0.75) реалізовано на чистому Python з оберненим
  індексом — для цієї колекції зайвих залежностей не потрібно.
* Токенізація — одна функція для індексу й запиту: нижній регістр,
  апострофи (`ʼ ’ '`) прибираються («звʼязок» = «звязок»), слово — це
  літери/цифри, зʼєднані дефісом. Артикул `OR-X2-BLK` зберігається цілим
  і додатково розкладається на частини (`or`, `x2`, `blk`); код `E3`
  лишається токеном `e3`.
* Зведення до основи — необовʼязкове (`KEYWORD_STEM_LEN`, 0 = вимкнено):
  грубе усічення слів до N літер. Токени з цифрами й дефісами не чіпаються.
* Оцінка BM25 — не косинус: вона необмежена зверху й залежить від
  колекції та довжини запиту, тому з семантичною оцінкою її порівнювати
  не можна, лише ранжування.
* Текст для індексу — `Chunk.embed_text` («Назва | Розділ» + фрагмент),
  тобто те саме, що бачить модель.
"""

import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit, candidate_indices, normalize_filters

K1 = 1.5
B = 0.75

# Усічення слів до N літер (0 — без зведення до основи).
STEM_LEN = int(os.getenv("KEYWORD_STEM_LEN", "0"))

_APOSTROPHES = str.maketrans("", "", "ʼ’'`‘ʹ")
_TOKEN_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)


@dataclass
class KeywordIndex:
    """Обернений індекс: терм → [(номер фрагмента, частота)]."""

    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)
    postings: dict = field(default_factory=dict)
    doc_len: list = field(default_factory=list)
    avg_len: float = 0.0
    stem_len: int = 0


def _stem(token: str, stem_len: int) -> str:
    if stem_len and len(token) > stem_len and token.isalpha():
        return token[:stem_len]
    return token


def tokenize(text: str, stem_len: int | None = None) -> list[str]:
    """Розбити текст на слова для індексування й для запиту."""
    n = STEM_LEN if stem_len is None else stem_len
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower().translate(_APOSTROPHES)):
        if "-" in raw:
            out.append(raw)
            out.extend(_stem(p, n) for p in raw.split("-") if p)
        else:
            out.append(_stem(raw, n))
    return out


def build(chunks: list[Chunk], stem_len: int | None = None) -> KeywordIndex:
    """Зібрати індекс за словами з тих самих фрагментів, що й векторний."""
    n = STEM_LEN if stem_len is None else stem_len
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    lengths: list[int] = []
    for i, chunk in enumerate(chunks):
        tokens = tokenize(chunk.embed_text, n)
        lengths.append(len(tokens))
        for term, tf in Counter(tokens).items():
            postings[term].append((i, tf))
    avg = sum(lengths) / len(lengths) if lengths else 0.0
    return KeywordIndex(chunks=list(chunks), postings=dict(postings),
                        doc_len=lengths, avg_len=avg, stem_len=n)


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    apply_defaults: bool = True,
) -> list[Hit]:
    """Знайти фрагменти за словами запиту (BM25).

    Фільтри й запобіжники — ті самі, що в векторному пошуку, і так само
    діють до відбору top-k. Фрагменти без жодного збігу не повертаються.
    """
    if top_k < 1:
        raise ValueError("top_k має бути не меншим за 1")
    active = normalize_filters(filters, apply_defaults)
    n_docs = len(index.chunks)
    if n_docs == 0:
        return []
    allowed = set(candidate_indices(index.chunks, active).tolist())
    if not allowed:
        return []
    scores: dict[int, float] = defaultdict(float)
    for term in dict.fromkeys(tokenize(query, index.stem_len)):
        plist = index.postings.get(term)
        if not plist:
            continue
        df = len(plist)
        idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        for i, tf in plist:
            if i not in allowed:
                continue
            norm = 1 - B + B * index.doc_len[i] / (index.avg_len or 1.0)
            scores[i] += idf * tf * (K1 + 1) / (tf + K1 * norm)
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [Hit(chunk=index.chunks[i], score=float(s)) for i, s in ranked]
