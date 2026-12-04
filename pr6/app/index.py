"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Індекс — це вектори всіх фрагментів, самі фрагменти з метаданими й назва
моделі, якою вектори отримано. Він будується окремою командою
(`ingest.py`) і зберігається на диску, а застосунок при старті лише
читає його.

Рішення:

* Схожість — косинусна; вектори нормалізовані, тож це скалярний добуток:
  `vectors @ query_vec` дає схожість із усіма фрагментами одразу.
* Пошук — повний перебір. Для сотень і тисяч фрагментів це мілісекунди,
  і на відміну від наближених методів (HNSW, IVF) він не пропускає
  справжнього сусіда.
* Диск: `index/vectors.npy` (матриця N × d, float32) і `index/index.json`
  (назва моделі, параметри поділу, фрагменти з метаданими).
* Модель перевіряється при завантаженні: індекс, збудований іншою
  моделлю, — не «трохи гірший», а сміття, тому це помилка, а не
  попередження.
* Фільтри за метаданими застосовуються ДО відбору top-k: top-k
  рахується серед дозволених фрагментів і не «випаровується» після
  обрізання. Поріг — теж до обрізання (еквівалентно, бо видача
  відсортована).
* Запобіжник: без явного вибору користувача пошук повертає лише
  `audience = клієнти` і `status = чинний`. Він живе тут, на боці
  сервера, а не в інтерфейсі: сторінка не може «забути» його вмикнути.
  Скасувати його можна лише явним значенням (`"*"` — будь-яке, або
  конкретне, наприклад `персонал`). У помічнику для клієнтів (ПР6)
  цей виклик має робити код, а не користувач.
"""

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"
VECTORS_FILE = "vectors.npy"
META_FILE = "index.json"
FORMAT_VERSION = 1

# Скільки результатів повертати за замовчуванням і чи відсікати слабкі.
# Порожній поріг означає «без порога».
DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None

# Поля метаданих, за якими можна фільтрувати.
FILTER_FIELDS = ("category", "product", "audience", "status")
ANY = "*"                      # значення фільтра «без обмеження»
DEFAULT_FILTERS = {"audience": "клієнти", "status": "чинний"}


class IndexBaseError(Exception):
    """Базова помилка індексу (назва з підкресленням — щоб не затьмарювати
    вбудований IndexError)."""


class IndexNotBuiltError(IndexBaseError):
    """Індексу на диску немає."""


class IndexCorruptError(IndexBaseError):
    """Файли індексу пошкоджені або не збігаються між собою."""


class IndexModelMismatchError(IndexBaseError):
    """Індекс збудовано іншою моделлю (або іншими префіксами), ніж поточна."""


class UnknownFilterError(ValueError):
    """Фільтр за полем, якого не існує."""


@dataclass
class Hit:
    """Одне влучення пошуку: фрагмент і оцінка його схожості із запитом."""

    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    """Індекс у памʼяті.

    `vectors` — масив (кількість фрагментів × розмірність); рядок i
    відповідає `chunks[i]`. `model_name` — модель, якою отримано вектори.
    `extra` — параметри побудови (поділ, префікси, час).
    """

    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


# ------------------------------------------------------------- фільтри

def normalize_filters(filters: dict | None, apply_defaults: bool = True) -> dict:
    """Перевірити фільтри й додати запобіжники за замовчуванням.

    Повертає словник «поле → значення(-ня)», де значення `*` прибрано
    (воно означає «без обмеження»). Невідоме поле — `UnknownFilterError`.
    Значення — рядок або список рядків (будь-який із них).
    """
    filters = dict(filters or {})
    unknown = [k for k in filters if k not in FILTER_FIELDS]
    if unknown:
        raise UnknownFilterError(
            f"невідоме поле фільтра: {', '.join(map(str, unknown))}; "
            f"доступні: {', '.join(FILTER_FIELDS)}"
        )
    # порожнє значення (None / "") — «не задано»
    filters = {k: v for k, v in filters.items() if v not in (None, "", [])}
    if apply_defaults:
        for key, value in DEFAULT_FILTERS.items():
            filters.setdefault(key, value)
    for key, value in list(filters.items()):
        values = value if isinstance(value, (list, tuple, set)) else [value]
        if any(not isinstance(v, str) for v in values):
            raise UnknownFilterError(f"значення фільтра «{key}» має бути рядком")
        if ANY in values:
            del filters[key]
    return filters


def matches(chunk: Chunk, filters: dict) -> bool:
    """Чи задовольняє фрагмент усі умови (рівність без урахування регістру)."""
    for key, wanted in filters.items():
        values = wanted if isinstance(wanted, (list, tuple, set)) else [wanted]
        have = str(chunk.metadata.get(key, "")).strip().casefold()
        if have not in {v.strip().casefold() for v in values}:
            return False
    return True


def candidate_indices(chunks: list[Chunk], filters: dict) -> np.ndarray:
    """Номери фрагментів, що пройшли фільтри (до ранжування)."""
    if not filters:
        return np.arange(len(chunks))
    return np.array([i for i, c in enumerate(chunks) if matches(c, filters)], dtype=int)


# ----------------------------------------------------------- побудова

def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def build(
    chunks: list[Chunk],
    vectors: np.ndarray,
    model_name: str,
    extra: dict | None = None,
) -> SearchIndex:
    """Зібрати індекс із фрагментів і їхніх векторів.

    Перевіряє, що векторів стільки ж, скільки фрагментів, і нормалізує їх
    (для косинусної схожості через скалярний добуток).
    """
    vectors = np.asarray(vectors)
    if not model_name:
        raise ValueError("не вказано назву моделі")
    if vectors.ndim != 2:
        raise ValueError(f"вектори мають бути двовимірним масивом, а не {vectors.ndim}-вимірним")
    if vectors.shape[0] != len(chunks):
        raise ValueError(
            f"фрагментів {len(chunks)}, а векторів {vectors.shape[0]} — "
            "кількість має збігатися"
        )
    return SearchIndex(
        chunks=list(chunks),
        vectors=_normalize(vectors),
        model_name=model_name,
        extra=dict(extra or {}),
    )


# ------------------------------------------------------------- диск

def _chunk_to_json(c: Chunk) -> dict:
    return {"text": c.text, "source": c.source, "metadata": c.metadata, "context": c.context}


def _chunk_from_json(d: dict) -> Chunk:
    return Chunk(text=d["text"], source=d["source"],
                 metadata=d.get("metadata", {}), context=d.get("context", ""))


def save(index: SearchIndex, path: Path | None = None) -> None:
    """Зберегти індекс на диск: вектори — `.npy`, решта — `.json`."""
    path = Path(path) if path is not None else INDEX_DIR
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": FORMAT_VERSION,
        "model": index.model_name,
        "count": len(index),
        "dim": int(index.vectors.shape[1]) if index.vectors.ndim == 2 else 0,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "extra": index.extra,
        "chunks": [_chunk_to_json(c) for c in index.chunks],
    }
    # спершу тимчасові файли, потім підміна: обрив посередині запису не
    # лишить «половину» індексу
    tmp_vec = path / (VECTORS_FILE + ".tmp")
    tmp_meta = path / (META_FILE + ".tmp")
    with open(tmp_vec, "wb") as f:
        np.save(f, index.vectors.astype(np.float32))
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp_vec.replace(path / VECTORS_FILE)
    tmp_meta.replace(path / META_FILE)


def load(
    path: Path | None = None,
    expected_model: str | None = None,
    expected_prefixes: bool | None = None,
) -> SearchIndex:
    """Прочитати індекс із диска й перевірити, що він доречний.

    Піднімає:
    * `IndexNotBuiltError` — файлів немає;
    * `IndexCorruptError` — файли пошкоджені чи не збігаються;
    * `IndexModelMismatchError` — модель (чи префікси) індексу не збігається
      з поточною конфігурацією. Без аргументів порівнюється з
      `EMBEDDING_MODEL` із `.env`.
    """
    path = Path(path) if path is not None else INDEX_DIR
    vec_path, meta_path = path / VECTORS_FILE, path / META_FILE
    if not vec_path.exists() or not meta_path.exists():
        raise IndexNotBuiltError(
            "індекс не збудовано — виконайте у папці pr5: py ingest.py"
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vectors = np.load(vec_path, allow_pickle=False)
        chunks = [_chunk_from_json(d) for d in meta["chunks"]]
        model_name = meta["model"]
    except Exception as exc:  # noqa: BLE001
        raise IndexCorruptError(
            f"файли індексу пошкоджені ({type(exc).__name__}: {exc}) — "
            "перебудуйте його: py ingest.py"
        ) from exc
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise IndexCorruptError(
            f"у індексі {len(chunks)} фрагментів, а векторів "
            f"{vectors.shape[0] if vectors.ndim else 0} — перебудуйте його: py ingest.py"
        )

    if expected_model is None:
        from . import embeddings          # лише назва моделі, без її завантаження
        expected_model = embeddings.MODEL_NAME
        if expected_prefixes is None:
            expected_prefixes = embeddings.USE_PREFIXES
    if model_name != expected_model:
        raise IndexModelMismatchError(
            f"індекс збудовано моделлю «{model_name}», а в конфігурації "
            f"(.env, EMBEDDING_MODEL) — «{expected_model}». Вектори різних моделей "
            "непорівнянні: запустіть py ingest.py, щоб перебудувати індекс."
        )
    built_prefixes = meta.get("extra", {}).get("prefixes")
    if expected_prefixes is not None and built_prefixes is not None \
            and bool(built_prefixes) != bool(expected_prefixes):
        raise IndexModelMismatchError(
            f"індекс збудовано {'з' if built_prefixes else 'без'} префіксів "
            "query:/passage:, а поточна конфігурація — "
            f"{'з' if expected_prefixes else 'без'} них. Запустіть py ingest.py."
        )
    return SearchIndex(chunks=chunks, vectors=_normalize(vectors),
                       model_name=model_name, extra=meta.get("extra", {}))


# ------------------------------------------------------------ пошук

def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
    apply_defaults: bool = True,
) -> list[Hit]:
    """Знайти фрагменти, найближчі до вектора запиту.

    Порядок: фільтри за метаданими → схожість із дозволеними фрагментами
    → поріг → сортування за спаданням → top-k. Тому top-k ніколи не
    «з'їдається» фільтром після ранжування.

    `filters` — умови на метадані, напр. `{"category": "інструкція"}`;
    `apply_defaults=True` додає запобіжники `audience=клієнти`,
    `status=чинний` для полів, які користувач не задав. Невідоме поле —
    `UnknownFilterError`.
    """
    if top_k < 1:
        raise ValueError("top_k має бути не меншим за 1")
    active = normalize_filters(filters, apply_defaults)
    if len(index) == 0:
        return []
    q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if q.shape[0] != index.vectors.shape[1]:
        raise ValueError(
            f"розмірність запиту {q.shape[0]} не збігається з індексом "
            f"{index.vectors.shape[1]} — запит закодовано іншою моделлю?"
        )
    norm = float(np.linalg.norm(q))
    if norm > 0:
        q = q / norm

    candidates = candidate_indices(index.chunks, active)
    if candidates.size == 0:
        return []
    scores = index.vectors[candidates] @ q
    if threshold is not None:
        keep = scores >= threshold
        candidates, scores = candidates[keep], scores[keep]
    if candidates.size == 0:
        return []
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [Hit(chunk=index.chunks[int(candidates[i])], score=float(scores[i])) for i in order]
