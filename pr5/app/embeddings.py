"""Модуль ембедінгів: єдине місце застосунку, яке знає, яка модель
перетворює текст на вектор і як її викликати.

Індекс (`app/index.py`) і веб-рівень (`app/main.py`) отримують звідси
готові вектори й не знають, локальна це модель чи API. Замінивши модель
тут, ви не змінюєте решту коду — але маєте перебудувати індекс: вектори
різних моделей непорівнянні.

Рішення:

* Модель — локальна, `sentence-transformers`; за замовчуванням
  `intfloat/multilingual-e5-small` (багатомовна, 384 виміри, 512 токенів
  входу, працює на CPU).
* Префікси. Картка E5 вимагає `query: ` для запиту й `passage: ` для
  фрагмента; без них модель не падає, а лише гірше ранжує. Для моделей
  інших сімейств префікси за замовчуванням вимкнені. Налаштування
  `EMBEDDING_PREFIXES=auto|on|off` у `.env`.
* Вектори нормалізуються (`normalize_embeddings=True`): косинусна
  схожість тоді дорівнює скалярному добутку, і пошук — одне множення
  матриці на вектор.
* Модель створюється один раз (`get_model` кешується) і не на кожен запит.
* `sentence_transformers` імпортується лише при першому зверненні до
  моделі, тож застосунок і тести стартують і без неї.
"""

import os
import threading

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Назва моделі ембедінгів. Для локальної моделі — ідентифікатор на
# Hugging Face Hub; для моделі через API — назва в провайдера.
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))


def _prefixes_enabled(model_name: str) -> bool:
    mode = os.getenv("EMBEDDING_PREFIXES", "auto").strip().lower()
    if mode in ("on", "1", "true", "yes"):
        return True
    if mode in ("off", "0", "false", "no"):
        return False
    return "e5" in model_name.lower()


# Чи додавати префікси `query: ` / `passage: `. Модульна змінна, щоб
# експеримент порівняння міг вимкнути їх, не чіпаючи `.env`.
USE_PREFIXES: bool = _prefixes_enabled(MODEL_NAME)

_model = None
_lock = threading.Lock()


def get_model():
    """Повернути готову до роботи модель (створюється один раз).

    Потокобезпечно: перший виклик вантажить модель, наступні повертають
    ту саму. Помилка завантаження (немає пакета, немає мережі для першого
    завантаження) піднімається як `RuntimeError` із поясненням.
    """
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "не встановлено sentence-transformers: "
                    "py -m pip install --user -r requirements.txt"
                ) from exc
            try:
                _model = SentenceTransformer(MODEL_NAME)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"не вдалося завантажити модель {MODEL_NAME}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
    return _model


def warm_up() -> None:
    """Завантажити модель і зробити пробне кодування (щоб перший запит
    користувача не платив за ініціалізацію)."""
    embed_query("прогрів")


def _encode(texts: list[str]) -> np.ndarray:
    vectors = get_model().encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_passages(texts: list[str]) -> np.ndarray:
    """Перетворити тексти фрагментів на вектори.

    Повертає масив розміру (кількість текстів × розмірність моделі) з
    нормалізованими рядками. Викликається під час індексування — для
    всієї колекції одразу, пакетами.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    prefix = PASSAGE_PREFIX if USE_PREFIXES else ""
    return _encode([prefix + t for t in texts])


def embed_query(text: str) -> np.ndarray:
    """Перетворити запит користувача на вектор тієї самої розмірності.

    Окрема функція навмисно: у моделей із префіксами запит кодується не
    так, як фрагмент. Повертає нормалізований одновимірний масив.
    """
    prefix = QUERY_PREFIX if USE_PREFIXES else ""
    return _encode([prefix + text])[0]
