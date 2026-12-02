"""Веб-рівень застосунку: сторінка пошуку і JSON-ендпоінти.

Цей файл не знає ані якою моделлю отримано вектори, ані як влаштований
індекс, ані як ранжує пошук за словами — усе це лишається в модулях
`app/embeddings.py`, `app/index.py`, `app/keyword.py`. Тут вирішується
інше: що застосунок приймає від сторінки, що віддає їй і з яким
HTTP-статусом.

Індекс будується заздалегідь командою `python ingest.py` (з папки pr5),
а тут лише читається при старті.

Запуск із папки pr5:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import embeddings, index, keyword

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MODES = ("semantic", "keyword", "both")
MAX_TOP_K = 50
MAX_QUERY_LEN = 1000
NOT_BUILT_HINT = "індекс не збудовано — виконайте у папці pr5: py ingest.py"


def load_indexes(application: FastAPI) -> None:
    """Прочитати збудований індекс і зібрати індекс за словами з тих
    самих фрагментів. Без індексу (або з індексом від іншої моделі)
    застосунок усе одно стартує: стан і підказку віддає /api/status."""
    state = application.state
    state.index = None
    state.keyword_index = None
    state.index_error = None
    state.model_error = None
    try:
        state.index = index.load(index.INDEX_DIR, expected_model=embeddings.MODEL_NAME,
                                 expected_prefixes=embeddings.USE_PREFIXES)
    except index.IndexBaseError as exc:
        state.index_error = str(exc)
        print(f"Індекс не завантажено: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 — старт не має падати
        state.index_error = f"{type(exc).__name__}: {exc}"
        print(f"Індекс не завантажено: {state.index_error}")
        return
    state.keyword_index = keyword.build(state.index.chunks)
    try:                                   # модель — один раз, при старті
        embeddings.warm_up()
    except Exception as exc:  # noqa: BLE001
        state.model_error = str(exc)
        print(f"Модель не завантажено: {exc}")


@asynccontextmanager
async def lifespan(application: FastAPI):
    load_indexes(application)
    yield


app = FastAPI(title="Пошук у базі знань — ПР5", lifespan=lifespan)
app.state.index = None
app.state.keyword_index = None
app.state.index_error = None
app.state.model_error = None


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Помилки типів тіла запиту — теж зрозумілим рядком, а не списком."""
    parts = []
    for err in exc.errors():
        where = ".".join(str(x) for x in err.get("loc", []) if x != "body")
        parts.append(f"{where}: {err.get('msg')}" if where else str(err.get("msg")))
    return JSONResponse(status_code=422, content={"detail": "некоректний запит — " + "; ".join(parts)})


class SearchRequest(BaseModel):
    """Те, що надсилає сторінка.

    `mode` — `semantic`, `keyword` або `both`. `filters` — умови на
    метадані (`category`, `product`, `audience`, `status`); порожній
    словник — типові запобіжники (клієнти, чинні), `"*"` — без обмеження.
    `threshold` — поріг схожості для семантичного пошуку; `None` — з
    конфігурації.
    """

    query: str
    mode: str = "both"
    top_k: int = index.DEFAULT_TOP_K
    filters: dict = {}
    threshold: float | None = None


def hit_to_dict(hit: index.Hit) -> dict:
    """Перетворити влучення на те, що піде на сторінку."""
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку пошуку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    """Стан індексу: чи збудовано, скільки фрагментів, якою моделлю."""
    idx = app.state.index
    if idx is None:
        return {"ready": False,
                "hint": app.state.index_error or NOT_BUILT_HINT,
                "default_top_k": index.DEFAULT_TOP_K,
                "default_threshold": index.SIMILARITY_THRESHOLD}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len({chunk.source for chunk in idx.chunks}),
        "model": idx.model_name,
        "semantic_available": app.state.model_error is None,
        "model_error": app.state.model_error,
        "default_top_k": index.DEFAULT_TOP_K,
        "default_threshold": index.SIMILARITY_THRESHOLD,
    }


def _validate(payload: SearchRequest) -> str:
    """Перевірити параметри; повертає очищений запит або піднімає 400."""
    query = payload.query.strip()
    if not query:
        raise HTTPException(400, "порожній запит — введіть, що шукати")
    if len(query) > MAX_QUERY_LEN:
        raise HTTPException(400, f"запит задовгий: понад {MAX_QUERY_LEN} символів")
    if payload.mode not in MODES:
        raise HTTPException(400, f"невідомий режим «{payload.mode}»; доступні: {', '.join(MODES)}")
    if not 1 <= payload.top_k <= MAX_TOP_K:
        raise HTTPException(400, f"top_k має бути від 1 до {MAX_TOP_K}")
    if payload.threshold is not None and not -1.0 <= payload.threshold <= 1.0:
        raise HTTPException(400, "поріг схожості має бути в межах від -1 до 1")
    try:
        index.normalize_filters(payload.filters)
    except index.UnknownFilterError as exc:
        raise HTTPException(400, str(exc)) from exc
    return query


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict:
    """Виконати пошук і повернути влучення обох способів.

    Коди: 400 — некоректні параметри; 503 — індексу немає чи модель
    недоступна; 422 — тіло запиту неправильного типу.
    """
    query = _validate(payload)
    idx = app.state.index
    if idx is None:
        raise HTTPException(503, app.state.index_error or NOT_BUILT_HINT)

    result: dict = {
        "query": query, "semantic": None, "keyword": None, "elapsed": {},
        "applied_filters": index.normalize_filters(payload.filters),
    }
    threshold = payload.threshold if payload.threshold is not None else index.SIMILARITY_THRESHOLD
    result["threshold"] = threshold

    if payload.mode in ("semantic", "both"):
        started = time.perf_counter()
        try:
            vector = embeddings.embed_query(query)        # час включає кодування запиту
            hits = index.search(idx, vector, top_k=payload.top_k,
                                filters=payload.filters or None, threshold=threshold)
        except RuntimeError as exc:
            raise HTTPException(503, f"семантичний пошук недоступний: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        result["elapsed"]["semantic"] = time.perf_counter() - started
        result["semantic"] = [hit_to_dict(h) for h in hits]

    if payload.mode in ("keyword", "both"):
        started = time.perf_counter()
        try:
            hits = keyword.search(app.state.keyword_index, query, top_k=payload.top_k,
                                  filters=payload.filters or None)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        result["elapsed"]["keyword"] = time.perf_counter() - started
        result["keyword"] = [hit_to_dict(h) for h in hits]

    return result
