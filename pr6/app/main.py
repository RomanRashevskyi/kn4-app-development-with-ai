"""Веб-рівень застосунку: сторінка помічника і JSON-ендпоінти.

Цей файл не знає ані як шукаються фрагменти, ані як збирається контекст,
ані якою моделлю й за якою інструкцією отримано відповідь — усе це в
`app/retrieval.py`, `app/llm.py`, `app/schema.py` і поєднується в
`app/rag.py`. Тут вирішується інше: що застосунок приймає від сторінки,
що віддає їй і з яким HTTP-статусом.

Індекс будується заздалегідь командою `py ingest.py` (з папки pr6), а
тут лише читається при старті. Без індексу застосунок стартує й каже, що
робити. Збої конвеєра приходять як `rag.RagError` зі статусом і текстом:
400 — питання чи фільтр, 429/502/503/504 — модель, 503 — немає індексу.

Запуск із папки pr6:

    py -m uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import embeddings, index, keyword, rag, retrieval

log = logging.getLogger("rag.web")
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
NOT_BUILT_HINT = "індекс не збудовано — виконайте у папці pr6: py ingest.py"


def load_indexes(application: FastAPI) -> None:
    """Прочитати індекс і зібрати індекс за словами з тих самих фрагментів.

    Без індексу (або з індексом від іншої моделі) застосунок усе одно
    стартує: причину й підказку віддає /api/status.
    """
    state = application.state
    state.index, state.keyword_index = None, None
    state.index_error, state.model_error = None, None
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
    try:                                   # модель ембедінгів — один раз, при старті
        embeddings.warm_up()
    except Exception as exc:  # noqa: BLE001
        state.model_error = str(exc)
        print(f"Модель ембедінгів не завантажено: {exc}")


@asynccontextmanager
async def lifespan(application: FastAPI):
    load_indexes(application)
    yield


app = FastAPI(title="Помічник за базою знань — ПР6", lifespan=lifespan)
app.state.index = None
app.state.keyword_index = None
app.state.index_error = None
app.state.model_error = None


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    parts = []
    for err in exc.errors():
        where = ".".join(str(x) for x in err.get("loc", []) if x != "body")
        parts.append(f"{where}: {err.get('msg')}" if where else str(err.get("msg")))
    return JSONResponse(status_code=422, content={"detail": "некоректний запит — " + "; ".join(parts)})


@app.exception_handler(Exception)
async def unexpected_handler(request: Request, exc: Exception) -> JSONResponse:
    log.exception("неочікувана помилка")
    return JSONResponse(status_code=500, content={"detail": "Внутрішня помилка застосунку. Спробуйте ще раз."})


class AskRequest(BaseModel):
    """Те, що надсилає сторінка.

    `filters` — умови, які обрав користувач (`product`, `category`).
    Аудиторія й статус документа сюди не входять: їх задає код, а спроба
    передати їх — помилка 400.
    """

    question: str
    filters: dict = {}


def hit_to_dict(hit: index.Hit, ref: int | None = None) -> dict:
    return {
        "ref": ref,
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


def answer_to_dict(result: rag.Answer) -> dict:
    """Перетворити результат конвеєра на те, що піде на сторінку."""
    return {
        "answer": result.text,
        "found": result.found,
        "status": result.status,
        "verified": result.verified,
        "warnings": result.warnings,
        "reason": result.reason,
        "sources": [
            {"ref": s.ref, "score": s.score, "source": s.chunk.source,
             "metadata": s.chunk.metadata, "text": s.chunk.text}
            for s in result.sources
        ],
        "retrieved": [hit_to_dict(h, i) for i, h in enumerate(result.retrieved, 1)],
        "model": result.model,
        "elapsed": result.elapsed,
        "retrieval_time": result.retrieval_time,
        "llm_time": result.llm_time,
        "usage": result.usage,
    }


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    """Стан індексу, мовної моделі й параметрів відбору."""
    llm_ok, llm_hint = rag.is_ready()
    cfg = retrieval.CONFIG
    warnings = []
    if cfg.similarity_threshold is None:
        warnings.append("SIMILARITY_THRESHOLD не задано: відсікання «у базі немає» до моделі не працює — "
                        "перенесіть поріг із ПР5 у .env")
    if not llm_ok:
        warnings.append(f"мовна модель не налаштована — {llm_hint}")
    config = {"search_top_k": cfg.search_top_k, "max_context_chunks": cfg.max_context_chunks,
              "context_token_budget": cfg.context_token_budget,
              "similarity_threshold": cfg.similarity_threshold, "context_order": cfg.context_order}
    idx = app.state.index
    if idx is None:
        return {"ready": False, "hint": app.state.index_error or NOT_BUILT_HINT,
                "llm_configured": llm_ok, "warnings": warnings, "config": config}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len({chunk.source for chunk in idx.chunks}),
        "model": idx.model_name,
        "model_error": app.state.model_error,
        "llm_configured": llm_ok,
        "warnings": warnings,
        "config": config,
    }


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    """Відповісти на питання й повернути відповідь із джерелами.

    400 — порожнє чи задовге питання, недозволений або невідомий фільтр;
    429 — ліміт моделі; 502 — модель повернула непридатну відповідь;
    503 — немає індексу, модель не налаштована чи недоступна; 504 — таймаут.
    """
    if app.state.index is None:
        raise HTTPException(503, app.state.index_error or NOT_BUILT_HINT)
    try:
        result = rag.answer(payload.question, app.state.index, app.state.keyword_index,
                            filters=payload.filters or None)
    except rag.RagError as exc:
        headers = {"Retry-After": str(int(exc.retry_after))} if exc.retry_after else None
        raise HTTPException(exc.status_code, exc.user_message, headers=headers) from exc
    return answer_to_dict(result)
