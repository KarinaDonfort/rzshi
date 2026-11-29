"""Веб-рівень застосунку: сторінка помічника оператора і JSON-ендпоінти.

Цей файл не знає ані який провайдер відповідає, ані скільки було спроб,
ані в якому потоці йде генерація — усе це в `app/gateway.py`,
`app/providers/` і `app/jobs.py`. Тут вирішується інше: що застосунок
приймає від сторінки, що віддає їй і з яким HTTP-статусом, і як події
фонової роботи стають потоком server-sent events.

Запуск із папки pr10:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel

from . import gateway, jobs, limits, samples

app = FastAPI(title="Помічник оператора — ПР10")
logger = logging.getLogger(__name__)

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class DraftIn(BaseModel):
    """Замовлення чернетки зі сторінки.

    `request_id` — яке звернення зі зразків. `client` — ідентифікатор
    клієнта сторінки для обмеження частоти; у справжньому застосунку
    його взяв би із сесії веб-рівень, а не сторінка.
    """

    request_id: str
    client: str = "anonymous"


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return error_response(400, "bad_request", "Неправильний формат запиту.", False)


def draft_to_dict(draft: jobs.Draft) -> dict:
    """Знімок чернетки для сторінки — без журналу подій."""
    data = asdict(draft)
    data["events"] = len(draft.events)
    return data


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict:
    """Чинні налаштування — щоб сторінка показала, хто відповідає і які
    обмеження діють. Ключа тут немає."""
    return {"gateway": gateway.settings(), "limits": limits.settings()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    """Зразки звернень для вибору на сторінці."""
    return [samples.public(s) for s in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn) -> dict:
    """Замовити чернетку. Повертає її стан одразу, не чекаючи на
    генерацію; далі сторінка слухає події.
    """
    sample = samples.get(payload.request_id)
    if sample is None:
        return error_response(404, "not_found", "Звернення зі таким номером не знайдено.", False)
    try:
        limits.acquire(payload.client)
    except limits.RateLimited as exc:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(max(1, int(exc.retry_after + 0.999)))},
            content={"error": {
                "kind": "rate_limit",
                "message": "Вичерпано ліміт замовлення чернеток.",
                "retryable": True,
                "request_id": str(payload.request_id),
            }},
        )
    try:
        return draft_to_dict(jobs.start(sample, payload.client))
    except Exception:
        logger.exception("Could not start draft generation")
        return error_response(500, "unknown", "Не вдалося запустити генерацію.", False)


@app.get("/api/drafts")
def api_drafts() -> list[dict]:
    """Останні чернетки, нові першими."""
    return [draft_to_dict(d) for d in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
def api_draft(draft_id: str) -> dict:
    """Знімок однієї чернетки; невідомий номер повертає 404."""
    draft = jobs.get(draft_id)
    if draft is None:
        return error_response(404, "not_found", "Чернетку не знайдено.", False)
    return draft_to_dict(draft)


@app.get("/api/drafts/{draft_id}/events")
def api_events(draft_id: str, request: Request) -> StreamingResponse:
    """Потік подій чернетки у форматі server-sent events.

    Браузер при обриві зʼєднання перепідключається сам і надсилає
    заголовок `Last-Event-ID` — звідси продовжуємо, не повторюючи
    віддане. Порожній коментар раз на кілька секунд тримає зʼєднання
    живим; якщо клієнт відключився, спроба записати в нього завершує
    генератор.
    """
    if jobs.get(draft_id) is None:
        return JSONResponse(status_code=404, content={
            "error": {"kind": "not_found", "message": "Чернетку не знайдено.",
                      "retryable": False, "request_id": draft_id}
        })
    try:
        since = int(request.headers.get("last-event-id") or 0)
    except ValueError:
        since = 0

    def stream() -> Iterator[str]:
        for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
                continue
            data = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['event']}\ndata: {data}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/drafts/{draft_id}/cancel")
def api_cancel(draft_id: str) -> dict:
    """Скасувати генерацію: 404 для невідомої чернетки, 409 для завершеної."""
    try:
        return draft_to_dict(jobs.cancel(draft_id))
    except jobs.CancelError as exc:
        if exc.kind == "not_found":
            return error_response(404, "not_found", exc.message, False)
        return error_response(409, "conflict", exc.message, False)


def error_response(status: int, kind: str, message: str, retryable: bool, request_id: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={
        "error": {
            "kind": kind,
            "message": message,
            "retryable": retryable,
            "request_id": request_id,
        }
    })
