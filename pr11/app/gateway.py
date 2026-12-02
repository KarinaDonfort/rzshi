"""Заготовка з ПР10. Замініть цей файл своїм `pr10/app/gateway.py` і
допишіть те, що перелічено нижче.

Що додати в ПР11:

* журнал: запис на кожну спробу — початок і кінець — та підсумок на
  запит. Поля: ідентифікатори запиту й чернетки (з `Request.metadata`),
  клієнт, спроба, провайдер, модель, яка відповіла, версія prompt, час
  очікування в черзі одночасності, час до першого фрагмента, тривалість,
  статус або вид збою, запасний варіант, токени, вартість, кеш. Рівень:
  `INFO` для штатного, `WARNING` для повтору й запасного варіанту,
  `ERROR` для остаточного збою. Без тексту повідомлень і без ключа;
* кеш: перед першою спробою — `cache.get(cache.make_key(...))`.
  Влучання — результат із `cached=True` без звертання до провайдера,
  але фрагменти споживачеві все одно віддаються (одним шматком чи
  кількома — ваше рішення). Промах — після вдалої генерації
  `cache.put`. Прапорець `fresh` у `metadata` оминає читання кешу
  (а запис?). Запасний варіант і підставний провайдер — кешувати чи ні;
* бюджет: `budget.check()` перед звертанням до провайдера — не перед
  кешем. Вичерпано — `ProviderError(kind="budget", retryable=False)` з
  повідомленням для людини й часом відновлення, без повторів.
  `budget.record(cost)` після кожного платного звертання — включно зі
  спробами, що завершилися збоєм після того, як токени вже витрачено;
* вартість: `costs.estimate(usage, ...)` після кожного звертання → у
  `Result.cost`, `Result.cost_estimated` і в журнал; `usage` зі
  streaming — див. провайдера.

Шлюз і далі не знає, як влаштовані журнал, кеш, бюджет і ціни: він
викликає `cache.get/put`, `budget.check/record`, `costs.estimate` і
`logging` — і все.

Нижче — заготовка ПР10 без змін.

Шлюз до моделі: єдиний шлях, яким застосунок звертається до
провайдера.

Решта застосунку не викликає провайдерів напряму. Вона каже шлюзу
«згенеруй» — і отримує або результат, або контрольовану помилку. Між
цими двома подіями шлюз робить те, що не повинен робити ані провайдер,
ані веб-рівень, ані фонова задача:

* обирає провайдера за конфігурацією (`LLM_PROVIDER`) і запасний
  варіант (`LLM_FALLBACK`);
* тримає таймаути: на спробу, на бездіяльність у streaming, на весь
  запит разом зі спробами;
* повторює спроби — лише ті збої, які має сенс повторювати, з
  наростаючою паузою й випадковою часткою, не більше `MAX_ATTEMPTS`
  і не довше за `TOTAL_TIMEOUT`;
* обмежує кількість одночасних звертань до провайдера на весь
  застосунок (`MAX_CONCURRENT`);
* перериває роботу, коли той, хто просив, передумав;
* повідомляє, що відбувається: яка спроба, який провайдер, чи це
  запасний варіант — щоб сторінка могла це показати.

Шлюз не знає, що саме генерується (чернетка відповіді чи щось інше) і
звідки прийшов запит (сторінка, тест, скрипт). Він знає лише
`providers.base`.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* три таймаути — на спробу, на бездіяльність, на весь запит. Який
  ловить що, і що стається, коли спливає кожен із них посеред
  streaming, коли частину тексту вже віддано;
* які `kind` повторювати, а які ні; що робити з `retry_after` від
  провайдера, якщо він більший за ваш бюджет часу;
* чи повторювати спробу після того, як перший фрагмент уже віддано
  споживачеві. Якщо так — як сказати йому «починаємо спочатку»;
* коли вмикати запасний варіант: після всіх спроб, після першої, одразу
  на певних видах збою? Що з результату має сказати, що він запасний;
* що означає `MAX_CONCURRENT`, коли місця немає: чекати (скільки?) чи
  відмовляти одразу — і як це відрізняється від обмеження частоти для
  клієнтів у `app/limits.py`;
* як передавати фрагменти й стан назовні: зворотний виклик, генератор,
  черга? Як дізнаватися про скасування між фрагментами й між спробами;
* що потрапляє в підсумок для журналу: спроби, провайдер, модель, час
  до першого фрагмента, загальний час, токени.
"""

import os
import logging
import random
import queue
import time
import threading
import math
from typing import Callable

from dotenv import load_dotenv

from . import budget, cache, costs
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider
from .providers.base import Chunk, Provider, Request, Result, ProviderError

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))
_concurrency = threading.Semaphore(MAX_CONCURRENT)
_singleflight_lock = threading.Lock()
_singleflight: dict[str, threading.Event] = {}
log = logging.getLogger("app.gateway")


def _finish_flight(key: str | None) -> None:
    if not key:
        return
    with _singleflight_lock:
        flight = _singleflight.pop(key, None)
        if flight:
            flight.set()


def _retry_delay(error: ProviderError, attempt: int) -> float:
    if (error.retry_after is not None and math.isfinite(error.retry_after)
            and error.retry_after >= 0):
        return error.retry_after
    delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1)))
    return delay * random.uniform(0.5, 1.5)


# Параметри генерації — спільні для всіх провайдерів.
MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))


def settings() -> dict:
    """Чинні налаштування шлюзу — для сторінки й журналу. Ключа тут
    немає і бути не може."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    """Зібрати провайдера за назвою: `openai` — з налаштувань доступу в
    `.env`, `mock` — підставний. Інша назва — та сама адреса й ключ, але
    інша модель (для запасного варіанту)."""
    if name == "mock":
        return MockProvider()
    if name == "openai" or name not in ("none", ""):
        base_url = os.getenv("LLM_BASE_URL", "")
        api_key = os.getenv("LLM_API_KEY", "")
        model = name if name not in ("openai", "mock") else (MODEL or "")
        if name == "openai":
            model = MODEL or ""
        if base_url and api_key:
            return OpenAICompatProvider(base_url, api_key, model, TIMEOUT)
    return MockProvider()


def _timed_stream(provider: Provider, request: Request, started: float,
                  total_deadline: float, is_cancelled: Callable[[], bool]):
    messages: queue.Queue[tuple[str, Chunk | Exception | None]] = queue.Queue(maxsize=1)
    stop = threading.Event()

    def publish(kind: str, value: Chunk | Exception | None) -> bool:
        while not stop.is_set():
            try:
                messages.put((kind, value), timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        stream = None
        try:
            stream = iter(provider.stream(request))
            for chunk in stream:
                if stop.is_set() or not publish("chunk", chunk):
                    return
        except Exception as exc:
            publish("error", exc)
        finally:
            close = getattr(stream, "close", None)
            if close:
                try:
                    close()
                except Exception:
                    log.debug("provider.stream.close_failed")
            publish("done", None)

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()
    last_activity = started
    try:
        while True:
            if is_cancelled():
                stop.set()
                raise ProviderError("cancelled", "Генерацію скасовано оператором")
            now = time.perf_counter()
            remaining = min(TIMEOUT - (now - started), total_deadline - now,
                            IDLE_TIMEOUT - (now - last_activity))
            if remaining <= 0:
                stop.set()
                total_expired = total_deadline <= now
                message = "Перевищено загальний час генерації" if total_expired else "Провайдер не надсилав фрагменти вчасно"
                raise ProviderError("timeout", message, retryable=True)
            try:
                kind, value = messages.get(timeout=remaining)
            except queue.Empty:
                stop.set()
                total_expired = total_deadline <= time.perf_counter()
                message = "Перевищено загальний час генерації" if total_expired else "Провайдер не надсилав фрагменти вчасно"
                raise ProviderError("timeout", message, retryable=True)
            last_activity = time.perf_counter()
            if kind == "chunk":
                if isinstance(value, Chunk):
                    yield value
                else:
                    raise ProviderError("unknown", "Провайдер повернув некоректний фрагмент")
            elif kind == "error":
                if isinstance(value, ProviderError):
                    raise value
                detail = type(value).__name__ if isinstance(value, Exception) else None
                raise ProviderError("unknown", "Невідомий збій провайдера", detail=detail)
            else:
                return
    finally:
        stop.set()


def _log_fields(metadata: dict, **fields) -> dict:
    return {
        "request_id": metadata.get("http_request_id") or metadata.get("request_id"),
        "draft_id": metadata.get("draft_id"),
        "client": metadata.get("client"),
        **fields,
    }


def _cached_result(key: str, metadata: dict, prompt_version: str) -> Result | None:
    result = cache.get(key)
    if result is not None:
        log.info("llm.cache.hit", extra=_log_fields(
            metadata, provider=result.provider, model=result.model,
            prompt_version=prompt_version, attempt=0, status="ok", kind=None,
            fallback=False, cached=True, cache_key=key, duration_ms=0,
            tokens={}, cost=0.0, cost_estimated=False,
            cost_saved=result.cache_savings,
        ))
    return result


def _generate_uncached(request: Request, on_delta: Callable[[str], None],
                       on_status: Callable[[dict], None], is_cancelled: Callable[[], bool],
                       total_deadline: float, metadata: dict, prompt_version: str) -> Result:
    started = time.perf_counter()
    prompt_text = "\n".join(str(message.get("content", "")) for message in request.messages)
    primary = make_provider(PROVIDER)
    providers = [(primary, False, attempt) for attempt in range(1, MAX_ATTEMPTS + 1)]
    last_error: ProviderError | None = None
    attempts_done = 0

    for provider, is_fallback, attempt in providers:
        if is_cancelled():
            raise ProviderError("cancelled", "Генерацію скасовано оператором")
        remaining = total_deadline - time.perf_counter()
        if remaining <= 0:
            last_error = ProviderError("timeout", "Перевищено загальний час генерації")
            break
        queue_started = time.perf_counter()
        acquired = _concurrency.acquire(timeout=min(remaining, TOTAL_TIMEOUT))
        queue_ms = round((time.perf_counter() - queue_started) * 1000, 1)
        if not acquired:
            last_error = ProviderError("timeout", "Перевищено час очікування в черзі", retryable=True)
            break

        reservation_id = None
        attempt_started = time.perf_counter()
        parts: list[str] = []
        usage = None
        first_token_ms = None
        actual_model = getattr(provider, "model", request.model)
        try:
            try:
                reservation_id = budget.reserve(costs.upper_bound(
                    request, provider=provider.name, model=actual_model,
                ))
            except budget.BudgetExceeded as exc:
                raise ProviderError("budget", str(exc), retryable=False, detail=exc.resets_at) from exc

            on_status({"attempt": attempt, "provider": provider.name,
                       "fallback": is_fallback, "queue_wait_ms": queue_ms})
            attempts_done += 1
            log.info("llm.attempt.start", extra=_log_fields(
                metadata, provider=provider.name, model=actual_model,
                prompt_version=prompt_version, attempt=attempt, fallback=is_fallback,
                cached=False, queue_wait_ms=queue_ms,
            ))
            finish_reason = None
            for chunk in _timed_stream(provider, request, attempt_started, total_deadline, is_cancelled):
                if chunk.model:
                    actual_model = chunk.model
                if chunk.text:
                    if first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - attempt_started) * 1000, 1)
                    parts.append(chunk.text)
                    on_delta(chunk.text)
                if chunk.usage:
                    usage = chunk.usage
                if chunk.finish_reason:
                    finish_reason = chunk.finish_reason

            text = "".join(parts)
            cost, estimated = costs.estimate(
                usage, provider=provider.name, model=actual_model,
                text=text, prompt_text=prompt_text,
            )
            budget.record(cost, reservation_id)
            reservation_id = None
            result = Result(
                text=text, provider=provider.name, model=actual_model,
                usage=usage, finish_reason=finish_reason,
                elapsed=round(time.perf_counter() - started, 3), cost=cost,
                cost_estimated=estimated, cached=False, first_token_ms=first_token_ms,
            )
            level = log.warning if is_fallback else log.info
            level("llm.attempt", extra=_log_fields(
                metadata, provider=result.provider, model=result.model,
                prompt_version=prompt_version, attempt=attempt, status="ok",
                kind=None, fallback=is_fallback, cached=False,
                queue_wait_ms=queue_ms, first_token_ms=first_token_ms,
                duration_ms=round((time.perf_counter() - attempt_started) * 1000, 1),
                usage=usage or {}, tokens=usage or {}, cost=cost,
                cost_estimated=estimated, cache_key=cache.make_key(request, prompt_version),
            ))
            return result
        except ProviderError as exc:
            partial_text = "".join(parts)
            failed_usage = usage or exc.usage
            if failed_usage or partial_text or exc.kind in ("timeout", "unavailable", "rate_limit"):
                cost, estimated = costs.estimate(
                    failed_usage, provider=provider.name, model=getattr(provider, "model", request.model),
                    text=partial_text, prompt_text=prompt_text,
                )
                budget.record(cost, reservation_id)
                reservation_id = None
            else:
                cost, estimated = None, False
                budget.release(reservation_id)
                reservation_id = None
            exc.usage = failed_usage
            exc.partial_text = partial_text
            if partial_text:
                exc.retryable = False
            last_error = exc
            final_attempt = is_fallback or not exc.retryable or attempt >= MAX_ATTEMPTS
            (log.error if final_attempt else log.warning)("llm.attempt", extra=_log_fields(
                metadata, provider=provider.name, model=actual_model,
                prompt_version=prompt_version, attempt=attempt, status="error",
                kind=exc.kind, fallback=is_fallback, cached=False, queue_wait_ms=queue_ms,
                first_token_ms=first_token_ms,
                duration_ms=round((time.perf_counter() - attempt_started) * 1000, 1),
                usage=failed_usage or {}, tokens=failed_usage or {}, cost=cost,
                cost_estimated=estimated, partial=bool(partial_text),
                retry_after=exc.retry_after,
            ))
            if partial_text or not exc.retryable or is_fallback or attempt >= MAX_ATTEMPTS:
                break
            delay = _retry_delay(exc, attempt)
            remaining = total_deadline - time.perf_counter()
            if delay >= remaining:
                break
            time.sleep(delay)
        finally:
            budget.release(reservation_id)
            _concurrency.release()

    if last_error:
        if (last_error.kind not in ("budget", "cancelled") and not last_error.partial_text
                and FALLBACK != "none" and time.perf_counter() < total_deadline):
            fallback = make_provider(FALLBACK)
            return _generate_fallback(fallback, request, on_delta, on_status,
                                      is_cancelled, total_deadline, started,
                                      metadata, prompt_version, prompt_text, last_error,
                                      attempts_done)
        raise last_error
    raise ProviderError("unknown", "Не вдалося отримати відповідь провайдера")


def _generate_fallback(provider: Provider, request: Request, on_delta: Callable[[str], None],
                       on_status: Callable[[dict], None], is_cancelled: Callable[[], bool],
                       total_deadline: float, started: float, metadata: dict,
                       prompt_version: str, prompt_text: str,
                       previous_error: ProviderError, attempts_done: int) -> Result:
    request_started = time.perf_counter()
    acquired = _concurrency.acquire(timeout=max(0.0, total_deadline - request_started))
    if not acquired:
        raise previous_error
    reservation_id = None
    parts: list[str] = []
    usage = None
    first_token_ms = None
    actual_model = getattr(provider, "model", request.model)
    try:
        try:
            reservation_id = budget.reserve(costs.upper_bound(
                request, provider=provider.name, model=actual_model,
            ))
        except budget.BudgetExceeded as exc:
            raise ProviderError("budget", str(exc), detail=exc.resets_at) from exc
        on_status({"fallback": True, "provider": provider.name, "attempt": attempts_done + 1})
        log.info("llm.attempt.start", extra=_log_fields(
            metadata, provider=provider.name, model=actual_model,
            prompt_version=prompt_version, attempt=attempts_done + 1,
            fallback=True, cached=False,
        ))
        for chunk in _timed_stream(provider, request, request_started, total_deadline, is_cancelled):
            if chunk.model:
                actual_model = chunk.model
            if chunk.text:
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - request_started) * 1000, 1)
                parts.append(chunk.text)
                on_delta(chunk.text)
            if chunk.usage:
                usage = chunk.usage
        text = "".join(parts)
        cost, estimated = costs.estimate(
            usage, provider=provider.name, model=actual_model,
            text=text, prompt_text=prompt_text,
        )
        budget.record(cost, reservation_id)
        reservation_id = None
        result = Result(
            text=text, provider=provider.name, model=actual_model,
            usage=usage, elapsed=round(time.perf_counter() - started, 3),
            cost=cost, cost_estimated=estimated, cached=False, first_token_ms=first_token_ms,
        )
        log.warning("llm.attempt", extra=_log_fields(
            metadata, provider=result.provider, model=result.model,
            prompt_version=prompt_version, attempt=attempts_done + 1, status="ok",
            kind=None, fallback=True, cached=False, first_token_ms=first_token_ms,
            duration_ms=round((time.perf_counter() - request_started) * 1000, 1),
            usage=usage or {}, tokens=usage or {}, cost=cost, cost_estimated=estimated,
        ))
        return result
    except ProviderError as exc:
        partial_text = "".join(parts)
        failed_usage = usage or exc.usage
        if failed_usage or partial_text or exc.kind in ("timeout", "unavailable", "rate_limit"):
            cost, estimated = costs.estimate(
                failed_usage, provider=provider.name, model=actual_model,
                text=partial_text, prompt_text=prompt_text,
            )
            budget.record(cost, reservation_id)
            reservation_id = None
        else:
            cost, estimated = None, False
        exc.usage = failed_usage
        exc.partial_text = partial_text
        if partial_text:
            exc.retryable = False
        log.error("llm.attempt", extra=_log_fields(
            metadata, provider=provider.name, model=actual_model,
            prompt_version=prompt_version, attempt=attempts_done + 1,
            status="error", kind=exc.kind, fallback=True, cached=False,
            first_token_ms=first_token_ms,
            duration_ms=round((time.perf_counter() - request_started) * 1000, 1),
            usage=failed_usage or {}, tokens=failed_usage or {}, cost=cost,
            cost_estimated=estimated, partial=bool(partial_text),
        ))
        raise
    finally:
        budget.release(reservation_id)
        _concurrency.release()


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    """Generate with exact caching, bounded retries, timeouts and budget reservations."""
    metadata = dict(request.metadata)
    prompt_version = metadata.get("prompt_version", "unknown")
    request.model = request.model or MODEL
    metadata.setdefault("provider", PROVIDER)
    metadata.setdefault("fallback", FALLBACK)
    request.metadata = metadata
    cache_key = cache.make_key(request, prompt_version)
    flight_key = None

    if metadata.get("fresh"):
        cache.mark_bypassed()
        log.info("llm.cache.bypass", extra=_log_fields(
            metadata, provider=PROVIDER, model=request.model, prompt_version=prompt_version,
        ))
    elif cache.ENABLED:
        deadline = time.perf_counter() + TOTAL_TIMEOUT
        while True:
            cached = _cached_result(cache_key, metadata, prompt_version)
            if cached is not None:
                return cached
            log.info("llm.cache.miss", extra=_log_fields(
                metadata, provider=PROVIDER, model=request.model, prompt_version=prompt_version,
                cache_key=cache_key,
            ))
            with _singleflight_lock:
                event = _singleflight.get(cache_key)
                if event is None:
                    event = threading.Event()
                    _singleflight[cache_key] = event
                    flight_key = cache_key
                    break
            remaining = deadline - time.perf_counter()
            if remaining <= 0 or not event.wait(timeout=remaining):
                raise ProviderError("timeout", "Час очікування однакового запиту вичерпано", retryable=True)

    deadline = time.perf_counter() + TOTAL_TIMEOUT
    try:
        result = _generate_uncached(
            request, on_delta, on_status, is_cancelled,
            deadline, metadata, prompt_version,
        )
        if not metadata.get("fresh"):
            cache.put(cache_key, result)
        return result
    finally:
        _finish_flight(flight_key)
