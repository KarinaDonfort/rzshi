"""Шлюз до моделі: єдиний шлях, яким застосунок звертається до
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

Рішення з розділу 2 практичної роботи реалізовані нижче:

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
import queue
import random
import threading
import time
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Chunk, Provider, ProviderError, Request, Result
from .providers.openai_compat import OpenAICompatProvider
from .providers.mock import MockProvider

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = max(1, int(os.getenv("LLM_MAX_ATTEMPTS", "3")))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = max(1, int(os.getenv("LLM_MAX_CONCURRENT", "2")))
_CONCURRENT = threading.BoundedSemaphore(MAX_CONCURRENT)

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
    if name == "openai" or name:
        base_url = os.getenv("LLM_BASE_URL", "")
        api_key = os.getenv("LLM_API_KEY", "")
        model = os.getenv("LLM_MODEL") or "gemini-3.8-flash"
        if name not in ("openai", "mock", "none"):
            model = name
        if not base_url or not api_key:
            raise ProviderError("auth", "Сервіс моделі відмовив у доступі.",
                                retryable=False,
                                detail="LLM_BASE_URL or LLM_API_KEY is not configured")
        return OpenAICompatProvider(base_url=base_url, api_key=api_key,
                                    model=model, timeout=TIMEOUT)
    raise ProviderError("unknown", "Провайдер не налаштований.", retryable=False,
                        detail=f"Unknown provider: {name}")


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    """Згенерувати відповідь, дотримуючись таймаутів, спроб, обмеження
    одночасності й запасного варіанту.

    `on_delta` отримує кожен фрагмент тексту, `on_status` — зміни стану
    (наприклад, `{"attempt": 2, "provider": "openai"}` або
    `{"fallback": True}`), `is_cancelled` опитується між фрагментами й
    між спробами. Сигнатура — відправна точка: якщо вам зручніше
    генератор чи черга, змініть і її, і `app/jobs.py`.

    Повертає `Result` або підіймає `ProviderError` — уже остаточний,
    після всіх спроб і запасного варіанту. Інших винятків назовні не
    виходить.
    """
    started = time.monotonic()
    last_error: ProviderError
    attempts_used = 0

    def run_attempt(provider: Provider, provider_name: str, fallback: bool,
                    attempt_number: int) -> tuple[Result | None, ProviderError | None, dict]:
        nonlocal attempts_used
        if is_cancelled():
            return None, ProviderError("cancelled", "Генерацію скасовано.", retryable=False,
                                       detail="Cancellation requested"), {}
        on_status({"status": "queued", "attempt": attempt_number, "provider": provider_name,
                   "fallback": fallback, "detail": "очікування вільного слота"})
        while not _CONCURRENT.acquire(blocking=False):
            if is_cancelled():
                return None, ProviderError("cancelled", "Генерацію скасовано.", retryable=False,
                                           detail="Cancellation requested"), {}
            remaining = TOTAL_TIMEOUT - (time.monotonic() - started)
            if remaining <= 0:
                return None, ProviderError("timeout", "Вичерпано час очікування в черзі.",
                                           retryable=True, detail="Gateway queue wait timeout"), {}
            time.sleep(min(0.05, remaining))

        attempts_used += 1
        events: queue.Queue = queue.Queue()
        stop = threading.Event()
        attempt_started = time.monotonic()
        on_status({"status": "running", "attempt": attempt_number, "provider": provider_name,
                   "attempts": attempts_used, "fallback": fallback, "detail": "генерація"})
        first_at: float | None = None
        last_chunk = attempt_started
        received_any = False

        def consume() -> None:
            iterator = None
            try:
                if stop.is_set():
                    events.put(("cancelled", None))
                    return
                iterator = iter(provider.stream(request))
                for chunk in iterator:
                    if stop.is_set():
                        break
                    events.put(("chunk", chunk))
            except ProviderError as exc:
                events.put(("error", exc))
            except Exception as exc:
                events.put(("error", ProviderError("unknown", "Сталася неочікувана помилка сервісу моделі.",
                                                   retryable=False,
                                                   detail=f"{type(exc).__name__}: {str(exc)[:300]}")))
            finally:
                close = getattr(iterator, "close", None)
                if close:
                    try:
                        close()
                    except Exception:
                        pass
                _CONCURRENT.release()
                events.put(("worker_done", None))

        worker = threading.Thread(target=consume, daemon=True)
        worker.start()

        text_parts: list[str] = []
        usage = None
        finish_reason = None
        result_error: ProviderError | None = None
        try:
            while True:
                if is_cancelled():
                    stop.set()
                    result_error = ProviderError("cancelled", "Генерацію скасовано.", retryable=False,
                                                 detail="Cancellation requested")
                    break
                now = time.monotonic()
                if now - started >= TOTAL_TIMEOUT:
                    stop.set()
                    result_error = ProviderError("timeout", "Загальний час очікування вичерпано.",
                                                 retryable=True, detail="Gateway total timeout")
                    break
                if now - attempt_started >= TIMEOUT:
                    stop.set()
                    result_error = ProviderError("timeout", "Спроба перевищила таймаут.", retryable=True,
                                                 detail="Gateway attempt timeout")
                    break
                if now - last_chunk >= IDLE_TIMEOUT and text_parts:
                    stop.set()
                    result_error = ProviderError("timeout", "Потік моделі не надсилав фрагментів.",
                                                 retryable=True, detail="Gateway idle timeout")
                    break
                try:
                    kind, payload = events.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == "chunk":
                    chunk: Chunk = payload
                    if chunk.text:
                        now_chunk = time.monotonic()
                        if first_at is None:
                            first_at = now_chunk - started
                        last_chunk = now_chunk
                        received_any = True
                        text_parts.append(chunk.text)
                        on_delta(chunk.text)
                    if chunk.usage:
                        usage = chunk.usage
                    if chunk.finish_reason:
                        finish_reason = chunk.finish_reason
                elif kind == "error":
                    result_error = payload
                    stop.set()
                    break
                elif kind == "worker_done":
                    if result_error is None:
                        text = "".join(text_parts)
                        if not text.strip():
                            result_error = ProviderError(
                                "unavailable",
                                "Провайдер завершився без тексту.",
                                retryable=True,
                                detail="Provider stream returned no content",
                            )
                            stop.set()
                            break
                        total = time.monotonic() - started
                        result = Result(text=text, provider=provider_name,
                                        model=getattr(provider, "model", request.model or ""),
                                        usage=usage, finish_reason=finish_reason,
                                        elapsed={"first_token": first_at, "total": total})
                        return result, None, {"first_token": first_at, "total": total,
                                              "received_any": received_any}
        except Exception:
            stop.set()
            raise

        elapsed = time.monotonic() - started
        return None, result_error or ProviderError("unknown", "Сервіс моделі завершився без відповіді.",
                                                   retryable=False,
                                                   detail="Provider stream ended unexpectedly"), {
                                                       "first_token": first_at,
                                                       "total": elapsed,
                                                       "received_any": received_any,
                                                   }

    # Основний провайдер: обмежені спроби та експоненційна паузa з jitter.
    try:
        primary = make_provider(PROVIDER)
    except ProviderError as exc:
        primary_error = exc
        primary = None

    if primary is not None:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            result, error, timing = run_attempt(primary, getattr(primary, "name", PROVIDER),
                                                False, attempt)
            if result is not None:
                return result
            last_error = error or ProviderError("unknown", "Сервіс моделі не відповів.", retryable=False)
            if last_error.kind == "cancelled":
                raise last_error
            if timing.get("received_any"):
                break
            if not last_error.retryable:
                break
            if attempt >= MAX_ATTEMPTS:
                break
            remaining = TOTAL_TIMEOUT - (time.monotonic() - started)
            if remaining <= 0:
                last_error = ProviderError("timeout", "Загальний час очікування вичерпано.",
                                           retryable=True, detail="Gateway total timeout")
                break
            if last_error.retry_after is not None:
                delay = min(last_error.retry_after, remaining)
                if last_error.retry_after > remaining:
                    last_error = ProviderError("timeout", "Провайдер просив довше чекати, ніж дозволяє бюджет.",
                                               retryable=True,
                                               detail=f"Retry-After {last_error.retry_after:.1f}s exceeds remaining {remaining:.1f}s")
                    break
            else:
                delay = min(BACKOFF_MAX,
                            BACKOFF_BASE * (2 ** (attempt - 1))) * random.uniform(0.5, 1.5)
                delay = min(delay, max(0.0, remaining))
            on_status({"status": "running", "attempt": attempt + 1,
                       "attempts": attempts_used,
                       "provider": getattr(primary, "name", PROVIDER),
                       "fallback": False, "detail": f"пауза перед повтором {delay:.1f} с"})
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False,
                                    detail="Cancellation requested")
            time.sleep(delay)
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False,
                                    detail="Cancellation requested")
    else:
        last_error = primary_error

    # Запасний варіант запускається один раз після основних спроб.
    if FALLBACK != "none":
        fallback_error: ProviderError | None = None
        try:
            fallback_provider = make_provider(FALLBACK)
        except ProviderError as exc:
            fallback_provider = None
            fallback_error = exc
        if fallback_provider is not None:
            result, error, timing = run_attempt(fallback_provider,
                                                getattr(fallback_provider, "name", FALLBACK),
                                                True, 1)
            if result is not None:
                result.fallback = True
                return result
            if error and error.kind == "cancelled":
                raise error
            last_error = error or fallback_error or last_error
        elif fallback_error is not None:
            last_error = fallback_error

    raise last_error
