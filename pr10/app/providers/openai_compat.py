"""Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

Єдиний модуль застосунку, який імпортує SDK `openai`. Його справа —
перетворити наш `Request` на виклик API, а відповідь і збої API — на
`Result`, `Chunk` і `ProviderError` з `base.py`. Що робити зі збоєм —
повторити, зачекати, перейти на запасний варіант — тут не вирішується:
це справа шлюзу.

Клас інкапсулює SDK, перекладає помилки в контракт провайдера й завжди
вимикає автоматичні повтори SDK, залишаючи їх шлюзу:

* який виняток SDK у який `kind` перетворюється і який із них
  `retryable`: `APITimeoutError`, `RateLimitError` (429),
  `APIConnectionError`, `InternalServerError` (5xx),
  `AuthenticationError` (401), `BadRequestError` (400). Де взяти
  `Retry-After`, якщо провайдер його надіслав;
* таймаут: SDK приймає його при створенні клієнта і на окремий виклик
  (`with_options`). Що передавати — `LLM_TIMEOUT` на спробу чи щось
  інше — і хто рахує таймаут бездіяльності в streaming: SDK такого не
  вміє, це робиться у споживача фрагментів;
* `max_retries` SDK за замовчуванням не нульовий — SDK сам мовчки
  повторює деякі запити. Залишити це йому чи вимкнути й повторювати у
  шлюзі, де видно спроби, бюджет і запасний варіант;
* streaming: `stream=True` віддає обʼєкт, по якому йдуть фрагментами
  (`choices[0].delta.content`). Як закрити його, якщо споживач
  перестав читати (скасування, таймаут бездіяльності), і чи приходить
  `usage` в останньому фрагменті (`stream_options`), а якщо ні —
  що записати;
* що з відповіді потрапляє в `detail` для журналу, а що — у `message`
  для людини. Ключ і повний текст запиту — ні туди, ні туди.

Обробку збоїв із ПР3–ПР9 перенесіть сюди — але тепер вона не підіймає
власний `LLMError`, а зводить усе до `ProviderError`.
"""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterator

from .base import Chunk, ProviderError, Request, Result


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, request: Request) -> Result:
        """Отримати відповідь цілком."""
        try:
            import openai
            client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key,
                                   timeout=self.timeout, max_retries=0)
            response = client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=False,
            )
            choice = response.choices[0] if response.choices else None
            text = choice.message.content if choice and choice.message else ""
            usage = None
            if getattr(response, "usage", None):
                usage = {
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
                    "completion_tokens": getattr(response.usage, "completion_tokens", None),
                    "total_tokens": getattr(response.usage, "total_tokens", None),
                }
            return Result(text=text or "", provider=self.name,
                          model=request.model or self.model,
                          usage=usage,
                          finish_reason=choice.finish_reason if choice else None)
        except Exception as exc:
            raise self._translate(exc) from exc

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження."""
        try:
            import openai
            client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key,
                                   timeout=self.timeout, max_retries=0)
            stream = client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
            )
            try:
                for chunk in stream:
                    text = None
                    if getattr(chunk, "choices", None):
                        text = chunk.choices[0].delta.content
                    usage = None
                    if getattr(chunk, "usage", None):
                        usage = {
                            "prompt_tokens": getattr(chunk.usage, "prompt_tokens", None),
                            "completion_tokens": getattr(chunk.usage, "completion_tokens", None),
                            "total_tokens": getattr(chunk.usage, "total_tokens", None),
                        }
                    finish_reason = chunk.choices[0].finish_reason if getattr(chunk, "choices", None) else None
                    yield Chunk(text=text or "", usage=usage, finish_reason=finish_reason)
            finally:
                close = getattr(stream, "close", None)
                if close:
                    close()
        except ProviderError:
            raise
        except Exception as exc:
            raise self._translate(exc) from exc

    @staticmethod
    def _translate(exc: Exception) -> ProviderError:
        import openai
        if isinstance(exc, openai.APITimeoutError):
            return ProviderError("timeout", "Відповідь моделі триває занадто довго.",
                                 retryable=True, detail=f"{type(exc).__name__}: APITimeoutError")
        if isinstance(exc, openai.RateLimitError):
            retry_after = None
            if getattr(exc, "response", None) is not None:
                value = exc.response.headers.get("retry-after")
                if value:
                    try:
                        retry_after = float(value)
                    except ValueError:
                        try:
                            retry_at = parsedate_to_datetime(value)
                            if retry_at.tzinfo is None:
                                retry_at = retry_at.replace(tzinfo=timezone.utc)
                            retry_after = max(
                                0.0,
                                (retry_at - datetime.now(timezone.utc)).total_seconds(),
                            )
                        except (TypeError, ValueError, OverflowError):
                            retry_after = None
            return ProviderError("rate_limit", "Провайдер тимчасово перевантажений.",
                                 retryable=True, retry_after=retry_after,
                                 detail=f"{type(exc).__name__}: HTTP 429")
        if isinstance(exc, openai.APIConnectionError):
            return ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                                 retryable=True, detail=f"{type(exc).__name__}: API connection error")
        if isinstance(exc, openai.AuthenticationError):
            return ProviderError("auth", "Сервіс моделі відмовив у доступі.",
                                 retryable=False, detail=f"{type(exc).__name__}: HTTP 401")
        if isinstance(exc, openai.BadRequestError):
            return ProviderError("bad_request", "Запит провайдер не прийняв.",
                                 retryable=False, detail=f"{type(exc).__name__}: HTTP 400")
        if isinstance(exc, openai.InternalServerError):
            return ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                                 retryable=True, detail=f"{type(exc).__name__}: HTTP 5xx")
        if isinstance(exc, openai.APIStatusError):
            status = getattr(exc, "status_code", 0)
            if status >= 500:
                return ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                                     retryable=True, detail=f"{type(exc).__name__}: HTTP {status}")
            if status == 429:
                return ProviderError("rate_limit", "Провайдер тимчасово перевантажений.",
                                     retryable=True, detail=f"{type(exc).__name__}: HTTP 429")
            return ProviderError("bad_request", "Запит провайдер не прийняв.",
                                 retryable=False, detail=f"{type(exc).__name__}: HTTP {status}")
        return ProviderError("unknown", "Сталася неочікувана помилка сервісу моделі.",
                             retryable=False, detail=f"{type(exc).__name__}: {str(exc)[:300]}")
