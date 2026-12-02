"""Заготовка з ПР10. Замініть цей файл своїм
`pr10/app/providers/openai_compat.py`.

Що перевірити в ПР11: `usage`. Для вартості потрібні токени на вході й
на виході, а в режимі streaming SDK віддає їх лише в останньому
фрагменті й лише з `stream_options={"include_usage": True}` — і не
кожен провайдер це підтримує (скрипт перевірки середовища покаже).
Якщо `usage` в потоці немає, `Chunk.usage` лишається `None`, і вартість
оцінює шлюз через `costs.estimate` за текстом. Кешовані провайдером
вхідні токени — у `usage.prompt_tokens_details.cached_tokens`, якщо є;
передайте їх далі як є. Журнал у провайдері не потрібен: його веде
шлюз.

Нижче — заготовка ПР10 без змін.

Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

Єдиний модуль застосунку, який імпортує SDK `openai`. Його справа —
перетворити наш `Request` на виклик API, а відповідь і збої API — на
`Result`, `Chunk` і `ProviderError` з `base.py`. Що робити зі збоєм —
повторити, зачекати, перейти на запасний варіант — тут не вирішується:
це справа шлюзу.

Клас нижче — заготовка. Рішення з розділу 2 практичної роботи:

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

import openai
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
        client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key,
                               timeout=self.timeout, max_retries=0)
        try:
            response = client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
            choice = response.choices[0]
            usage = None
            if response.usage:
                obj = response.usage
                usage = obj.model_dump(exclude_none=True) if hasattr(obj, "model_dump") else dict(obj)
            return Result(text=choice.message.content or "", provider=self.name,
                          model=getattr(response, "model", request.model or self.model),
                          usage=usage, finish_reason=choice.finish_reason)
        except Exception as exc:
            raise self._convert(exc) from exc

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження."""
        client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key,
                               timeout=self.timeout, max_retries=0)
        try:
            stream = client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            for sdk_chunk in stream:
                text = ""
                finish_reason = None
                if sdk_chunk.choices:
                    delta = sdk_chunk.choices[0].delta
                    text = delta.content or ""
                    finish_reason = sdk_chunk.choices[0].finish_reason
                usage = None
                if getattr(sdk_chunk, "usage", None):
                    obj = sdk_chunk.usage
                    usage = obj.model_dump(exclude_none=True) if hasattr(obj, "model_dump") else dict(obj)
                yield Chunk(text=text, usage=usage, finish_reason=finish_reason,
                            model=getattr(sdk_chunk, "model", None))
        except ProviderError:
            raise
        except Exception as exc:
            raise self._convert(exc) from exc

    def _convert(self, exc: Exception) -> ProviderError:
        if isinstance(exc, openai.APITimeoutError):
            return ProviderError("timeout", "Провайдер не відповів вчасно", retryable=True, detail=str(exc))
        if isinstance(exc, openai.RateLimitError):
            retry_after = None
            response = getattr(exc, "response", None)
            if response is not None:
                value = response.headers.get("retry-after")
                if value:
                    try:
                        retry_after = float(value)
                    except ValueError:
                        pass
            return ProviderError("rate_limit", "Провайдер тимчасово обмежив запити",
                                 retryable=True, retry_after=retry_after, detail=str(exc))
        if isinstance(exc, openai.APIConnectionError):
            return ProviderError("unavailable", "Провайдер тимчасово недоступний",
                                 retryable=True, detail=str(exc))
        if isinstance(exc, openai.InternalServerError):
            return ProviderError("unavailable", "Провайдер повернув внутрішню помилку",
                                 retryable=True, detail=str(exc))
        if isinstance(exc, openai.AuthenticationError):
            return ProviderError("auth", "Ключ провайдера недійсний", retryable=False, detail=str(exc))
        if isinstance(exc, openai.BadRequestError):
            return ProviderError("bad_request", "Провайдер не прийняв запит", retryable=False, detail=str(exc))
        if isinstance(exc, openai.APIStatusError):
            return ProviderError("unknown", "Провайдер повернув помилку", retryable=False, detail=str(exc))
        return ProviderError("unknown", "Невідомий збій провайдера", retryable=False, detail=str(exc))
