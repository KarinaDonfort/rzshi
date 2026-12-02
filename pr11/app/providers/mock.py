"""Заготовка з ПР10. Замініть цей файл своїм `pr10/app/providers/mock.py`.

Що перевірити в ПР11: підставний провайдер має повертати правдоподібний
`usage` (наприклад, за кількістю слів у запиті й відповіді), інакше
вартість, бюджет і порівняння з кешем не перевірити без ключа. За
замовчуванням він рахується за цінами справжнього (`MOCK_BILLABLE=1`).

Нижче — заготовка ПР10 без змін.

Підставний провайдер: поводиться як справжній, але без мережі й
ключа — і збоїть тоді, коли ви просите.

Навіщо він потрібен:

* застосунок запускається й демонструється без ключа і без доступу до
  провайдера — у поїзді, на захисті, в автоматичних тестах;
* збої відтворюються на вимогу. Дочекатися справжнього 429 чи обриву
  посеред streaming можна довго; тут вони стаються за налаштуванням;
* безкоштовний ліміт ключа не витрачається на перевірку кнопок.

Поводитися він має так само, як справжній: ті самі `Result`, `Chunk`,
`ProviderError`; фрагменти — із затримкою, а не всі одразу, інакше
сторінка не покаже, як виглядає streaming. Текст відповіді не мусить
бути розумним — досить правдоподібного: у `samples/requests.json` для
кожного звернення є `reply_example`, а яке саме звернення зараз
обробляється, видно з `Request.metadata`.

Клас нижче — заготовка. Рішення з розділу 2 практичної роботи:

* звідки текст: `reply_example` за `metadata["request_id"]`, щось
  складене з останнього повідомлення користувача чи сталий рядок — і
  що робити, коли звернення невідоме;
* як відтворити кожен вид збою з `MOCK_FAILURE_KIND`: `timeout` —
  мовчати довше за таймаут чи одразу підняти `ProviderError("timeout")`?
  Перше чесніше, бо перевіряє ваш таймаут, а не лише обробку помилки;
  `rate_limit` — з яким `retry_after`; `mid_stream` — обрив після
  кількох фрагментів, коли частину тексту вже показано;
* випадковість: `MOCK_FAILURE_RATE=0.3` дає різні прогони — зручно для
  демонстрації, незручно для тестів. Чи потрібен спосіб зробити збій
  детермінованим (наприклад, через `metadata`);
* чи має підставний провайдер поважати скасування: якщо споживач
  перестав читати фрагменти, затримки мають припинитися.

Значення нижче читаються з `.env`; їхній зміст описано в
`.env.example`.
"""

import os
import random
import time
from typing import Iterator

from dotenv import load_dotenv

from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")


class MockProvider:
    """Провайдер без моделі: канонічні тексти, затримки, збої на вимогу."""

    name = "mock"
    model = "mock-1"

    def complete(self, request: Request) -> Result:
        """Повернути відповідь цілком — після тих самих затримок і з
        тими самими збоями, що й у `stream`."""
        chunks = list(self.stream(request))
        text = "".join(chunk.text for chunk in chunks)
        usage = None
        finish_reason = "stop"
        for chunk in reversed(chunks):
            if chunk.usage:
                usage = chunk.usage
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
        prompt = sum(len(str(m.get("content", "")).split()) for m in request.messages)
        completion = len(text.split())
        usage = usage or {
            "prompt_tokens": max(1, prompt),
            "completion_tokens": max(1, completion),
            "total_tokens": max(1, prompt + completion),
        }
        return Result(text=text, provider=self.name, model=self.model,
                      usage=usage, finish_reason=finish_reason)

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати текст фрагментами з затримкою `DELAY_MS` між ними."""
        request_id = (request.metadata or {}).get("request_id")
        reply = request.metadata.get("reply_example")
        if not reply:
            reply = "Шановний клієнт! Ми перевіряємо звернення та повернемося з оновленням."
        time.sleep(FIRST_DELAY_MS / 1000)

        rng = random.Random(str(request_id or "mock"))
        if rng.random() < FAILURE_RATE:
            kind = FAILURE_KIND
            if kind == "timeout":
                raise ProviderError("timeout", "Підставний провайдер не відповів вчасно", retryable=True,
                                    detail="deterministic mock timeout")
            if kind == "rate_limit":
                raise ProviderError("rate_limit", "Підставний провайдер тимчасово обмежив запити",
                                    retryable=True, retry_after=2, detail="deterministic mock 429")
            if kind == "auth":
                raise ProviderError("auth", "Ключ провайдера недійсний", retryable=False,
                                    detail="deterministic mock auth")
            if kind == "mid_stream":
                words = reply.split()
                for word in words[:max(1, len(words) // 3)]:
                    yield Chunk(text=word + " ")
                    time.sleep(DELAY_MS / 1000)
                raise ProviderError("unavailable", "Потік підставного провайдера обірвався",
                                    retryable=True, detail="deterministic mock mid-stream")
            raise ProviderError("unavailable", "Підставний провайдер тимчасово недоступний",
                                retryable=True, detail="deterministic mock unavailable")

        words = reply.split()
        emitted = []
        for word in words:
            emitted.append(word)
            yield Chunk(text=word + (" " if word != words[-1] else ""))
            time.sleep(DELAY_MS / 1000)
        prompt = sum(len(str(m.get("content", "")).split()) for m in request.messages)
        completion = len(emitted)
        usage = {
            "prompt_tokens": max(1, prompt),
            "completion_tokens": max(1, completion),
            "total_tokens": max(1, prompt + completion),
        }
        yield Chunk(text="", usage=usage, finish_reason="stop")
