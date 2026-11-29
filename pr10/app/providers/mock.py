"""Підставний провайдер: поводиться як справжній, але без мережі й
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
        request_id = (request.metadata or {}).get("request_id")
        text = self._text(request, request_id)
        time.sleep(float(os.getenv("MOCK_FIRST_DELAY_MS", str(FIRST_DELAY_MS))) / 1000.0)
        self._maybe_fail(request)
        return Result(text=text, provider=self.name, model=self.model,
                      usage={"prompt_tokens": len(text) // 4,
                             "completion_tokens": len(text) // 4,
                             "total_tokens": len(text) // 2})

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати текст фрагментами з затримкою `DELAY_MS` між ними."""
        first_delay = float(os.getenv("MOCK_FIRST_DELAY_MS", str(FIRST_DELAY_MS))) / 1000.0
        time.sleep(first_delay)
        deterministic = (request.metadata or {}).get("mock_failure")
        kind = str(deterministic or os.getenv("MOCK_FAILURE_KIND", FAILURE_KIND))
        rate = float(os.getenv("MOCK_FAILURE_RATE", str(FAILURE_RATE)))
        should_fail = bool(deterministic) or rate >= 1 or (rate > 0 and random.random() < rate)
        if should_fail and kind != "mid_stream":
            self._raise_failure(kind)
        text = self._text(request, (request.metadata or {}).get("request_id"))
        chunks = text.split(" ")
        chunks = [chunk + (" " if i < len(chunks) - 1 else "") for i, chunk in enumerate(chunks)]
        kind_mid_stream = should_fail and kind == "mid_stream"
        for index, chunk in enumerate(chunks):
            time.sleep(float(os.getenv("MOCK_DELAY_MS", str(DELAY_MS))) / 1000.0)
            yield Chunk(text=chunk)
            if kind_mid_stream and index >= 4:
                raise ProviderError("unavailable", "Зʼєднання з провайдером перервалось.",
                                    retryable=True, detail="Mock provider mid-stream failure")
        yield Chunk(text="", usage={"prompt_tokens": len(text) // 4,
                                    "completion_tokens": len(text) // 4,
                                    "total_tokens": len(text) // 2},
                    finish_reason="stop")

    def _text(self, request: Request, request_id: str | None) -> str:
        try:
            if request_id:
                import json
                from pathlib import Path
                path = Path(__file__).parent.parent.parent / "samples" / "requests.json"
                samples = json.loads(path.read_text(encoding="utf-8"))
                sample = next((item for item in samples if item["id"] == request_id), None)
                if sample and sample.get("reply_example"):
                    return sample["reply_example"]
        except Exception:
            pass
        return "Добрий день! Ми перевіримо інформацію та надамо подальші інструкції."

    def _maybe_fail(self, request: Request) -> None:
        deterministic = (request.metadata or {}).get("mock_failure")
        rate = float(os.getenv("MOCK_FAILURE_RATE", str(FAILURE_RATE)))
        if not deterministic and (rate <= 0 or (rate < 1 and random.random() >= rate)):
            return
        kind = os.getenv("MOCK_FAILURE_KIND", FAILURE_KIND)
        if deterministic:
            kind = str(deterministic)
        self._raise_failure(kind)

    @staticmethod
    def _raise_failure(kind: str) -> None:
        if kind == "timeout":
            raise ProviderError("timeout", "Відповідь моделі триває занадто довго.", retryable=True,
                                detail="Mock provider timeout")
        if kind == "rate_limit":
            raise ProviderError("rate_limit", "Провайдер тимчасово перевантажений.", retryable=True,
                                retry_after=2.0, detail="Mock provider rate limit")
        if kind == "auth":
            raise ProviderError("auth", "Сервіс моделі відмовив у доступі.", retryable=False,
                                detail="Mock provider auth failure")
        if kind == "bad_request":
            raise ProviderError("bad_request", "Запит провайдер не прийняв.", retryable=False,
                                detail="Mock provider bad request")
        if kind == "mid_stream":
            raise ProviderError("unavailable", "Зʼєднання з провайдером перервалось.",
                                retryable=True, detail="Mock provider mid-stream failure")
        raise ProviderError("unavailable", "Провайдер тимчасово недоступний.", retryable=True,
                            detail="Mock provider unavailable")
