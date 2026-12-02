"""Вартість виклику: токени → гроші.

Провайдер тарифікує токени окремо на вході й на виході; кешовані ним
вхідні токени — дешевше. Ціни — з `.env`, за мільйон токенів; значення
зі зразка орієнтовні, чинні — на сторінці цін провайдера. Безкоштовний
рівень не скасовує розрахунку: рахуємо так, ніби платимо, інакше нема
чого обмежувати й порівнювати.

Модуль знає лише ціни та `usage`; про провайдерів, чернетки й журнал
він не знає. Шлюз викликає `estimate` після кожного звертання і кладе
результат у `Result.cost` та в журнал; ліміт (`budget.py`) додає його
до витрат дня.

Функція нижче — заготовка. Рішення з розділу 2 практичної роботи:

* назви полів `usage`: OpenAI-сумісний API віддає `prompt_tokens`,
  `completion_tokens`, іноді `prompt_tokens_details.cached_tokens`;
  підставний провайдер — те, що ви в ньому напишете. Що робити з
  полями, яких немає;
* `usage` не прийшов (потік обірвано, провайдер не підтримує
  `stream_options`): повернути `None`, нуль чи оцінку за довжиною
  тексту (приблизно 4 символи на токен для англійської, для
  української помітно менше)? Якщо оцінку — вона має бути позначена
  як оцінка, а не факт, у `Result` і в журналі;
* чия ціна: модель запасного варіанту може коштувати інакше, ніж
  основна; підставний провайдер за замовчуванням рахується за цінами
  справжнього (`MOCK_BILLABLE=1`), щоб бюджет можна було перевірити
  без ключа — чи лишати так;
* одиниці й округлення: долари з шістьма знаками, центи, мікродолари?
  Суми за день складаються з тисяч дрібних чисел.
"""

import os
import re

from dotenv import load_dotenv

load_dotenv()

# Ціни за мільйон токенів, у доларах.
PRICE_INPUT = float(os.getenv("LLM_PRICE_INPUT_PER_1M", "0.30"))
PRICE_OUTPUT = float(os.getenv("LLM_PRICE_OUTPUT_PER_1M", "2.50"))
_cached = os.getenv("LLM_PRICE_CACHED_INPUT_PER_1M", "")
PRICE_CACHED_INPUT = float(_cached) if _cached else PRICE_INPUT * 0.25
MOCK_BILLABLE = os.getenv("MOCK_BILLABLE", "1") == "1"


def settings() -> dict:
    """Чинні ціни — для сторінки й журналу."""
    return {
        "input_per_1m": PRICE_INPUT,
        "output_per_1m": PRICE_OUTPUT,
        "cached_input_per_1m": PRICE_CACHED_INPUT,
        "mock_billable": MOCK_BILLABLE,
        "currency": "USD",
    }


def _model_prices(model: str | None) -> tuple[float, float, float]:
    if not model:
        return PRICE_INPUT, PRICE_OUTPUT, PRICE_CACHED_INPUT
    prefix = "LLM_PRICE_" + re.sub(r"[^A-Za-z0-9]", "_", model).upper()
    input_price = float(os.getenv(f"{prefix}_INPUT_PER_1M", PRICE_INPUT))
    output_price = float(os.getenv(f"{prefix}_OUTPUT_PER_1M", PRICE_OUTPUT))
    cached_price = float(os.getenv(f"{prefix}_CACHED_INPUT_PER_1M", PRICE_CACHED_INPUT))
    return input_price, output_price, cached_price


def estimate(usage: dict | None, *, provider: str | None = None, model: str | None = None,
             text: str | None = None, prompt_text: str | None = None) -> tuple[float | None, bool]:
    """Оцінити вартість одного звертання до провайдера.

    `usage` — те, що повернув провайдер (може бути `None`); `provider` і
    `model` — хто відповідав; `text` — текст відповіді, якщо доведеться
    оцінювати без `usage`.

    Повертає пару: вартість у доларах (або `None`, якщо її не визначити)
    і ознаку «це оцінка, а не розрахунок за фактичним `usage`».
    """
    if provider == "mock" and not MOCK_BILLABLE:
        return 0.0, False
    price_input, price_output, price_cached = _model_prices(model)

    if usage:
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0)
        cached = min(cached, prompt)
        prompt_billable = prompt - cached
        cost = ((prompt_billable * price_input) + (cached * price_cached)
                + (completion * price_output)) / 1_000_000
        return round(cost, 6), False

    if text is not None:
        input_bytes = len((prompt_text or "").encode("utf-8"))
        output_bytes = len(text.encode("utf-8"))
        input_tokens = (input_bytes + 3) // 4
        output_tokens = (output_bytes + 3) // 4
        cost = (input_tokens * price_input + output_tokens * price_output) / 1_000_000
        return round(cost, 6), True
    return None, True


def upper_bound(request, *, provider: str | None = None, model: str | None = None) -> float:
    """Reserve a conservative budget estimate before starting a provider call."""
    provider_name = provider or request.metadata.get("provider")
    if provider_name == "mock" and not MOCK_BILLABLE:
        return 0.0
    prompt_bytes = sum(len(str(message.get("content", "")).encode("utf-8"))
                       for message in request.messages)
    input_tokens = prompt_bytes + 64 * len(request.messages) + 3
    maximum_output_tokens = max(0, int(request.max_tokens))
    price_input, price_output, _ = _model_prices(model or request.model)
    return round((input_tokens * price_input + maximum_output_tokens * price_output) / 1_000_000, 6)
