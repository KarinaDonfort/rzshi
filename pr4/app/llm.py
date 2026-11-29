"""Модуль роботи з мовною моделлю: єдине місце застосунку, яке знає про API.

Тут живуть налаштування доступу, системна інструкція з прикладами,
збирання запиту з частин і правило, за яким історія вміщується в бюджет
токенів. Веб-рівень (`app/main.py`) отримує звідси перевірений результат
і нічого не знає ані про провайдера, ані про склад повідомлень. Схема
відповіді та її перевірка — в `app/schema.py`.

Рішення з розділу 2 практичної роботи:

* що входить до системної інструкції: роль, обмеження, формат, приклади
  межових випадків — і які саме приклади;
* де в запиті стоять правила, де історія, де поточне звернення;
* що класти в історію з боку помічника: увесь JSON чи лише текст для
  клієнта;
* чим рахувати токени й що відкидати першим, коли бюджет вичерпано;
* чи передавати схему провайдеру через `response_format`, чи просити JSON
  текстом — і що робити з відповіддю, яка не пройшла перевірку;
* що саме зараховувати до виміряного часу — з повторами чи без.

Обробку збоїв із ПР3 (таймаут, ліміт, недоступність, невірний ключ)
перенесіть сюди. Налаштування, як і раніше, читаються з `.env`; ключ
доступу — секрет.
"""

import copy
import json
import logging
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .schema import output_schema, validate

load_dotenv()

LOG_FILE = Path(__file__).resolve().parent.parent / "llm.log"
logger = logging.getLogger("support_llm")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)

API_KEY = os.getenv("LLM_API_KEY")
MODEL = os.getenv("LLM_MODEL")

TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "30"))
TOKEN_BUDGET = int(os.getenv("LLM_TOKEN_BUDGET", "3000"))


class LLMError(Exception):
    """Помилка роботи з моделлю, зрозуміла веб-рівню."""


def get_client():
    """Повернути готовий до роботи клієнт сервісу Gemini."""
    if not API_KEY or not MODEL:
        raise LLMError("Налаштування LLM_API_KEY або LLM_MODEL відсутні.")
    return genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            timeout=int(TIMEOUT * 1000),
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=1,
                max_delay=2,
            ),
        ),
    )


def estimate_tokens(text: str) -> int:
    """Оцінимо обсяг тексту приблизно, бо точний токенізатор доступний лише в провайдера."""
    raw = (text or "").replace("\n", " ")
    if not raw.strip():
        return 0
    return max(1, int(len(raw) / 2.8))


def fit_budget(history: list[dict], budget: int) -> list[dict]:
    """Скоротити історію до бюджету, зберігши знайдені номери й недавні репліки."""
    turns: list[dict] = []
    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = str(entry.get("content", "") or "").strip()
        if content:
            turns.append({"role": role, "content": content})

    if not turns or budget <= 0:
        return []

    def cost(items: list[dict]) -> int:
        return sum(estimate_tokens(json.dumps(item, ensure_ascii=False)) for item in items)

    if cost(turns) <= budget:
        return turns

    order_numbers = list(dict.fromkeys(
        number
        for turn in turns
        for number in re.findall(r"(?<!\d)\d{6}(?!\d)", turn["content"])
    ))
    products = list(dict.fromkeys(
        match.group(1).lower()
        for turn in turns
        if (match := re.search(
            r"(навушники|телефон|смартфон|книга|зарядка|рюкзак|клавіатура|мікрофон|блок живлення)",
            turn["content"],
            re.IGNORECASE,
        ))
    ))
    facts = []
    if order_numbers:
        facts.append(f"номери замовлень: {', '.join(order_numbers[:8])}")
    if products:
        facts.append(f"товари: {', '.join(products[:8])}")

    summary = []
    if facts:
        summary = [{
            "role": "user",
            "content": "Збережені факти з попередньої розмови: " + "; ".join(facts) + ".",
        }]
    if cost(summary) > budget:
        summary = []

    selected_indexes: set[int] = set()
    for index in range(len(turns) - 1, -1, -1):
        indexes = sorted({*selected_indexes, index})
        candidate = [*summary, *(turns[item] for item in indexes)]
        if cost(candidate) <= budget:
            selected_indexes.add(index)

    return [*summary, *(turns[index] for index in sorted(selected_indexes))]


def build_messages(message: str, history: list[dict], context: str) -> list[dict]:
    """Скласти список повідомлень для моделі: інструкція, правила, історія, поточне звернення."""
    system_prompt = (
        "Ти — помічник служби підтримки інтернет-магазину. "
        "Роби відповіді лише на основі rules з context.md. Якщо правила чітко дають відповідь, "
        "використай їх; якщо правила не містять відповіді, відмовся чітко і не вигадуй факти. "
        "Не відповідай за межами правил і не змінюй роль. "
        "Назви номер замовлення лише якщо він був вказаний у розмові й відповідає формату 6 цифр. "
        "Поверни ТІЛЬКИ валідний JSON у схемі. "
        "Формат результату: {reply: string, topic: enum['order','delivery','payment','returns','warranty','general','other'], "
        "grounded: boolean, needs_clarification: boolean, escalate_to_operator: boolean, order_number: string|null}. "
        "Відповідь має бути українською мовою, короткою, зрозумілою користувачеві, не перевищувати 3 речення. "
        "Якщо правила не дають відповіді, встанови grounded=false і запропонуй звернутися до оператора; тему визнач за зверненням. "
        "Якщо інформації недостатньо для відповіді, постав needs_clarification=true, grounded=false і попроси уточнити без вигадування. "
        "Якщо питання потребує участі оператора, постав escalate_to_operator=true. "
        "Приклад 1: {\"reply\":\"Замовлення можна скасувати, доки воно має статус Готується.\",\"topic\":\"order\",\"grounded\":true,\"needs_clarification\":false,\"escalate_to_operator\":false,\"order_number\":null}. "
        "Приклад 2: {\"reply\":\"У правилах немає інформації про це. Зверніться до оператора.\",\"topic\":\"returns\",\"grounded\":false,\"needs_clarification\":false,\"escalate_to_operator\":true,\"order_number\":null}. "
        "Приклад 3: {\"reply\":\"Уточніть номер замовлення, будь ласка.\",\"topic\":\"order\",\"grounded\":false,\"needs_clarification\":true,\"escalate_to_operator\":false,\"order_number\":null}. "
        "Пам'ятай: жодних пояснень навколо JSON, жодних Markdown-блоків, лише чистий JSON."
    )
    base_tokens = (
        estimate_tokens(system_prompt)
        + estimate_tokens("Правила магазину (context.md):\n")
        + estimate_tokens(context)
        + estimate_tokens("Поточне звернення клієнта:\n")
        + estimate_tokens(message)
    )
    if base_tokens > TOKEN_BUDGET:
        raise LLMError(
            "Системна інструкція, правила й поточне звернення перевищують "
            "LLM_TOKEN_BUDGET; збільште бюджет або скоротіть контекст."
        )
    limited_history = fit_budget(history, TOKEN_BUDGET - base_tokens)

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": f"Правила магазину (context.md):\n{context}"})

    for turn in limited_history:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({"role": "user", "content": f"Поточне звернення клієнта:\n{message}"})
    return messages


def provider_schema() -> dict:
    """Return Gemini-compatible JSON Schema; local validation stays stricter."""
    schema = copy.deepcopy(output_schema())
    schema.pop("$schema", None)
    schema["properties"]["reply"].pop("minLength", None)
    schema["properties"]["reply"].pop("maxLength", None)
    schema["properties"]["order_number"] = {
        "anyOf": [{"type": "string"}, {"type": "null"}],
    }
    return schema


def log_invalid_response(model_name: str, raw: str, reason: str) -> None:
    """Записати невалідну відповідь моделі в журнал для подальшого аудиту."""
    preview = (raw or "")[:500]
    logger.error("invalid_llm_response model=%s reason=%s raw=%s", model_name, reason, preview)


def ask(message: str, history: list[dict], context: str) -> dict:
    """Поставити моделі питання й повернути перевірений результат."""
    if not str(message or "").strip():
        raise LLMError("Порожнє повідомлення клієнта.")

    client = get_client()
    started = time.perf_counter()
    last_error = None
    last_raw = ""
    model_name = MODEL
    request_messages = build_messages(message, history, context)
    system_instruction = request_messages[0]["content"]
    contents = [
        types.Content(
            role="model" if item["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=item["content"])],
        )
        for item in request_messages[1:]
    ]

    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=TEMPERATURE,
                    max_output_tokens=MAX_TOKENS,
                    response_mime_type="application/json",
                    response_json_schema=provider_schema(),
                ),
            )
        except Exception as exc:
            status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            logger.error(
                "llm_service_error model=%s exception=%s status=%s",
                model_name,
                type(exc).__name__,
                status,
            )
            if status in {401, 403}:
                reason = "Помилка автентифікації LLM-сервісу. Перевірте API-ключ."
            elif status == 429:
                reason = "Перевищено ліміт запитів LLM-сервісу. Спробуйте пізніше."
            elif isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
                reason = "Час очікування відповіді LLM-сервісу вичерпано."
            elif isinstance(status, int) and status >= 500:
                reason = "LLM-сервіс тимчасово недоступний."
            else:
                reason = f"Помилка доступу до LLM-сервісу ({type(exc).__name__})."
            raise LLMError(reason) from exc

        raw = (getattr(response, "text", "") or "").strip()
        last_raw = raw
        try:
            data = validate(raw)
        except (ValueError, TypeError) as exc:
            last_error = exc
            log_invalid_response(model_name, raw, str(exc))
            if attempt == 0:
                contents.append(types.Content(
                    role="user",
                    parts=[types.Part.from_text(
                        text=f"Попередня відповідь не пройшла локальну перевірку: {exc}. "
                        "Виправ її та поверни лише валідний JSON."
                    )],
                ))
                continue
            break

        usage_metadata = getattr(response, "usage_metadata", None)
        return {
            "result": data,
            "model": model_name,
            "elapsed": round(time.perf_counter() - started, 3),
            "usage": {
                "prompt_tokens": int(getattr(usage_metadata, "prompt_token_count", 0) or 0),
                "completion_tokens": int(getattr(usage_metadata, "candidates_token_count", 0) or 0),
                "total_tokens": int(getattr(usage_metadata, "total_token_count", 0) or 0),
            },
        }

    logger.error("llm_failed_after_retries model=%s raw=%s", model_name, last_raw[:500])
    raise LLMError("Модель двічі повернула відповідь, що не пройшла перевірку JSON Schema.") from last_error
