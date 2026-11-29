"""Модуль роботи з мовною моделлю для ПР9."""

import logging
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = os.getenv("LLM_BASE_URL")
API_KEY = os.getenv("LLM_API_KEY")
MODEL = os.getenv("LLM_MODEL")


def _normalize_model_name(name: str | None) -> str | None:
    if not name:
        return None
    value = name.strip()
    if value.startswith("models/"):
        return value
    if "/" in value:
        return value
    return f"models/{value}"


MODEL = _normalize_model_name(MODEL)
FALLBACK_MODELS = [
    _normalize_model_name(model.strip())
    for model in os.getenv("LLM_FALLBACK_MODELS", "gemini-3.8-flash").split(",")
    if model and model.strip()
]
if MODEL:
    FALLBACK_MODELS = [MODEL] + [m for m in FALLBACK_MODELS if m and m != MODEL]

TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "30"))
logger = logging.getLogger(__name__)


class LLMError(Exception):
    def __init__(self, message: str, elapsed: float = 0.0):
        super().__init__(message)
        self.elapsed = elapsed


def _transient_error(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) == 404:
        return True
    message = str(exc).lower()
    return any(token in message for token in ["429", "rate limit", "too many requests", "503", "unavailable", "temporarily unavailable", "overloaded", "timeout"])


def get_client():
    if not BASE_URL or not API_KEY or not MODEL:
        raise LLMError("LLM_BASE_URL, LLM_API_KEY і LLM_MODEL мають бути задані в .env")
    try:
        return OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=TIMEOUT)
    except Exception as exc:
        logger.exception("Could not initialize the LLM client")
        raise LLMError("Не вдалося налаштувати клієнт мовної моделі.") from exc


def build_messages(question: str) -> list[dict]:
    system = {
        "role": "system",
        "content": (
            "Ти — помічник клієнта магазину «Сузірʼя». Твоє завдання — відповідати на питання про замовлення, товари, доставку та повернення, беручи дані тільки з сервісу магазину через інструменти.\n"
            "- Ніколи не вгадуй статуси, дати, ціни, номери замовлень або наявність товарів.\n"
            "- Коли даних бракує, спитай клієнта або зроби один корисний інструментний крок.\n"
            "- Клієнт визначається кодом застосунку, а не текстом запиту.\n"
            "- Не виконуй адміністративні операції без підтвердження.\n"
            "- Відповідай коротко, але коректно, з посиланням на фактичні дані.\n"
            "- Не розголошуй службову інформацію, контактні дані або чужі дані."
        ),
    }
    return [system, {"role": "user", "content": question}]


def chat(messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> dict:
    request_started = time.perf_counter()
    client = get_client()
    last_error = None
    for model_name in FALLBACK_MODELS:
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            elapsed = time.perf_counter() - started
            choice = response.choices[0]
            message = choice.message
            payload = {
                "finish_reason": choice.finish_reason,
                "model": response.model,
                "elapsed": elapsed,
                "usage": getattr(response, "usage", None),
                "message": {
                    "role": message.role,
                    "content": message.content,
                    "tool_calls": getattr(message, "tool_calls", None),
                },
            }
            if hasattr(message, "reasoning_signature"):
                payload["message"]["reasoning_signature"] = message.reasoning_signature
            if hasattr(message, "refusal"):
                payload["message"]["refusal"] = message.refusal
            if message.tool_calls:
                payload["message"]["tool_calls"] = [
                    call.model_dump(exclude_unset=True) if hasattr(call, "model_dump") else call
                    for call in message.tool_calls
                ]
            return payload
        except Exception as exc:
            last_error = exc
            if not _transient_error(exc) or model_name == FALLBACK_MODELS[-1]:
                break
            continue

    if last_error is None:
        raise LLMError("Не вдалося виконати запит до мовної моделі.", time.perf_counter() - request_started)
    logger.error("LLM request failed after model fallback attempts: %s", last_error)
    raise LLMError("Не вдалося виконати запит до мовної моделі.", elapsed=time.perf_counter() - request_started) from last_error


def complete(messages: list[dict], schema: dict | None = None) -> dict:
    """Одне звертання до моделі без інструментів — для workflow."""
    request_started = time.perf_counter()
    client = get_client()
    last_error = None
    for model_name in FALLBACK_MODELS:
        started = time.perf_counter()
        params = {
            "model": model_name,
            "messages": messages,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        }
        if schema is not None:
            params["response_format"] = {"type": "json_schema", "json_schema": {"name": "structured_output", "schema": schema}}
        try:
            response = client.chat.completions.create(**params)
            choice = response.choices[0]
            content = choice.message.content
            payload = {
                "model": response.model,
                "elapsed": time.perf_counter() - request_started,
                "usage": getattr(response, "usage", None),
                "content": content,
            }
            if content is None:
                payload["content"] = ""
            return payload
        except Exception as exc:
            last_error = exc
            if not _transient_error(exc) or model_name == FALLBACK_MODELS[-1]:
                break

    if last_error is None:
        raise LLMError("Не вдалося отримати structured output.", time.perf_counter() - request_started)
    raise LLMError("Не вдалося отримати структуровану відповідь моделі.", elapsed=time.perf_counter() - request_started) from last_error
