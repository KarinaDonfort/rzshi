"""Контракт кроку розбору: що модель має витягти зі звернення клієнта
і як це перевіряється.
"""

import json

from jsonschema import ValidationError, validate as validate_jsonschema


def request_schema() -> dict:
    """Повернути JSON Schema результату розбору звернення."""
    return {
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": ["return", "cancel", "status", "other"],
                "description": "Вид звернення клієнта: повернення, скасування, питання про статус або інше.",
            },
            "order_id": {
                "type": ["string", "null"],
                "description": "Номер замовлення, якщо клієнт його назвав. Якщо не назвав — null.",
            },
            "item": {
                "type": ["string", "null"],
                "description": "Товар, якщо клієнт його назвав. Якщо не назвав — null.",
            },
            "reason": {
                "type": ["string", "null"],
                "description": "Причина повернення або причина відмови, якщо клієнт її назвав. Якщо не назвав — null.",
            },
        },
        "required": ["kind", "order_id", "item", "reason"],
        "additionalProperties": False,
    }


def validate(raw: str | dict) -> dict:
    """Перевірити сирий результат моделі та повернути словник для наступних кроків."""
    if isinstance(raw, dict):
        data = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("порожня відповідь моделі")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"відповідь моделі не є JSON: {exc}") from exc
    else:
        raise TypeError("очікувався JSON або словник")

    if not isinstance(data, dict):
        raise ValueError("відповідь моделі має бути об'єктом JSON")

    try:
        validate_jsonschema(data, request_schema())
    except ValidationError as exc:
        raise ValueError(f"не пройшла валідацію схеми: {exc.message}") from exc

    normalized = {"kind": data["kind"], "order_id": data.get("order_id"), "item": data.get("item"), "reason": data.get("reason")}
    if normalized["order_id"] is not None and not str(normalized["order_id"]).strip():
        normalized["order_id"] = None
    if normalized["item"] is not None and not str(normalized["item"]).strip():
        normalized["item"] = None
    if normalized["reason"] is not None and not str(normalized["reason"]).strip():
        normalized["reason"] = None
    return normalized
