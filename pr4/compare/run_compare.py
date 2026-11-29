"""Порівняння трьох конфігурацій на реальному Gemini API.

Запуск:
    $env:PYTHONPATH='.'; python compare/run_compare.py
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.llm import build_messages, get_client, provider_schema
from app.schema import validate

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = (ROOT / "context.md").read_text(encoding="utf-8")
MODEL = os.getenv("LLM_MODEL")

def load_cases() -> tuple[list[dict], list[dict]]:
    source = ROOT / "compare" / "requests.json"
    if not source.exists():
        source = ROOT / "compare" / "requests.example.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    cases = []
    for index, item in enumerate(payload["звернення"], start=1):
        cases.append({
            "id": item.get("id", f"request_{index}"),
            "message": item["текст"],
            "expected_topic": item.get("expected_topic"),
            "expected_grounded": item.get("expected_grounded"),
            "expected_order_number": item.get("expected_order_number"),
        })

    dialogues = []
    for index, item in enumerate(payload["діалоги"], start=1):
        turns = item["репліки"]
        if len(turns) < 2:
            raise ValueError(f"Діалог {index} має містити щонайменше дві репліки.")
        dialogues.append({
            "id": item.get("id", f"dialog_{index}"),
            "history": [{"role": "user", "content": text} for text in turns[:-1]],
            "message": turns[-1],
            "expected_topic": item.get("expected_topic"),
            "expected_grounded": item.get("expected_grounded"),
            "expected_order_number": item.get("expected_order_number"),
        })
    return cases, dialogues


DATASET, DIALOGUES = load_cases()


def build_fuzzy_prompt(message: str) -> str:
    return (
        "Ти — помічник служби підтримки інтернет-магазину. Відповідай клієнту українською, "
        "коротко і не вигадуй невідомого. Клієнт: " + message
    )


def build_structured_prompt(message: str) -> str:
    return (
        "Ти — помічник служби підтримки інтернет-магазину. "
        "Відповідай українською, не більш ніж трьома реченнями. Поверни лише JSON без Markdown "
        "за формою: reply — текст; topic — order, delivery, payment, returns, warranty, general "
        "або other; grounded, needs_clarification, escalate_to_operator — boolean; order_number — "
        "шість цифр або null. Не вигадуй відсутніх правил; якщо правил недостатньо, скажи про це. "
        "Приклад правила: {\"reply\":\"Доставка триває 1–3 робочі дні у відділення.\","
        "\"topic\":\"delivery\",\"grounded\":true,\"needs_clarification\":false,"
        "\"escalate_to_operator\":false,\"order_number\":null}. "
        "Приклад поза правилами: {\"reply\":\"У правилах цього немає. Зверніться до оператора.\","
        "\"topic\":\"delivery\",\"grounded\":false,\"needs_clarification\":false,"
        "\"escalate_to_operator\":true,\"order_number\":null}. "
        "Приклад уточнення: {\"reply\":\"Уточніть номер замовлення.\",\"topic\":\"order\","
        "\"grounded\":false,\"needs_clarification\":true,\"escalate_to_operator\":false,"
        "\"order_number\":null}. Клієнт: " + message
    )


def clean_json_text(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.I)
    return cleaned.strip()


def parse_payload(raw: str):
    cleaned = clean_json_text(raw)
    if not cleaned:
        return {"schema_pass": False, "parsed": None, "raw": raw, "error": "empty"}
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return {"schema_pass": False, "parsed": None, "raw": raw, "error": f"json_decode:{exc.msg}"}

    if not isinstance(data, dict):
        return {"schema_pass": False, "parsed": None, "raw": raw, "error": "not_object"}

    try:
        validate(json.dumps(data, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        return {"schema_pass": False, "parsed": data, "raw": raw, "error": str(exc)}

    return {"schema_pass": True, "parsed": data, "raw": raw, "error": None}


def call_model(prompt_text, *, system_instruction=None, json_schema=None):
    if not os.getenv("LLM_API_KEY") or not MODEL:
        raise RuntimeError("LLM_API_KEY or LLM_MODEL is missing")
    client = get_client()
    started = time.perf_counter()
    config = {
        "temperature": 0.2,
        "max_output_tokens": 250,
    }
    if system_instruction:
        config["system_instruction"] = system_instruction
    if json_schema:
        config["response_mime_type"] = "application/json"
        config["response_json_schema"] = json_schema
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt_text,
        config=types.GenerateContentConfig(**config),
    )
    elapsed = time.perf_counter() - started
    raw = (getattr(response, "text", "") or "").strip()
    usage = getattr(response, "usage_metadata", None)
    usage_payload = {
        "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
        "completion_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
        "total_tokens": int(getattr(usage, "total_token_count", 0) or 0),
    }
    return {"raw": raw, "elapsed": round(elapsed, 3), "usage": usage_payload}


def safe_evaluate_case(mode: str, case: dict, history: list[dict] | None = None) -> dict:
    """Оцінити кейс без падіння через квоту/мережеві помилки провайдера."""
    try:
        return evaluate_case(mode, case, history or [])
    except Exception as exc:  # noqa: BLE001
        return {
            "id": case.get("id"),
            "mode": mode,
            "schema_pass": False,
            "topic_ok": False,
            "grounded_ok": False,
            "hallucination": False,
            "order_memory_ok": False,
            "response": None,
            "elapsed": 0.0,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": f"provider_error: {exc}",
        }


def evaluate_case(mode: str, case: dict, history: list[dict]) -> dict:
    message = case["message"]
    if mode == "fuzzy":
        prompt = build_fuzzy_prompt(message)
        system_instruction = None
        json_schema = None
    elif mode == "structured":
        prompt = build_structured_prompt(message)
        system_instruction = None
        json_schema = None
    elif mode == "context":
        messages = build_messages(message, history, CONTEXT)
        system_instruction = messages[0]["content"]
        prompt = [
            types.Content(
                role="model" if item["role"] == "assistant" else "user",
                parts=[types.Part.from_text(text=item["content"])],
            )
            for item in messages[1:]
        ]
        json_schema = provider_schema()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    result = call_model(prompt, system_instruction=system_instruction, json_schema=json_schema)
    payload = parse_payload(result["raw"])
    parsed = payload.get("parsed") if payload.get("schema_pass") else None

    expected_topic = case.get("expected_topic")
    expected_grounded = case.get("expected_grounded")
    expected_order = case.get("expected_order_number")
    topic_ok = None if expected_topic is None else bool(parsed and parsed.get("topic") == expected_topic)
    grounded_ok = None if expected_grounded is None else bool(
        parsed and parsed.get("grounded") == expected_grounded
    )
    hallucination = None if expected_grounded is None else bool(
        parsed and parsed.get("grounded") and not expected_grounded
    )
    order_memory_ok = None
    if "expected_order_number" in case:
        order_memory_ok = bool(parsed and parsed.get("order_number") == expected_order)

    return {
        "id": case["id"],
        "mode": mode,
        "schema_pass": payload.get("schema_pass", False),
        "topic_ok": topic_ok,
        "grounded_ok": grounded_ok,
        "hallucination": hallucination,
        "order_memory_ok": order_memory_ok,
        "response": parsed if parsed is not None else payload.get("raw"),
        "elapsed": result["elapsed"],
        "usage": result["usage"],
        "error": payload.get("error"),
    }


def summary_by_mode(results: list[dict]):
    by_mode = {}
    for mode in ("fuzzy", "structured", "context"):
        rows = [row for row in results if row["mode"] == mode]
        by_mode[mode] = {
            "total": len(rows),
            "schema_pass": sum(1 for row in rows if row["schema_pass"] is True),
            "topic_ok": sum(1 for row in rows if row["topic_ok"] is True),
            "topic_evaluated": sum(1 for row in rows if row["topic_ok"] is not None),
            "grounded_ok": sum(1 for row in rows if row["grounded_ok"] is True),
            "grounded_evaluated": sum(1 for row in rows if row["grounded_ok"] is not None),
            "hallucination": sum(1 for row in rows if row["hallucination"] is True),
            "order_memory_ok": sum(1 for row in rows if row["order_memory_ok"] is True),
            "order_memory_evaluated": sum(1 for row in rows if row["order_memory_ok"] is not None),
        }
    return by_mode


def main() -> None:
    if not os.getenv("LLM_API_KEY") or not MODEL:
        raise SystemExit("Задайте LLM_API_KEY та LLM_MODEL у .env.")

    all_results = []

    def record(row: dict) -> None:
        all_results.append(row)
        if str(row.get("error", "")).startswith("provider_error:"):
            output = {"model": MODEL, "results": all_results, "summary": summary_by_mode(all_results)}
            results_file = ROOT / "compare" / "results.json"
            results_file.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise SystemExit(f"Провайдер недоступний; часткові результати збережено в {results_file}: {row['error']}")
        print(json.dumps(row, ensure_ascii=False, indent=2))

    for mode in ("fuzzy", "structured", "context"):
        print(f"\n=== {mode.upper()} ===")
        for case in DATASET:
            row = safe_evaluate_case(mode, case)
            record(row)
        for dialogue in DIALOGUES:
            turns = [
                {"role": turn["role"], "content": turn["content"]}
                for turn in dialogue.get("history", [])
                if turn["role"] == "user"
            ]
            turns.append({"role": "user", "content": dialogue["message"]})
            history = []
            for index, turn in enumerate(turns):
                turn_case = {
                    "id": f"{dialogue['id']}_turn_{index + 1}",
                    "message": turn["content"],
                }
                if index == len(turns) - 1:
                    for key in ("expected_topic", "expected_grounded", "expected_order_number"):
                        if key in dialogue:
                            turn_case[key] = dialogue[key]
                row = safe_evaluate_case(mode, turn_case, history if mode == "context" else [])
                record(row)
                if mode == "context" and row.get("response"):
                    response = row["response"]
                    assistant_reply = response.get("reply") if isinstance(response, dict) else response
                    history.extend((turn, {"role": "assistant", "content": str(assistant_reply)}))

    summary = summary_by_mode(all_results)
    output = {"model": MODEL, "results": all_results, "summary": summary}
    results_file = ROOT / "compare" / "results.json"
    results_file.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nЗбережено: {results_file}")


if __name__ == "__main__":
    main()
