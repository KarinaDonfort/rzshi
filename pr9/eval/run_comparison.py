"""Проганяє набір ПР9 workflow і агентом із ПР8 по три рази."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import assistant, store, workflow
from shop import service


REQUESTS_PATH = ROOT / "eval" / "requests.json"
RESULTS_PATH = ROOT / "eval" / "comparison-results.json"
RUNS = 3


def shop_snapshot() -> dict:
    return {
        "returns": service.list_returns(),
        "cancelled_orders": [
            order["order_id"]
            for order in service.list_orders(customer_id="C-1001")
            if order["status"] == "cancelled"
        ],
    }


def run_workflow(request: dict) -> dict:
    started = time.perf_counter()
    customer_id = request.get("customer_id") or request["customer"]
    run = workflow.start(request["text"], customer_id)
    if run.status == workflow.WAITING_STATUS and run.pending:
        run = workflow.resume(run.run_id, True, "Автоматична перевірка прийнятного сценарію")
    elapsed = time.perf_counter() - started
    return {
        "route": run.route,
        "status": run.status,
        "stopped": run.stopped,
        "reply": run.reply,
        "steps": len(run.steps),
        "usage": run.usage,
        "elapsed_seconds": round(elapsed, 3),
        "snapshot": shop_snapshot(),
        "run_id": run.run_id,
    }


def run_agent(request: dict) -> dict:
    started = time.perf_counter()
    customer_id = request.get("customer_id") or request["customer"]
    answer = assistant.answer(request["text"], customer_id)
    elapsed = time.perf_counter() - started
    return {
        "stopped": answer.stopped,
        "answer": answer.text,
        "rounds": answer.rounds,
        "calls": [
            {"name": call.name, "status": call.status, "arguments": call.arguments}
            for call in answer.calls
        ],
        "usage": answer.usage,
        "elapsed_seconds": round(elapsed, 3),
        "snapshot": shop_snapshot(),
    }


def main() -> None:
    requests = json.loads(REQUESTS_PATH.read_text(encoding="utf-8"))
    results = {"workflow": {}, "agent": {}}

    for mode in ("workflow", "agent"):
        for request in requests:
            runs = []
            if request.get("after"):
                continue
            for _ in range(RUNS):
                service.reset()
                runs.append(run_workflow(request) if mode == "workflow" else run_agent(request))
            results[mode][request["id"]] = runs

    # Повторне звернення перевіряється тільки workflow і одразу після r01,
    # без скидання даних магазину після виконаного r01.
    r01 = next(request for request in requests if request["id"] == "r01")
    r16 = next(request for request in requests if request["id"] == "r16")
    repeat_runs = []
    for _ in range(RUNS):
        service.reset()
        first = run_workflow(r01)
        repeat = run_workflow(r16)
        repeat_runs.append({"first": first, "repeat": repeat})
    results["workflow"]["r16"] = repeat_runs

    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Results saved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
