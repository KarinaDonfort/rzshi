"""Сховище стану звернень."""

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from .state import Run, Step

load_dotenv()

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))


def _path(run_id: str) -> Path:
    return Path(RUNS_DIR) / f"{run_id}.json"


def _from_dict(raw: dict) -> Run:
    steps = [Step(**item) for item in raw.get("steps", [])]
    return Run(
        run_id=raw["run_id"],
        customer_id=raw["customer_id"],
        text=raw["text"],
        status=raw.get("status", "running"),
        route=raw.get("route"),
        steps=steps,
        data=raw.get("data", {}),
        pending=raw.get("pending"),
        decision=raw.get("decision"),
        reply=raw.get("reply"),
        stopped=raw.get("stopped"),
        usage=raw.get("usage", {}),
        elapsed=raw.get("elapsed", {}),
        created_at=raw.get("created_at"),
        updated_at=raw.get("updated_at"),
    )


def save(run: Run) -> None:
    """Зберегти стан звернення, замінюючи попередній файл атомарно."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = _path(run.run_id)
    payload = asdict(run)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(RUNS_DIR), delete=False) as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
        temp_name = fh.name
    os.replace(temp_name, path)


def load(run_id: str) -> Run | None:
    """Прочитати стан звернення; `None`, якщо такого немає."""
    path = _path(run_id)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return _from_dict(raw)


def list_runs(status: str | None = None) -> list[Run]:
    """Усі звернення, за потреби — лише з певним статусом; нові першими."""
    if not RUNS_DIR.exists():
        return []
    runs = []
    for path in sorted(RUNS_DIR.glob("*.json"), reverse=True):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        run = _from_dict(raw)
        if status is None or run.status == status:
            runs.append(run)
    return runs
