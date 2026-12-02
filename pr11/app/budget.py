"""Денний ліміт витрат: скільки застосунок може витратити за добу.

Обмеження частоти з ПР10 рахує запити за хвилину і не завадить
витратити місячний бюджет рівномірним потоком. Тут рахуються гроші за
день на весь застосунок. Ліній дві: мʼяка — попередження на частці
`WARN_AT` (оператор бачить, журнал отримує `WARNING`), жорстка —
відмова після вичерпання.

Модуль знає лише суму, ліміт і день. Шлюз (`app/gateway.py`) викликає
`check()` перед платним звертанням до провайдера і `record(cost)`
після нього; веб-рівень показує `status()` на сторінці.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* де перевіряти: перед кожним платним викликом у шлюзі — обовʼязково
  (влучання в кеш безкоштовне й перевірки не потребує); чи ще й до
  запуску фонової роботи, щоб оператор дізнався одразу, а не подією
  через секунду;
* що з двома одночасними викликами на залишок бюджету: обидва пройдуть
  перевірку. Резервувати очікувану вартість наперед і уточнювати після
  — чи змиритися з невеликим перевищенням;
* стан на диску: лічильник у памʼяті обнулюється з перезапуском — і
  перезапуск «поповнює» бюджет. Файл у `state/` з датою і сумою,
  атомарний запис, як у ПР9;
* межа доби: за яким часом — локальним чи UTC; коли саме відновлюється
  ліміт і як це сказати операторові (`resets_at`);
* чернетка, яка вже генерується, коли бюджет вичерпався посеред неї:
  дати завершити чи перервати;
* вартість `None` (не визначено): рахувати як нуль, як оцінку, чи
  відмовляти, бо не знаємо, скільки витратили.
"""

import os
import json
import logging
import math
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DAILY_USD = float(os.getenv("BUDGET_DAILY_USD", "1.00"))
WARN_AT = float(os.getenv("BUDGET_WARN_AT", "0.8"))
BUDGET_FILE = os.getenv("BUDGET_FILE", "state/budget.json")
_lock = threading.Lock()


def _local_timezone():
    return datetime.now().astimezone().tzinfo or timezone.utc


def _day_and_reset() -> tuple[str, datetime, str]:
    tz = _local_timezone()
    now = datetime.now(tz)
    day = now.date().isoformat()
    midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), tz)
    return day, midnight, midnight.isoformat(timespec="seconds")


def _load_state() -> tuple[str, float, dict[str, float]]:
    day, _, _ = _day_and_reset()
    if not BUDGET_FILE:
        return day, 0.0, {}
    path = Path(BUDGET_FILE)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return day, 0.0, {}
    except (OSError, ValueError) as exc:
        raise RuntimeError("Не вдалося прочитати файл стану денного бюджету") from exc
    if not isinstance(data, dict) or not isinstance(data.get("day"), str):
        raise RuntimeError("Файл стану денного бюджету має некоректний формат")
    if data["day"] != day:
        return day, 0.0, {}

    try:
        spent = float(data["spent"])
        if spent < 0 or not math.isfinite(spent):
            raise ValueError("invalid spent amount")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("Файл стану денного бюджету має некоректні витрати") from exc

    reservations = data.get("reservations", {})
    if not isinstance(reservations, dict):
        raise RuntimeError("Файл стану денного бюджету має некоректні резерви")
    validated_reservations: dict[str, float] = {}
    try:
        for key, value in reservations.items():
            amount = float(value)
            if amount < 0 or not math.isfinite(amount):
                raise ValueError("invalid reservation amount")
            validated_reservations[str(key)] = amount
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("Файл стану денного бюджету має некоректні резерви") from exc
    return day, spent, validated_reservations


def _save(day: str, spent: float, reservations: dict[str, float]) -> None:
    if not BUDGET_FILE:
        return
    path = Path(BUDGET_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, _, resets_at = _day_and_reset()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"day": day, "spent": round(spent, 6),
                               "reservations": reservations, "resets_at": resets_at},
                              ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class BudgetExceeded(Exception):
    """Денний ліміт вичерпано. `spent`, `limit` — у доларах; `resets_at` —
    коли ліміт відновиться, у форматі ISO."""

    def __init__(self, spent: float, limit: float, resets_at: str) -> None:
        super().__init__(f"денний ліміт витрат {limit:.2f} $ вичерпано (витрачено {spent:.4f} $); "
                         f"відновиться {resets_at}")
        self.spent = spent
        self.limit = limit
        self.resets_at = resets_at


def settings() -> dict:
    """Чинні налаштування — для сторінки."""
    return {"daily_usd": DAILY_USD, "warn_at": WARN_AT, "file": BUDGET_FILE}


def check(expected_cost: float | None = None) -> None:
    """Переконатися, що платний виклик ще дозволений; інакше підняти
    `BudgetExceeded`. `expected_cost` — очікувана вартість, якщо ви
    вирішите резервувати її наперед."""
    with _lock:
        _, spent, reservations = _load_state()
        expected = max(0.0, expected_cost or 0.0)
        reserved = sum(reservations.values())
        if spent + reserved + expected > DAILY_USD + 1e-12:
            _, _, resets_at = _day_and_reset()
            raise BudgetExceeded(spent, DAILY_USD, resets_at)


def reserve(expected_cost: float) -> str:
    """Atomically reserve a call's upper-bound cost before invoking the provider."""
    with _lock:
        day, spent, reservations = _load_state()
        expected = max(0.0, float(expected_cost))
        if spent + sum(reservations.values()) + expected > DAILY_USD + 1e-12:
            _, _, resets_at = _day_and_reset()
            raise BudgetExceeded(spent, DAILY_USD, resets_at)
        reservation_id = uuid.uuid4().hex
        reservations[reservation_id] = expected
        _save(day, spent, reservations)
        return reservation_id


def record(cost: float | None, reservation_id: str | None = None) -> None:
    """Зарахувати вартість виконаного звертання до витрат дня."""
    with _lock:
        day, spent, reservations = _load_state()
        if reservation_id:
            reservations.pop(reservation_id, None)
        before = spent
        if cost is not None:
            spent = round(spent + max(0.0, float(cost)), 6)
        _save(day, spent, reservations)
        if before < DAILY_USD * WARN_AT <= spent:
            logging.warning("budget.warning", extra={
                "day": day, "spent": spent, "limit": DAILY_USD,
                "remaining": max(0.0, round(DAILY_USD - spent, 6)),
            })


def release(reservation_id: str | None) -> None:
    if not reservation_id:
        return
    with _lock:
        day, spent, reservations = _load_state()
        if reservations.pop(reservation_id, None) is not None:
            _save(day, spent, reservations)


def status() -> dict:
    """Стан для `GET /api/usage` і сторінки: наприклад,
    `{"day": "2026-10-23", "spent": 0.1234, "limit": 1.0, "remaining": 0.8766,
    "warning": False, "exceeded": False, "resets_at": "2026-10-24T00:00:00+03:00"}`."""
    with _lock:
        day, spent, reservations = _load_state()
        _, _, resets_at = _day_and_reset()
        reserved = sum(reservations.values())
        remaining = max(0.0, round(DAILY_USD - spent - reserved, 6))
        exceeded = spent + reserved >= DAILY_USD
        warning = (not exceeded) and (spent + reserved >= DAILY_USD * WARN_AT)
        return {
            "day": day,
            "spent": spent,
            "limit": DAILY_USD,
            "remaining": remaining,
            "reserved": round(reserved, 6),
            "warning": warning,
            "exceeded": exceeded,
            "resets_at": resets_at,
        }
