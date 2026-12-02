"""Аналіз журналу: повільні, невдалі й повторні виклики, витрати, кеш.

Запуск із папки pr11:

    python eval/analyze.py                       # logs/app.jsonl, усі розділи
    python eval/analyze.py logs/app.jsonl --since 2026-10-23 --section slow

Читання файлу, відбір за датою і допоміжні функції готові. Розділи
звіту — заготовки: поля, за якими вони працюють, — ваші, бо назви
подій і полів ви обрали, коли писали записи в шлюзі й фонових задачах.
`summary` працює на будь-якому журналі й показує, що в ньому взагалі є.

Орієнтир для кожного розділу — питання, на яке він відповідає; воно в
докстрінгу. Відповідь — числа й кілька рядків журналу, а не переказ.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path, since: str | None = None) -> list[dict]:
    """Прочитати JSON lines. Рядки, які не розбираються, рахуються й
    пропускаються; `since` — дата або час у форматі ISO, від якого брати
    записи (порівнюється з полем `ts` як рядок)."""
    records: list[dict] = []
    broken = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                broken += 1
                continue
            if since and str(record.get("ts", "")) < since:
                continue
            records.append(record)
    if broken:
        print(f"(пропущено рядків, що не розбираються: {broken})", file=sys.stderr)
    return records


def percentile(values: list[float], p: float) -> float | None:
    """p-й процентиль (0 ≤ p ≤ 1) за найближчим рангом; `None` для
    порожнього списку."""
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def group(records: list[dict], key: str) -> dict:
    """Згрупувати записи за значенням поля."""
    groups: dict = defaultdict(list)
    for record in records:
        groups[record.get(key)].append(record)
    return groups


def summary(records: list[dict]) -> None:
    """Що взагалі є в журналі: скільки записів, за який час, яких подій і
    рівнів скільки. Працює на будь-якому журналі."""
    if not records:
        print("записів немає")
        return
    stamps = [r.get("ts", "") for r in records]
    print(f"записів: {len(records)}; від {min(stamps)} до {max(stamps)}")
    print("рівні:", dict(Counter(r.get("level") for r in records)))
    print("події:")
    for event, count in Counter(r.get("event") for r in records).most_common():
        print(f"  {count:>6}  {event}")


def slow(records: list[dict]) -> None:
    """Які виклики найповільніші й що таке «повільно» в цих числах?

    Розподіл тривалості звертань до провайдера (медіана, p95, максимум),
    а не середнє; десятка найдовших із ідентифікаторами, провайдером,
    моделлю, спробою; де пройшов час — у черзі, до першого фрагмента чи
    в генерації; розріз за провайдером і годиною.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    values = [float(r["duration_ms"]) for r in attempts if isinstance(r.get("duration_ms"), (int, float))]
    print(f"викликів: {len(attempts)}; медіана {percentile(values, .5)} мс; "
          f"p95 {percentile(values, .95)} мс; максимум {max(values) if values else None} мс")
    print("розріз за провайдером:")
    for provider, rows in group(attempts, "provider").items():
        durs = [float(r["duration_ms"]) for r in rows if isinstance(r.get("duration_ms"), (int, float))]
        print(f"  {provider}: n={len(durs)}, медіана={percentile(durs, .5)} мс, p95={percentile(durs, .95)} мс")
    by_hour = defaultdict(list)
    for record in attempts:
        stamp = str(record.get("ts", ""))
        if len(stamp) >= 13:
            by_hour[stamp[:13]].append(float(record.get("duration_ms") or 0))
    print("розріз за годиною:")
    for hour, durations in sorted(by_hour.items()):
        print(f"  {hour}: n={len(durations)}, p95={percentile(durations, .95)} мс")
    print("найповільніші:")
    for r in sorted(attempts, key=lambda x: float(x.get("duration_ms") or 0), reverse=True)[:10]:
        print(f"  {r.get('duration_ms')} мс; draft={r.get('draft_id')} request={r.get('request_id')} "
              f"provider={r.get('provider')} model={r.get('model')} attempt={r.get('attempt')} "
              f"queue={r.get('queue_wait_ms')} ms first_token={r.get('first_token_ms')} ms")


def failed(records: list[dict]) -> None:
    """Що й чому не вдалося?

    Невдалі спроби за видом збою; остаточні збої чернеток; частка
    чернеток із невдалою першою спробою, які все ж завершилися успіхом
    (чи окупилися повтори); вартість спроб, які нічого не дали.
    """
    failed_attempts = [r for r in records if r.get("event") == "llm.attempt" and r.get("status") == "error"]
    print("невдалі спроби:", dict(Counter(r.get("kind") for r in failed_attempts)))
    drafts = [r for r in records if r.get("event") == "draft.failed"]
    print(f"остаточних збоїв чернеток: {len(drafts)}")
    failed_first = {
        r.get("draft_id") for r in failed_attempts
        if r.get("attempt") == 1 and r.get("draft_id")
    }
    done_after_retry = {
        r.get("draft_id") for r in records
        if r.get("event") == "draft.done" and (r.get("attempts") or 0) > 1
    }
    rescued = len(failed_first & done_after_retry)
    rescue_rate = rescued / len(failed_first) if failed_first else 0
    print(f"врятованих повтором: {rescued}/{len(failed_first)} ({rescue_rate:.1%})")
    failed_cost = sum(float(r.get("cost") or 0) for r in failed_attempts)
    print(f"вартість невдалих спроб: {failed_cost:.6f} USD")


def repeated(records: list[dict]) -> None:
    """Що ми робили двічі?

    Той самий ключ кешу кілька разів за короткий час (кандидати на кеш
    і питання «чому»); чернетки з кількома спробами (повтори шлюзу);
    клієнти з серіями замовлень за хвилину.
    """
    cache_events = [r for r in records if r.get("event") in ("llm.cache.hit", "llm.cache.miss")
                    and r.get("cache_key")]
    counts = Counter(r.get("cache_key") for r in cache_events)
    print("повторювані ключі кешу:")
    for key, count in counts.most_common(10):
        if count > 1:
            print(f"  {key[:12]}…: {count}")
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    by_draft = group(attempts, "draft_id")
    retried = [(draft, rows) for draft, rows in by_draft.items()
               if len(rows) > 1 and draft]
    print(f"чернетки з кількома спробами: {len(retried)}")
    for draft, rows in retried[:10]:
        print(f"  {draft}: " + ", ".join(str(r.get("kind") or r.get("status")) for r in rows))
    print("клієнти:", dict(Counter(r.get("client") for r in records if r.get("event") == "draft.done")))


def spend(records: list[dict]) -> None:
    """Скільки це коштувало?

    Вартість і токени за день, за модель, за клієнта; середня вартість
    чернетки; частка вартості, яка припала на спроби зі збоєм і на
    запасний варіант; скільки записів без вартості або з оцінкою.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    with_cost = [r for r in attempts if isinstance(r.get("cost"), (int, float))]
    estimates = [r for r in with_cost if r.get("cost_estimated")]
    print("витрати за день:")
    days = defaultdict(float)
    tokens_in = defaultdict(int)
    tokens_out = defaultdict(int)
    for r in with_cost:
        day = str(r.get("ts", ""))[:10]
        cost = float(r.get("cost") or 0)
        days[day] += cost
        usage = r.get("usage") or r.get("tokens") or {}
        if isinstance(usage, dict):
            tokens_in[day] += int(usage.get("prompt_tokens") or 0)
            tokens_out[day] += int(usage.get("completion_tokens") or 0)
    for day, cost in sorted(days.items()):
        print(f"  {day}: {cost:.6f} USD; вхід {tokens_in[day]}, вихід {tokens_out[day]}")
    by_model = defaultdict(float)
    by_client = defaultdict(float)
    for r in with_cost:
        by_model[str(r.get("model") or "unknown")] += float(r.get("cost") or 0)
        by_client[str(r.get("client") or "unknown")] += float(r.get("cost") or 0)
    print("за моделлю:", {k: round(v, 6) for k, v in by_model.items()})
    print("за клієнтом:", {k: round(v, 6) for k, v in by_client.items()})
    print(f"з оцінкою вартості: {len(estimates)}; без вартості: "
          f"{len([r for r in attempts if r.get('cost') is None])}")
    total_cost = sum(float(r.get("cost") or 0) for r in with_cost)
    failed_cost = sum(float(r.get("cost") or 0) for r in with_cost if r.get("status") == "error")
    fallback_cost = sum(float(r.get("cost") or 0) for r in with_cost if r.get("fallback"))
    print(f"невдалі спроби: {failed_cost:.6f} USD ({failed_cost / total_cost:.1%} від суми)"
          if total_cost else "невдалі спроби: 0.000000 USD")
    print(f"fallback: {fallback_cost:.6f} USD")
    done = [r for r in records if r.get("event") == "draft.done"]
    if done:
        print(f"середня вартість чернетки: "
              f"{sum(float(r.get('cost') or 0) for r in done) / len(done):.6f} USD")


def cache_report(records: list[dict]) -> None:
    """Що дав кеш?

    Влучання, промахи, обходи (`fresh`) і частка влучань; скільки
    звертань до провайдера й грошей заощаджено; які звернення
    повторювалися найчастіше.
    """
    hits = [r for r in records if r.get("event") == "llm.cache.hit"]
    misses = [r for r in records if r.get("event") == "llm.cache.miss"]
    bypassed = [r for r in records if r.get("event") == "llm.cache.bypass"]
    total = len(hits) + len(misses)
    share = len(hits) / total if total else 0
    print(f"влучань {len(hits)}; промахів {len(misses)}; обходів {len(bypassed)}; "
          f"частка влучань {share:.3%}")
    saved = sum(float(r.get("cost_saved") or 0) for r in hits)
    print(f"заощаджено звертань до провайдера: {len(hits)}; "
          f"оцінена економія: {saved:.6f} USD")
    print("найчастіше повторювані звернення:")
    counts = Counter(r.get("cache_key") for r in [*hits, *misses] if r.get("cache_key"))
    for key, count in counts.most_common(10):
        if count > 1:
            print(f"  {key[:12]}…: {count}")


SECTIONS = {
    "summary": summary,
    "slow": slow,
    "failed": failed,
    "repeated": repeated,
    "spend": spend,
    "cache": cache_report,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", default="logs/app.jsonl")
    parser.add_argument("--since", help="брати записи від цієї дати/часу (ISO), наприклад 2026-10-23")
    parser.add_argument("--section", choices=["all", *SECTIONS], default="all")
    args = parser.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"журналу немає: {path}", file=sys.stderr)
        return 1
    records = load(path, args.since)

    names = list(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        print(f"\n=== {name}")
        SECTIONS[name](records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
