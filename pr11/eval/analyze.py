"""Аналіз журналу: повільні, невдалі й повторні виклики, витрати, кеш."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path, since: str | None = None) -> list[dict]:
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
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def group(records: list[dict], key: str) -> dict:
    groups: dict = defaultdict(list)
    for record in records:
        groups[record.get(key)].append(record)
    return groups


def summary(records: list[dict]) -> None:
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
    attempts = [r for r in records if r.get("event") == "llm.attempt" and r.get("duration_ms") is not None]
    if not attempts:
        print("записів llm.attempt немає")
        return
    durations = [float(r["duration_ms"]) for r in attempts]
    print(
        f"llm.attempt: n={len(durations)}, "
        f"p50={percentile(durations, 0.5):.0f} ms, "
        f"p95={percentile(durations, 0.95):.0f} ms, "
        f"max={max(durations):.0f} ms"
    )
    print("найповільніші:")
    for r in sorted(attempts, key=lambda x: float(x.get("duration_ms", 0)), reverse=True)[:10]:
        print(
            f"  {r.get('duration_ms'):>6} ms | draft={r.get('draft_id')} | "
            f"provider={r.get('provider')} | model={r.get('model')} | attempt={r.get('attempt')}"
        )


def failed(records: list[dict]) -> None:
    err_attempts = [r for r in records if r.get("event") == "llm.attempt" and r.get("status") != "ok"]
    draft_done = {r.get("draft_id") for r in records if r.get("event") == "draft.done"}
    draft_failed = [r for r in records if r.get("event") == "draft.failed"]
    kinds = Counter(r.get("kind") or "unknown" for r in err_attempts)
    print(f"невдалих спроб: {len(err_attempts)}; за видом: {dict(kinds)}")
    print(f"остаточних збоїв чернеток: {len(draft_failed)}")

    rescued = {r.get("draft_id") for r in err_attempts if r.get("draft_id") in draft_done}
    wasted_cost = sum(float(r.get("cost") or 0.0) for r in err_attempts)
    print(f"врятовано повторами: {len(rescued)}; вартість невдалих спроб: ${wasted_cost:.6f}")


def repeated(records: list[dict]) -> None:
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    by_draft = group(attempts, "draft_id")
    multi_attempt = {d: rs for d, rs in by_draft.items() if d and len(rs) > 1}
    print(f"чернеток із кількома спробами: {len(multi_attempt)}")

    cache_keys = Counter(r.get("cache_key") for r in records if r.get("cache_key"))
    repeated_keys = [(k, c) for k, c in cache_keys.most_common(5) if c > 1]
    print(f"повторні ключі кешу: {repeated_keys}")


def spend(records: list[dict]) -> None:
    attempts = [r for r in records if r.get("event") in ("llm.attempt", "llm.cache_hit")]
    total_cost = sum(float(r.get("cost") or 0.0) for r in attempts)
    estimated_count = sum(1 for r in attempts if r.get("cost_estimated"))
    by_model: dict[str, float] = defaultdict(float)
    for r in attempts:
        by_model[str(r.get("model") or "unknown")] += float(r.get("cost") or 0.0)
    print(f"загальні витрати: ${total_cost:.6f} (оцінених записів: {estimated_count})")
    for model, cost in sorted(by_model.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {model}: ${cost:.6f}")


def cache_report(records: list[dict]) -> None:
    hits = sum(1 for r in records if r.get("event") == "cache.hit" or r.get("cached") is True)
    misses = sum(1 for r in records if r.get("event") == "cache.miss")
    bypasses = sum(1 for r in records if r.get("event") == "cache.bypass")
    total = hits + misses
    rate = (hits / total * 100.0) if total else 0.0
    print(f"влучань: {hits}, промахів: {misses}, обходів (fresh): {bypasses}, частка влучань: {rate:.1f}%")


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
        try:
            SECTIONS[name](records)
        except NotImplementedError as exc:
            print(f"(заготовка: {exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
