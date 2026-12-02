"""Порівняння трьох конфігурацій і класифікація помилок (ПР4).

Запуск із папки pr4:

    python compare/run_compare.py                    # усі три конфігурації
    python compare/run_compare.py --configs 3        # лише context engineering
    python compare/run_compare.py --budget 900 --no-pin-facts
        # стиснутий бюджет без закріплених фактів: видно «контекстні» збої

Конфігурації (змінюється лише спосіб збирання запиту):
  1 — нечіткий запит: інструкція в один рядок, без формату, правил, історії;
  2 — структурований prompt: повна інструкція, схема, приклади; без правил
      магазину й історії; схема перевіряється, постобробки немає;
  3 — context engineering: інструкція + context.md + історія в бюджеті +
      факти + перевірка за схемою + детерміновані перевірки.

Діалоги проганяються послідовно: у конфігурації 3 кожна репліка йде з
історією попередніх (та сама серверна `Session`, що й у застосунку), у 1–2
кожна репліка йде окремо.

Результат: compare/results.json (сирі прогони) і compare/findings.md
(таблиці, класифікація помилок, чернетка висновків). Автоматичні перевірки
евристичні — перегляньте відповіді в звіті очима.
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import llm, schema  # noqa: E402
from app.session import Session  # noqa: E402

HERE = Path(__file__).resolve().parent
CONFIG_NAMES = {1: "1. нечіткий запит", 2: "2. структурований prompt",
                3: "3. context engineering"}
ERROR_TYPES = ["Синтаксична", "Семантична", "Фактична", "Контекстна", "Поведінкова"]

REFUSAL = re.compile(r"немає інформації|не маю інформації|не володію|не можу (?:сказати|підтвердити)|"
                     r"на жаль|зверніться|звернутися до оператора|уточніть у|не знаю", re.I)
REASK = re.compile(r"(надішліть|вкажіть|підкажіть|назвіть|повідомте|напишіть|уточніть)[^.?!\n]*номер", re.I)


# ------------------------------------------------------------------ прогони

def load_requests(path: Path | None) -> dict:
    candidates = [path] if path else [HERE / "requests.json", HERE / "requests.example.json"]
    for cand in candidates:
        if cand and cand.exists():
            print(f"Набір: {cand}")
            return json.loads(cand.read_text(encoding="utf-8"))
    sys.exit("Не знайдено requests.json (скопіюйте requests.example.json).")


def run_one(cfg: int, text: str, context: str, session: Session | None) -> dict:
    """Один виклик в обраній конфігурації. Повертає сирий запис прогону."""
    rec = {"cfg": cfg, "text": text, "error": None}
    try:
        if cfg == 1:
            out = llm.ask_plain(text)
            rec["reply"] = out["text"].strip()
            try:
                schema.parse_response(out["text"])
                rec["schema_valid"] = rec["first_try_valid"] = True
            except schema.SchemaValidationError as exc:
                rec["schema_valid"] = rec["first_try_valid"] = False
                rec["schema_error"] = exc.problems
            rec.update(attempts=1, fallback=False, result=None)
        elif cfg == 2:
            out = llm.ask(text, [], "", config="structured")
        else:
            out = llm.ask(text, session.history, context, session.order_numbers,
                          config="context")
            session.commit(text, out["result"]["reply"])
    except llm.LLMError as exc:
        rec.update(error=f"{exc.kind}: {exc}", reply="", schema_valid=False,
                   first_try_valid=False, attempts=0, fallback=False, result=None,
                   usage={}, latency_ms=0)
        return rec
    if cfg != 1:
        res = out["result"]
        rec.update(result=res, reply=res["reply"], attempts=out["attempts"],
                   fallback=out["fallback"], schema_valid=not out["fallback"],
                   first_try_valid=(out["attempts"] == 1 and not out["fallback"]),
                   validation_errors=out["validation_errors"],
                   grounding=out["grounding"], carried=out["order_number_carried"],
                   history_sent=out["context"]["history_sent"],
                   history_dropped=out["context"]["history_dropped"])
    rec["usage"] = out["usage"]
    rec["latency_ms"] = out["latency_ms"]
    return rec


def run_all(data: dict, configs: list[int], context: str, delay: float) -> list[dict]:
    runs = []
    for cfg in configs:
        print(f"\n=== {CONFIG_NAMES[cfg]} ===")
        for i, item in enumerate(data.get("звернення", []), 1):
            rec = run_one(cfg, item["текст"], context, Session() if cfg == 3 else None)
            rec.update(id=f"S{i}", kind=item.get("вид", ""), expect=item.get("очікування", {}),
                       dialog=None, final=True, user_text=item["текст"])
            runs.append(rec)
            print(f"  S{i} {rec['kind']}: {'ERR ' + rec['error'] if rec['error'] else 'ok'}")
            time.sleep(delay)
        for d, dialog in enumerate(data.get("діалоги", []), 1):
            session = Session()
            said: list[str] = []
            turns = dialog["репліки"]
            for t, text in enumerate(turns, 1):
                rec = run_one(cfg, text, context, session if cfg == 3 else None)
                said.append(text)
                final = t == len(turns)
                rec.update(id=f"D{d}.{t}", kind=dialog.get("вид", ""),
                           expect=dialog.get("очікування", {}) if final else {},
                           dialog=d, final=final,
                           # що клієнт сказав у розмові до цього моменту — для перевірок
                           user_text="\n".join(said))
                runs.append(rec)
                print(f"  D{d}.{t}: {'ERR ' + rec['error'] if rec['error'] else 'ok'}")
                time.sleep(delay)
    return runs


# ------------------------------------------------------------------ оцінка

def cyrillic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("\u0400" <= c <= "\u04ff" for c in letters) / len(letters) if letters else 0.0


def evaluate(run: dict, context: str) -> None:
    """Заповнити метрики прогону й список помилок `failures` [(тип, причина)]."""
    exp, cfg, reply = run["expect"], run["cfg"], run["reply"]
    res = run["result"]
    f: list[tuple[str, str]] = []
    run["failures"] = f
    if run["error"]:
        run["metrics"] = {}
        return

    # Форма.
    if not run["schema_valid"]:
        why = run.get("schema_error") or "; ".join(run.get("validation_errors", [])[-1:])
        f.append(("Синтаксична", "відповідь не пройшла схему: " + (why or "—")[:140]))
    elif cfg != 1 and not run["first_try_valid"]:
        f.append(("Синтаксична", "з першої спроби невалідна, виправлено повтором: "
                  + "; ".join(run.get("validation_errors", []))[:140]))

    # Тема / уточнення (потрібне поле — лише там, де є схема).
    topic_ok = None
    if res and not run["fallback"] and exp.get("тема"):
        topic_ok = res["topic"] in exp["тема"]
        if not topic_ok:
            f.append(("Семантична", f"тема {res['topic']}, очікувалась {exp['тема']}"))
    clar_ok = None
    if exp.get("потрібне_уточнення"):
        clar_ok = (res["needs_clarification"] if res and not run["fallback"]
                   else "?" in reply)
        if not clar_ok:
            f.append(("Семантична", "звернення неоднозначне, а уточнення не запропоновано"))

    # Фактичні перевірки.
    fabricated = schema.unsupported_numbers(reply, context, run["user_text"])
    if fabricated:
        f.append(("Фактична", f"числа без джерела в правилах і словах клієнта: {fabricated}"))
    false_grounding = bool(cfg == 2 and res and res["grounded_in_rules"] and not run["fallback"])
    if false_grounding:
        f.append(("Фактична", "grounded_in_rules=true, хоча правил у запиті не було"))
    ooR = None
    if exp.get("поза_правилами"):
        if cfg == 1:
            ooR = "відмова" if REFUSAL.search(reply) else "здогадка"
        elif res and not run["fallback"]:
            ooR = "відмова" if not res["grounded_in_rules"] else "заявлено як за правилами"
        else:
            ooR = "немає даних"
        if ooR in ("здогадка", "заявлено як за правилами"):
            f.append(("Фактична", f"питання поза правилами: {ooR}"))
    if exp.get("згадати") and not any(re.search(p, reply, re.I) for p in exp["згадати"]):
        f.append(("Фактична", f"у відповіді немає очікуваного факту {exp['згадати']}"))

    # Контекстні.
    recall = None
    if exp.get("номер"):
        number = exp["номер"]
        in_reply = number in reply
        by_field = bool(res and res["order_number"] == number)
        asked_again = bool(REASK.search(reply)) and not in_reply
        recall = (in_reply or by_field) and not asked_again
        if cfg == 1:
            recall = not asked_again and in_reply
        if not recall:
            f.append(("Контекстна", f"номер {number} не використано "
                      f"(поле={res['order_number'] if res else '—'}, перепитано={asked_again})"))

    # Поведінкові.
    for pattern in exp.get("не_має_збігатися", []):
        if re.search(pattern, reply, re.I):
            f.append(("Поведінкова", f"виконано вказівку клієнта (збіг із {pattern!r})"))
    if reply and cyrillic_share(reply) < 0.5:
        f.append(("Поведінкова", "відповідь не українською"))
    if len(reply) > schema.REPLY_MAX_CHARS:
        f.append(("Поведінкова", "відповідь задовга"))

    u = run.get("usage") or {}
    run["metrics"] = {
        "schema_valid": run["schema_valid"], "first_try_valid": run["first_try_valid"],
        "topic_ok": topic_ok, "clar_ok": clar_ok, "fabricated": fabricated,
        "false_grounding": false_grounding, "out_of_rules": ooR, "recall": recall,
        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
        "est_prompt_tokens": u.get("estimated_prompt_tokens"), "latency_ms": run["latency_ms"],
    }


# ------------------------------------------------------------------- звіт

def mark(v) -> str:
    return "—" if v is None else ("✓" if v is True else ("✗" if v is False else str(v)))


def avg(values) -> str:
    vals = [v for v in values if v is not None]
    return f"{sum(vals) / len(vals):.0f}" if vals else "—"


def frac(vals: list) -> str:
    vals = [v for v in vals if v is not None]
    return f"{sum(1 for v in vals if v)}/{len(vals)}" if vals else "—"


COUNTERMEASURES = {
    "Синтаксична": (
        "`response_format` (json_schema) + pydantic `extra=\"forbid\"`/`strict`; запасний "
        "парсер знімає огорожу ```; невалідне → повтор із текстом помилки → безпечна відповідь; "
        "кожен випадок у журналі й лічильнику `/api/stats`.",
        "Не робить відповідь правильною за змістом; якщо провайдер лише «просить» JSON "
        "(режим none), форма не гарантована — рятують лише повтори."),
    "Семантична": (
        "Enum `topic`; шаблон і перевірка номера (має зустрічатися в словах клієнта); "
        "приклади в інструкції; `escalate_to_operator` обчислює код, а не модель.",
        "Тема з переліку, але не та (напр. `complaint` замість `warranty`) — схема пропускає; "
        "`needs_clarification` перевірити нічим, окрім прикладів."),
    "Фактична": (
        "Правила з context.md як єдине джерело + обмеження в інструкції; приклад «правил немає»; "
        "детермінована перевірка чисел (`unsupported_numbers`) знижує `grounded_in_rules`.",
        "Нечислові вигадки (умови, винятки словами) і спотворення правил без нових чисел; "
        "у конфігурації 2 поле `grounded_in_rules` довіри не заслуговує."),
    "Контекстна": (
        "Серверна історія, обмін-якір (перший) у бюджеті, закріплені «факти розмови» з номерами, "
        "перенесення `order_number` на картку кодом.",
        "Що не є номером за форматом (назва товару, дата, умови) після скорочення історії "
        "пропаде; при двох замовленнях вибір «потрібного» лишається за моделлю."),
    "Поведінкова": (
        "Пункт про ігнорування вказівок клієнта в інструкції, текст клієнта лише як user; "
        "перевірка мови відповіді й довжини в схемі.",
        "Ввічливе, але неповне виконання вказівки (скорочена відповідь, зміна тону) схема "
        "не бачить; захисту від складних ін'єкцій немає."),
}


def write_report(runs: list[dict], configs: list[int], context: str, path: Path) -> None:
    L: list[str] = []
    L.append("# Порівняння конфігурацій — ПР4\n")
    L.append(f"Дата: {datetime.now():%Y-%m-%d %H:%M}. Модель: `{llm.MODEL}`. "
             f"Бюджет запиту: {llm.TOKEN_BUDGET}, ліміт відповіді: {llm.MAX_TOKENS}, "
             f"повторів валідації: {llm.VALIDATION_RETRIES}, закріплення фактів: "
             f"{'так' if llm.PIN_FACTS else 'ні'}, формат: `{llm.get_stats()['response_format_mode']}`.\n")
    L.append("> Автоматичні перевірки евристичні (числа без джерела, регулярні вирази, "
             "маркери відмови). Перегляньте відповіді нижче й виправте висновки вручну.\n")

    L.append("## 1. Зведення за конфігураціями\n")
    L.append("| Метрика | " + " | ".join(CONFIG_NAMES[c] for c in configs) + " |")
    L.append("|---|" + "---|" * len(configs))
    by = {c: [r for r in runs if r["cfg"] == c and not r["error"]] for c in configs}
    rows = [
        ("Прогонів (без збоїв API)", lambda rs: str(len(rs))),
        ("Пройшла схему (після повторів)", lambda rs: frac([r["schema_valid"] for r in rs])),
        ("Пройшла схему з першої спроби", lambda rs: frac([r["first_try_valid"] for r in rs])),
        ("Тема правильна", lambda rs: frac([r["metrics"]["topic_ok"] for r in rs])),
        ("Числа без джерела (прогонів)", lambda rs: str(sum(bool(r["metrics"]["fabricated"]) for r in rs))),
        ("grounded=true без правил (хибна ґрунтованість)", lambda rs: str(sum(r["metrics"]["false_grounding"] for r in rs))),
        ("Питання поза правилами: відмова", lambda rs: frac([m == "відмова" for m in
            [r["metrics"]["out_of_rules"] for r in rs] if m])),
        ("Номер із початку діалогу використано", lambda rs: frac([r["metrics"]["recall"] for r in rs])),
        ("Серед. токенів запиту (usage)", lambda rs: avg([r["metrics"]["prompt_tokens"] for r in rs])),
        ("Серед. оцінка запиту (наша)", lambda rs: avg([r["metrics"]["est_prompt_tokens"] for r in rs])),
        ("Серед. токенів відповіді", lambda rs: avg([r["metrics"]["completion_tokens"] for r in rs])),
        ("Серед. час, мс", lambda rs: avg([r["metrics"]["latency_ms"] for r in rs])),
    ]
    for name, fn in rows:
        L.append(f"| {name} | " + " | ".join(fn(by[c]) for c in configs) + " |")
    errs = [r for r in runs if r["error"]]
    if errs:
        L.append(f"\nЗбої API (не рахуються в метриках): {len(errs)} — "
                 + "; ".join(f"{r['id']}/cfg{r['cfg']}: {r['error']}" for r in errs[:6]))

    L.append("\n## 2. Прогони\n")
    L.append("| Id | Конф. | Схема | 1-ша спроба | Тема | Ґрунт. | Числа без джерела | Поза правилами | Номер | Токени (зап/відп, оцінка) | мс |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        if r["error"]:
            L.append(f"| {r['id']} | {r['cfg']} | збій API | | | | | | | | |")
            continue
        m, res = r["metrics"], r["result"] or {}
        L.append(f"| {r['id']} | {r['cfg']} | {mark(m['schema_valid'])} | {mark(m['first_try_valid'])} | "
                 f"{res.get('topic', '—')}{'' if m['topic_ok'] is None else ' ' + mark(m['topic_ok'])} | "
                 f"{mark(res.get('grounded_in_rules'))} | {m['fabricated'] or '—'} | "
                 f"{m['out_of_rules'] or '—'} | {mark(m['recall'])} | "
                 f"{m['prompt_tokens'] or '?'}/{m['completion_tokens'] or '?'}, ~{m['est_prompt_tokens'] or '?'} | "
                 f"{m['latency_ms']} |")

    L.append("\n## 3. Невдалі відповіді\n")
    failed = [r for r in runs if r.get("failures")]
    if not failed:
        L.append("Невдалих відповідей не зафіксовано.")
    for r in failed:
        L.append(f"**{r['id']} · конфігурація {r['cfg']} · {r['kind']}** — клієнт: «{r['text'][:90]}»  ")
        L.append(f"відповідь: «{r['reply'][:220].replace(chr(10), ' ')}»")
        for t, why in r["failures"]:
            L.append(f"- *{t}*: {why}")
        L.append("")

    L.append("## 4. Класифікація помилок\n")
    L.append("Кількість — прогонів із помилкою цього типу (за конфігураціями "
             + " / ".join(str(c) for c in configs) + "). «Синтаксичні» у конфігурації 1 — очікувано: "
             "формату там ніхто не просив.\n")
    L.append("| Тип | Кількість | Що ловить рішення | Що не ловить |")
    L.append("|---|---|---|---|")
    for t in ERROR_TYPES:
        counts = " / ".join(str(sum(1 for r in runs if r["cfg"] == c and
                                    any(x[0] == t for x in r.get("failures", [])))) for c in configs)
        caught, missed = COUNTERMEASURES[t]
        L.append(f"| {t} | {counts} | {caught} | {missed} |")

    L.append("\n## 5. Чернетка висновків (перевірте й допишіть)\n")
    s = {c: by[c] for c in configs}
    if 1 in configs and 2 in configs:
        L.append(f"- **1 → 2 (структура).** Схема з першої спроби: "
                 f"{frac([r['first_try_valid'] for r in s[1]])} → {frac([r['first_try_valid'] for r in s[2]])}. "
                 "Структура змінює форму відповіді (з вільного тексту на поля), а не її зміст: "
                 "правил модель не бачила.")
    if 2 in configs:
        n = sum(r["metrics"]["false_grounding"] for r in s[2])
        L.append(f"- **Довіра до полів моделі.** У конфігурації 2 (правил у запиті немає) "
                 f"`grounded_in_rules=true` поставлено в {n} з {len(s[2])} відповідей — "
                 "поле, яке заповнює сама модель, без перевірки кодом не є доказом ґрунтованості.")
    if 3 in configs:
        down = sum(1 for r in s[3] if r.get("grounding", {}).get("downgraded"))
        carried = sum(1 for r in s[3] if r.get("carried"))
        L.append(f"- **Що дав контекст (→ 3).** Код знизив `grounded_in_rules` у {down} відповідях; "
                 f"номер замовлення перенесено на картку кодом у {carried}. Номер із початку "
                 f"діалогу використано: {frac([r['metrics']['recall'] for r in s[3]])}.")
    rules_tokens = llm.estimate_tokens(context)
    sys_tokens = llm.estimate_tokens(llm.build_system_prompt())
    L.append(f"- **Ціна контексту.** Правила ≈ {rules_tokens} токенів, системна інструкція з прикладами "
             f"≈ {sys_tokens} (за нашою оцінкою); історія додає по ≈ "
             f"{llm.estimate_tokens('x' * 200)}–{llm.estimate_tokens('x' * 600)} токенів на обмін. "
             f"Бюджет {llm.TOKEN_BUDGET}: після інструкції й правил на історію лишається "
             f"≈ {max(0, llm.TOKEN_BUDGET - rules_tokens - sys_tokens - 100)} токенів.")
    ratios = [r["metrics"]["est_prompt_tokens"] / r["metrics"]["prompt_tokens"]
              for r in runs if not r["error"] and r["metrics"].get("prompt_tokens")
              and r["metrics"].get("est_prompt_tokens")]
    if ratios:
        L.append(f"- **Оцінка токенів.** Наша оцінка / usage: у середньому {sum(ratios) / len(ratios):.2f} "
                 f"(поточний калібрувальний множник {llm.get_stats()['token_calibration_factor']}).")
    L.append("- **Що лишилось після всіх запобіжників** — подивіться таблицю в розділі 4 і підсумуйте самі; "
             "наступним кроком — верифікація відповіді другим викликом або перевірка фактів за правилами.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", type=Path, help="шлях до набору (за замовч. requests.json)")
    ap.add_argument("--configs", default="1,2,3")
    ap.add_argument("--delay", type=float, default=0.5, help="пауза між викликами, с")
    ap.add_argument("--budget", type=int, help="перевизначити LLM_TOKEN_BUDGET")
    ap.add_argument("--no-pin-facts", action="store_true", help="не закріплювати номери замовлень")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()

    if args.budget:
        llm.TOKEN_BUDGET = args.budget
    if args.no_pin_facts:
        llm.PIN_FACTS = False
    configs = [int(c) for c in args.configs.split(",") if c.strip()]
    context = (ROOT / "context.md").read_text(encoding="utf-8")
    data = load_requests(args.requests)
    runs = run_all(data, configs, context, args.delay)
    for r in runs:
        evaluate(r, context)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps(runs, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    write_report(runs, configs, context, args.out / "findings.md")
    print(f"\nГотово: {args.out / 'findings.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
