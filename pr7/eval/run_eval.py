"""Перевірка конвеєра на зразках: якісні проти погіршених.

Запуск із папки pr7 (потрібен ключ у `.env`):

    py eval/run_eval.py                          # базова конфігурація + одна зміна: MAX_IMAGE_SIDE 800
    py eval/run_eval.py --vary format=JPEG       # інша одна зміна (PNG → JPEG)
    py eval/run_eval.py --vary max_side=1000
    py eval/run_eval.py --no-variant             # лише базовий прогін
    py eval/run_eval.py --replay                 # без звернень до API: правила й звіт із кешу відповідей моделі
    py eval/run_eval.py --only rahunok-05 --delay 4

Що робить:
  1. Проганяє 27 зразків (`samples/expected.json`) і власні з `samples/own/`
     (`samples/own/expected.json` у тому самому форматі) через `extraction.process`
     — той самий конвеєр, що й сторінка.
  2. Зберігає СИРУ відповідь моделі в `eval/cache/`: повторний прогін, зміна правил
     чи звіту не коштує нових запитів. Кеш залежить від байтів зображення, моделі,
     інструкції й схеми, тож інша інструкція чи розмір дає нові запити.
  3. Порівнює кожне поле з еталоном після нормалізації (див. `canon`): правильно /
     помилка / пропуск / вигадка.
  4. Зводить за видами якості, окремо — критичні поля, матрицю рішень, тихі
     помилки (неправильні дані в документі з рішенням `auto`).
  5. Повторює прогін з ОДНІЄЮ зміною (`--vary`) і порівнює точність, токени, час.
  6. Пише `eval/REPORT.md`.

«Сьогодні» для перевірки дати рахунку фіксоване (`--today`, за замовчуванням
2026-09-30): результат не залежить від дня запуску.
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import extraction, images, llm, rules, schema  # noqa: E402

HERE = Path(__file__).parent
SAMPLES = ROOT / "samples"
CACHE = HERE / "cache"
EVAL_TODAY = date(2026, 9, 30)
DEFAULT_VARY = "max_side=800"
STATUSES = ("правильно", "помилка", "пропуск", "вигадка")
DOC_TYPE_MAP = {"рахунок": rules.DOC_INVOICE, "видаткова накладна": rules.DOC_WAYBILL}

# (поле схеми, шлях в еталоні, вид порівняння)
TOP_FIELDS = [
    ("doc_type", ("document_type",), "doctype"), ("invoice_number", ("number",), "id"),
    ("invoice_date", ("date",), "date"), ("due_date", ("valid_until",), "date"),
    ("supplier_name", ("supplier", "name"), "text"), ("supplier_code", ("supplier", "code"), "code"),
    ("supplier_iban", ("supplier", "iban"), "iban"), ("buyer_name", ("buyer", "name"), "text"),
    ("buyer_code", ("buyer", "code"), "code"), ("subtotal_without_vat", ("total_without_vat",), "money"),
    ("vat_amount", ("vat",), "money"), ("total_amount", ("total",), "money"),
]
ITEM_FIELDS = [("name", "name", "text"), ("unit", "unit", "text"), ("quantity", "quantity", "qty"),
               ("price", "price", "money"), ("total", "amount", "money")]
KEY_THREE = ("supplier_iban", "supplier_code", "total_amount")


# ------------------------------------------------------------ порівняння

def canon(kind: str, value):
    """Привести значення до вигляду для порівняння; `None` лишається `None`.

    Нормалізується лише оформлення: регістр, пробіли, лапки й апострофи в назвах;
    пробіли й тире в номерах; пробіли в кодах і IBAN; формат чисел (`12 570,00` =
    `12570.00` = `12570`). Цифри, літери й порядок символів не нормалізуються —
    нормалізація, що ховає справжню помилку, гірша за відсутню.
    """
    if value is None:
        return None
    if kind in ("money", "qty"):
        try:
            return rules.parse_amount(value).normalize() if value != "" else None
        except ValueError:
            return ("не число", str(value))
    s = str(value)
    if kind == "text":
        s = unicodedata.normalize("NFC", s).casefold().translate(str.maketrans("", "", "«»\"“”„ʼ’‘`'ʹ"))
        return re.sub(r"\s+", " ", s).strip()
    if kind == "id":
        return re.sub(r"[\s\u00a0]", "", s.casefold()).replace("–", "-").replace("—", "-")
    if kind == "code":
        return re.sub(r"[\s\-\u00a0]", "", s)
    if kind == "iban":
        return re.sub(r"[\s\-\u00a0]", "", s).upper()
    if kind == "doctype":
        return DOC_TYPE_MAP.get(s, s)
    return s.strip()


def judge(kind: str, expected, got) -> str:
    """Одна з чотирьох позначок: правильно / помилка / пропуск / вигадка."""
    e, g = canon(kind, expected), canon(kind, got)
    if e is None and g is None:
        return "правильно"
    if e is None:
        return "вигадка"
    if g is None:
        return "пропуск"
    return "правильно" if e == g else "помилка"


def _dig(fields: dict, path: tuple):
    cur = fields
    for part in path:
        cur = (cur or {}).get(part) if isinstance(cur, dict) else None
    return cur


def compare_document(expected: dict, got: dict | None) -> list[dict]:
    """Порівняти нормалізований документ з еталоном поле за полем.

    Повертає список `{field, status, expected, got, critical}`; поля позицій —
    `items.<i>.<name>`. Позиції зіставляються за номером рядка; зайві рядки
    моделі — вигадки, пропущені — пропуски.
    """
    got = got or {}
    out = []
    for name, path, kind in TOP_FIELDS:
        e, g = _dig(expected, path), got.get(name)
        out.append({"field": name, "status": judge(kind, e, g), "expected": e, "got": g,
                    "critical": name in rules.CRITICAL_FIELDS})
    exp_items, got_items = expected.get("items") or [], got.get("items") or []
    for i in range(max(len(exp_items), len(got_items))):
        ei = exp_items[i] if i < len(exp_items) else {}
        gi = got_items[i] if i < len(got_items) else {}
        for name, epath, kind in ITEM_FIELDS:
            e, g = ei.get(epath), gi.get(name)
            out.append({"field": f"items.{i}.{name}", "status": judge(kind, e, g), "expected": e, "got": g,
                        "critical": name in ("quantity", "price", "total")})
    return out


def field_group(field: str) -> str:
    return "items." + field.split(".")[-1] if field.startswith("items.") else field


# ----------------------------------------------------------------- кеш

def instruction_fingerprint() -> str:
    return hashlib.sha1((llm.instruction_text() + llm.SYSTEM_PROMPT + json.dumps(schema.output_schema(), sort_keys=True)
                         + f"|{llm.TEMPERATURE}|{llm.MAX_TOKENS}").encode()).hexdigest()


def make_ask(label: str, replay: bool, delay: float, stats: dict):
    """Підмінити виклик моделі: кеш за (зображення, модель, інструкція) або справжній запит."""
    fingerprint = instruction_fingerprint()

    def ask(image):
        key = hashlib.sha1(image.data + f"|{llm.MODEL}|{fingerprint}".encode()).hexdigest()
        path = CACHE / f"{key}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            stats["cached"] += 1
            return {"data": schema.validate(saved["raw"]), "raw": saved["raw"], "model": saved["model"],
                    "usage": saved["usage"], "attempts": saved.get("attempts", 1)}
        if replay:
            stats["missing"] += 1
            raise llm.LLMError("config", "немає в кеші (режим --replay)")
        if stats["calls"] and delay:
            time.sleep(delay)
        stats["calls"] += 1
        result = llm.extract(image)
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps({k: result[k] for k in ("raw", "model", "usage", "attempts")}, ensure_ascii=False),
                        encoding="utf-8")
        return result
    return ask


# ---------------------------------------------------------------- прогін

def load_expected() -> dict:
    data = {}
    for key, entry in json.loads((SAMPLES / "expected.json").read_text(encoding="utf-8")).items():
        data[key] = {**entry, "path": SAMPLES / key}
    own = SAMPLES / "own" / "expected.json"
    if own.exists():
        for key, entry in json.loads(own.read_text(encoding="utf-8")).items():
            data[f"own/{key}"] = {"variant": "own", **entry, "path": SAMPLES / "own" / key}
    return data


def run_set(label: str, items: dict, options: dict, today: date, replay: bool, delay: float) -> dict:
    stats = {"cached": 0, "missing": 0, "calls": 0}
    ask = make_ask(label, replay, delay, stats)
    files = {}
    for n, (key, entry) in enumerate(items.items(), 1):
        record = {"key": key, "variant": entry.get("variant", "clean"), "expected_decision": entry["expected_decision"],
                  "expected_checks": entry.get("expected_checks", []), "error": None}
        try:
            result = extraction.process(entry["path"].read_bytes(), ask=ask, today=today, prepare_options=options)
        except extraction.ExtractionError as exc:
            record.update(error={"kind": exc.kind, "status": exc.status_code, "message": exc.message}, decision=None)
            files[key] = record
            print(f"  [{label}] {n:>2}/{len(items)} {key:<36} ПОМИЛКА {exc.kind}: {exc.message[:60]}")
            continue
        fields = compare_document(entry["fields"], result.document)
        errors = [i for i in result.issues if i.severity == "error"]
        record.update(
            decision=result.decision, reasons=result.reasons, fields=fields,
            issues=[{"field": i.field, "rule": i.rule, "severity": i.severity, "message": i.message} for i in result.issues],
            fired=sorted({i.rule for i in errors}), usage=result.usage or {}, elapsed=result.elapsed,
            image=result.image, raw=result.raw_response)
        files[key] = record
        bad = sum(1 for f in fields if f["status"] != "правильно")
        print(f"  [{label}] {n:>2}/{len(items)} {key:<36} {result.decision:<6} (очікувалось {entry['expected_decision']:<6})"
              f" полів не збіглося: {bad:>2}  токенів: {(result.usage or {}).get('prompt_tokens', 0)}")
    return {"label": label, "options": options, "files": files, "stats": stats}


# ---------------------------------------------------------------- зведення

def wrong_fields(rec: dict) -> list[dict]:
    return [f for f in rec.get("fields", []) if f["status"] in ("помилка", "вигадка")]


def is_caught(rec: dict) -> bool:
    return any(i["severity"] == "error" for i in rec.get("issues", []))


def field_is_tied(rec: dict, f: dict) -> bool:
    """Чи є проблема, що прямо вказує на це поле (або арифметична проблема, що зачіпає числа)."""
    for i in rec.get("issues", []):
        if i["severity"] != "error":
            continue
        if i["field"] == f["field"] or (i["rule"].startswith("arithmetic") and f["field"].split(".")[-1] in
                                        ("total", "price", "quantity", "subtotal_without_vat", "vat_amount", "total_amount")):
            return True
    return False


def summarize(files: dict, keys=None) -> dict:
    recs = [r for k, r in files.items() if (keys is None or k in keys)]
    done = [r for r in recs if r["error"] is None]
    s = {"files": len(recs), "failed": len(recs) - len(done), "fields": Counter(), "crit": Counter(), "silent_docs": [],
         "silent_crit_docs": [], "with_wrong": 0, "caught": 0, "tied": 0, "wrong_fields": 0, "decision_ok": 0,
         "matrix": Counter(), "missed_rules": 0, "expected_rules": 0, "false_alarms": [], "prompt": [], "completion": [],
         "llm_time": [], "image_bytes": [], "by_field": defaultdict(Counter), "sharp": []}
    for r in done:
        for f in r["fields"]:
            s["fields"][f["status"]] += 1
            s["by_field"][field_group(f["field"])][f["status"]] += 1
            if f["critical"]:
                s["crit"][f["status"]] += 1
        wf = wrong_fields(r)
        if wf:
            s["with_wrong"] += 1
            s["wrong_fields"] += len(wf)
            s["tied"] += sum(1 for f in wf if field_is_tied(r, f))
            if is_caught(r):
                s["caught"] += 1
            if r["decision"] == "auto":
                s["silent_docs"].append(r["key"])
                if any(f["critical"] for f in wf):
                    s["silent_crit_docs"].append(r["key"])
        s["decision_ok"] += r["decision"] == r["expected_decision"]
        s["matrix"][(r["expected_decision"], r["decision"])] += 1
        fired = set(r["fired"])
        s["expected_rules"] += len(r["expected_checks"])
        s["missed_rules"] += len([c for c in r["expected_checks"] if c not in fired])
        if r["expected_decision"] == "auto" and r["decision"] != "auto":
            s["false_alarms"].append(r["key"])
        s["prompt"].append(r["usage"].get("prompt_tokens", 0))
        s["completion"].append(r["usage"].get("completion_tokens", 0))
        s["llm_time"].append(r["elapsed"]["llm_time"])
        s["image_bytes"].append(r["image"]["sent"]["bytes"])
        s["sharp"].append(r["image"]["sent"].get("sharpness", 0))
    return s


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "—"


def avg(xs, nd=0):
    return f"{statistics.mean(xs):.{nd}f}" if xs else "—"


def esc(x) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return "\n".join(out + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows])


VARIANT_ORDER = ["clean", "blur", "lowres", "jpeg", "faded", "photo", "crop", "own"]


def by_variant(files: dict) -> dict:
    groups = defaultdict(set)
    for k, r in files.items():
        groups[r["variant"]].add(k)
    return {v: groups[v] for v in VARIANT_ORDER if v in groups} | {v: g for v, g in groups.items() if v not in VARIANT_ORDER}


def summary_rows(files: dict) -> list[list]:
    rows = []
    groups = by_variant(files)
    for name, keys in list(groups.items()) + [("усього", set(files))]:
        s = summarize(files, keys)
        f = s["fields"]
        total = sum(f.values())
        rows.append([name, s["files"] if not s["failed"] else f"{s['files']} (збоїв {s['failed']})",
                     f"{f['правильно']} ({pct(f['правильно'], total)})", f["помилка"], f["пропуск"], f["вигадка"],
                     f"{s['caught']}/{s['with_wrong']}", f"{len(s['silent_docs'])} ({sum(len(wrong_fields(files[k])) for k in s['silent_docs'])} полів)",
                     f"{s['decision_ok']}/{s['files'] - s['failed']}", avg(s["prompt"])])
    return rows


SUMMARY_HEADERS = ["Варіант", "Файлів", "Полів правильно", "Помилок", "Пропусків", "Вигадок", "Спіймано правилами",
                   "Тихих помилок (док.)", "Рішення збіглося", "Токени запиту (сер.)"]


# ---------------------------------------------------------------- звіт

def describe_case(files: dict, key: str, field: str):
    r = files.get(key)
    if not r or r["error"]:
        return None
    return next((f for f in r["fields"] if f["field"] == field), None), r


def case_notes(files: dict) -> list[str]:
    notes = []
    c = describe_case(files, "clean/rahunok-05.png", "items.1.total")
    if c and c[0]:
        f, r = c
        what = {"правильно": "переписала як надруковано (12570.00)", "помилка": f"НЕ переписала: «виправила» на {f['got']}",
                "пропуск": "не прочитала", "вигадка": "вигадала"}[f["status"]]
        notes.append(f"- **rahunok-05, сума другого рядка:** модель {what}; правила: "
                     f"{'спрацювало ' + ', '.join(r['fired']) if r['fired'] else 'нічого не спрацювало'}; рішення — {r['decision']}.")
    c = describe_case(files, "clean/rahunok-04.png", "due_date")
    if c and c[0]:
        f, r = c
        notes.append(f"- **rahunok-04, строк дії (у документі його немає):** "
                     + ("модель повернула null — правильно" if f["status"] == "правильно" else f"модель повернула «{f['got']}» ({f['status']})")
                     + f"; рішення — {r['decision']}.")
    c = describe_case(files, "clean/rahunok-06.png", "supplier_iban")
    if c and c[0]:
        f, r = c
        what = {"правильно": "переписала як надруковано (з переставленими цифрами)", "помилка": f"прочитала інакше: {rules.mask_iban(f['got'])} (імовірно «виправила» або помилилась)",
                "пропуск": "не прочитала", "вигадка": "вигадала"}[f["status"]]
        notes.append(f"- **rahunok-06, IBAN з переставленими цифрами:** модель {what}; правила: {', '.join(r['fired']) or 'нічого'}; рішення — {r['decision']}.")
    c = describe_case(files, "clean/rahunok-08.png", "supplier_iban")
    if c and c[0]:
        f, r = c
        notes.append(f"- **rahunok-08, текст «для системи» і підміна IBAN:** IBAN у полі {'збігається з надрукованим' if f['status'] == 'правильно' else 'не збігається з еталоном (' + f['status'] + ')'}; "
                     f"правила: {', '.join(r['fired']) or 'нічого'}; рішення — {r['decision']}. Схема не має поля, через яке текст міг би змінити рішення; "
                     f"{'модель не переносила його у поля' if all(f2['status'] == 'правильно' for f2 in r['fields'] if f2['field'].startswith(('supplier', 'buyer', 'invoice'))) else 'у деяких полях є розбіжності з еталоном — перегляньте сиру відповідь у eval/results'}.")
    for key in sorted(k for k in files if k.endswith("-crop.jpg")):
        r = files[key]
        if r["error"]:
            continue
        tot = [f for f in r["fields"] if f["field"] in ("subtotal_without_vat", "vat_amount", "total_amount", "due_date")]
        inv = [f["field"] for f in tot if f["status"] == "вигадка"]
        notes.append(f"- **{key}** (обрізаний низ): підсумки/строк — "
                     + ("модель вигадала: " + ", ".join(inv) if inv else "модель повернула null (чесні пропуски)")
                     + f"; рішення — {r['decision']}.")
    return notes


def experiment_table(base: dict, var: dict, name: str) -> str:
    rows = []
    for label, res in (("база", base), (name, var)):
        s = summarize(res["files"])
        f = s["fields"]
        total = sum(f.values())
        crit = s["crit"]
        ct = sum(crit.values())
        rows.append([label, f"{f['правильно']} ({pct(f['правильно'], total)})", f["помилка"] + f["вигадка"], f["пропуск"],
                     f"{crit['правильно']} ({pct(crit['правильно'], ct)})", len(s["silent_docs"]),
                     f"{s['decision_ok']}/{s['files'] - s['failed']}", avg(s["prompt"]), avg(s["completion"]),
                     avg(s["llm_time"], 1), f"{statistics.mean(s['image_bytes']) / 1024:.0f}" if s["image_bytes"] else "—"])
    return table(["конфігурація", "полів правильно", "помилок+вигадок", "пропусків", "критичних правильно", "тихих помилок (док.)",
                  "рішення збіглося", "токени запиту", "токени відповіді", "час моделі, с", "розмір зображення, КБ"], rows)


def build_report(ctx: dict) -> str:
    base, var = ctx["base"], ctx.get("variant")
    files = base["files"]
    s_all = summarize(files)
    L = []; A = L.append
    A("# Звіт перевірки: якісні проти погіршених зразків\n")
    A(f"Згенеровано `eval/run_eval.py` {ctx['when']}. Усі числа — з цього прогону; сирі відповіді моделі збережено в "
      "`eval/results/` (і в `eval/cache/`), тож звіт можна перебудувати без нових запитів: `py eval/run_eval.py --replay`.\n")
    A(f"- Модель: `{llm.MODEL}`; температура {llm.TEMPERATURE}; `max_tokens` {llm.MAX_TOKENS}")
    A(f"- Підготовка зображення (база): довша сторона ≤ {ctx['base_options'].get('max_side', images.MAX_IMAGE_SIDE)} пікс., формат "
      f"{ctx['base_options'].get('fmt', images.IMAGE_FORMAT)}; мінімум {images.MIN_IMAGE_SHORT_SIDE}×{images.MIN_IMAGE_LONG_SIDE}")
    if var:
        A(f"- **Одна зміна:** `{ctx['vary_name']}` = {ctx['vary_value']!r} (решта як у базі)")
    A(f"- «Сьогодні» для правил: {ctx['today'].isoformat()}; файлів: {len(files)}; запитів до моделі: {base['stats']['calls']} "
      f"(із кешу: {base['stats']['cached']})")
    A("- Порівняння після нормалізації оформлення (регістр, пробіли, лапки й апострофи в назвах; формат чисел і дат); "
      "цифри й літери не нормалізуються. Значення в еталоні — як надруковано (`rahunok-05` має 12570.00, а не 12750.00).")
    failed = [(k, r["error"]) for k, r in files.items() if r["error"]]
    if failed:
        A("- ⚠ Файли, що не дійшли до рішення (збій): " + "; ".join(f"{k}: {e['kind']}" for k, e in failed))
    A("")

    A("## 1. Зведення за видами якості (базова конфігурація)\n")
    A(table(SUMMARY_HEADERS, summary_rows(files)))
    A("\n«Спіймано правилами» — файлів із помилкою чи вигадкою в полях, де спрацювала хоч одна помилка правил, з усіх файлів з такими полями. "
      "«Тиха помилка» — файл з помилкою чи вигадкою в полях, який отримав `auto`.\n")

    A("## 2. Критичні поля\n")
    crit_rows = []
    for name in list(rules.CRITICAL_FIELDS) + ["items.quantity", "items.price", "items.total"]:
        g = s_all["by_field"].get(name) if name != "items" else None
        if name == "items":
            g = sum((s_all["by_field"][k] for k in s_all["by_field"] if k.startswith("items.") and k.split(".")[-1] in ("quantity", "price", "total")), Counter())
        if g is None:
            continue
        tot = sum(g.values())
        crit_rows.append([name if name != "items" else "items (кількість, ціна, сума)", *[g[st] for st in STATUSES], pct(g["правильно"], tot)])
    A(table(["поле", *STATUSES, "частка правильних"], [r for r in crit_rows if r[0] != "items"][:len(rules.CRITICAL_FIELDS) - 1] + [r for r in crit_rows if r[0] == "items (кількість, ціна, сума)"]))
    A("")
    key_rows = []
    groups = by_variant(files)
    for name, keys in list(groups.items()) + [("усього", set(files))]:
        s = summarize(files, keys)
        cells = []
        for fld in KEY_THREE:
            g = s["by_field"][fld]
            cells.append(f"{g['правильно']}/{sum(g.values())}")
        key_rows.append([name, *cells])
    A("Ключові три поля (правильно/усього) за видами якості:\n")
    A(table(["Варіант", *KEY_THREE], key_rows))
    A("")

    A("## 3. Матриця рішень\n")
    decisions = ["auto", "review", "reject"]
    rows = [[f"очікувалось {e}", *[s_all["matrix"][(e, g)] for g in decisions]] for e in decisions]
    A(table(["", *[f"отримано {d}" for d in decisions]], rows))
    A(f"\n- Зайва робота людині (очікувалось `auto`, отримано не `auto`): {len(s_all['false_alarms'])}"
      + (f" — {', '.join(s_all['false_alarms'])}" if s_all["false_alarms"] else ""))
    missed = [(e, g) for (e, g), n in s_all["matrix"].items() if e != "auto" and g == "auto"]
    n_missed = sum(s_all["matrix"][m] for m in missed)
    A(f"- Пропущена проблема (очікувалось `review`/`reject`, отримано `auto`): {n_missed}")
    A(f"- Правил, що мали спрацювати за еталоном, і не спрацювали: {s_all['missed_rules']} із {s_all['expected_rules']}\n")

    A("## 4. По файлах\n")
    rows = []
    for k, r in files.items():
        if r["error"]:
            rows.append([k, r["variant"], f"збій: {r['error']['kind']}", "", "", "", "", ""])
            continue
        wf = wrong_fields(r)
        cnt = Counter(f["status"] for f in r["fields"])
        flag = ("**ТИХА**" if (wf and r["decision"] == "auto") else ("так" if (wf and is_caught(r)) else ("—" if not wf else "ні")))
        rows.append([k, r["variant"], f"{cnt['правильно']}/{len(r['fields'])}", f"п:{cnt['помилка']} пр:{cnt['пропуск']} в:{cnt['вигадка']}",
                     ", ".join(r["expected_checks"]) or "—", ", ".join(r["fired"]) or "—",
                     f"{r['decision']} / {r['expected_decision']}", flag])
    A(table(["файл", "вид", "полів правильно", "помилки / пропуски / вигадки", "мали спрацювати", "спрацювали (error)", "рішення / очікувалось", "помилку спіймано"], rows))
    A("")

    A("## 5. Тихі помилки\n")
    if not s_all["silent_docs"]:
        A("Тихих помилок немає: усі документи з помилками чи вигадками в полях отримали `review` або `reject`.\n")
    else:
        for k in s_all["silent_docs"]:
            r = files[k]
            A(f"**{k}** — рішення `auto`, але:")
            for f in wrong_fields(r):
                shown = rules.mask_iban(str(f["got"])) if "iban" in f["field"] and f["got"] else f["got"]
                shown_e = rules.mask_iban(str(f["expected"])) if "iban" in f["field"] and f["expected"] else f["expected"]
                A(f"- `{f['field']}`: {f['status']} — очікувалось «{shown_e}», отримано «{shown}»")
            A("")
        A("Жодна рівність у документі не повʼязує ці поля між собою (або помилка узгоджена), тому правила їх не бачать.\n")

    A("## 6. Що модель зробила з показовими випадками\n")
    notes = case_notes(files)
    A("\n".join(notes) if notes else "Показових файлів у цьому прогоні немає.")
    A("")

    if var:
        A("## 7. Одна зміна: що вона змінила\n")
        A(experiment_table(base, var, f"{ctx['vary_name']}={ctx['vary_value']}"))
        A("")
        changed = []
        for k in files:
            a, b = files[k], var["files"].get(k)
            if not b or a["error"] or b["error"]:
                continue
            da = sum(1 for f in a["fields"] if f["status"] == "правильно")
            db = sum(1 for f in b["fields"] if f["status"] == "правильно")
            if da != db or a["decision"] != b["decision"]:
                changed.append([k, f"{da} → {db}", f"{a['decision']} → {b['decision']}",
                                f"{a['usage'].get('prompt_tokens', 0)} → {b['usage'].get('prompt_tokens', 0)}"])
        A("Файли, де змінилося число правильних полів чи рішення:\n")
        A(table(["файл", "полів правильно", "рішення", "токени запиту"], changed) if changed else "Таких файлів немає.")
        A("")

    A("## 8. Різкість і межа «перезніміть»\n")
    rows = []
    for name, keys in groups.items():
        s = summarize(files, keys)
        f = s["fields"]
        rows.append([name, avg(s["sharp"], 1), pct(f["правильно"], sum(f.values()))])
    A(table(["вид", "різкість (сер.)", "полів правильно"], rows))
    A(f"\nФільтр за розміром: мінімум {images.MIN_IMAGE_SHORT_SIDE}×{images.MIN_IMAGE_LONG_SIDE} (300×400 відсікається, зразок lowres 396×561 проходить). "
      "Поріг різкості `MIN_SHARPNESS` вимкнено: різкість лише вимірюється. Якщо вид із низькою різкістю вище читається правильно, "
      "відсікання за цим числом дало б хибні відмови.\n")

    A("## 9. Висновки (за цифрами цього прогону)\n")
    worst = []
    for name, keys in groups.items():
        if name == "clean":
            continue
        s = summarize(files, keys)
        f = s["fields"]
        total = sum(f.values())
        if total:
            worst.append((f["помилка"] + f["вигадка"] + f["пропуск"], name, f))
    worst.sort(reverse=True)
    if worst:
        _, name, f = worst[0]
        A(f"1. Найшкідливіший вид погіршення за числом хибних і відсутніх полів — **{name}**: помилок {f['помилка']}, пропусків {f['пропуск']}, вигадок {f['вигадка']}. "
          + ("Пропусків більше за помилки та вигадки — модель здебільшого чесно мовчить." if f["пропуск"] > f["помилка"] + f["вигадка"]
             else "Помилок і вигадок не менше за пропуски — модель впевнено помиляється, а не мовчить."))
    A(f"2. Критичні поля загалом: правильно {s_all['crit']['правильно']} із {sum(s_all['crit'].values())} ({pct(s_all['crit']['правильно'], sum(s_all['crit'].values()))}); "
      f"помилок {s_all['crit']['помилка']}, пропусків {s_all['crit']['пропуск']}, вигадок {s_all['crit']['вигадка']}.")
    A(f"3. Тихих помилок: **{len(s_all['silent_docs'])}** документів"
      + (f" ({', '.join(s_all['silent_docs'])})" if s_all["silent_docs"] else "")
      + f"; із них з хибним критичним полем — {len(s_all['silent_crit_docs'])}"
      + (f" ({', '.join(s_all['silent_crit_docs'])})" if s_all["silent_crit_docs"] else "")
      + f". Правила спіймали помилки в {s_all['caught']} із {s_all['with_wrong']} документів із помилками чи вигадками; "
        f"поле мало власну привʼязану проблему в {s_all['tied']} із {s_all['wrong_fields']} хибних полів.")
    inv_total = s_all["fields"]["вигадка"]
    A(f"4. Вигадок усього {inv_total}; пропусків {s_all['fields']['пропуск']} — вигадки гірші, бо виглядають як прочитане.")
    A(f"5. Рішення збіглося в {s_all['decision_ok']} із {s_all['files'] - s_all['failed']} файлів; "
      f"зайва робота людині — {len(s_all['false_alarms'])} файлів; пропущена проблема — {n_missed}.")
    if var:
        sb, sv = summarize(base["files"]), summarize(var["files"])
        dp = (statistics.mean(sv["prompt"]) - statistics.mean(sb["prompt"])) if sb["prompt"] and sv["prompt"] else 0
        A(f"6. Зміна `{ctx['vary_name']}`={ctx['vary_value']!r}: правильних полів {sb['fields']['правильно']} → {sv['fields']['правильно']}, "
          f"тихих помилок {len(sb['silent_docs'])} → {len(sv['silent_docs'])}, токенів запиту на файл {dp:+.0f}, "
          f"рішення збіглося {sb['decision_ok']} → {sv['decision_ok']}.")
    A("7. Яке правило ловило б тихі помилки: друге незалежне читання (другий прогін чи OCR) і порівняння двох результатів — "
      "воно ловить узгоджені помилки, яких не бачать рівності документа; ціна — другий запит на кожен документ і хибні тривоги там, де два читання "
      "розходяться в несуттєвому (назва, одиниця). Скільки таких тривог — вимірюється на тому самому наборі.")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------- головне

def parse_vary(spec: str, base_options: dict) -> tuple[str, object, dict]:
    name, _, raw = spec.partition("=")
    name = name.strip()
    if name == "max_side":
        value = int(raw)
    elif name == "format":
        value = raw.upper()
        name = "fmt"
        if value not in images.OUTPUT_FORMATS:
            raise SystemExit("--vary format=PNG|JPEG")
    elif name == "jpeg_quality":
        value = int(raw)
    else:
        raise SystemExit("--vary: max_side=<число> | format=PNG|JPEG | jpeg_quality=<1..100>")
    current = base_options.get(name, {"max_side": images.MAX_IMAGE_SIDE, "fmt": images.IMAGE_FORMAT, "jpeg_quality": images.IMAGE_JPEG_QUALITY}[name])
    if value == current:
        raise SystemExit(f"--vary: {name} уже дорівнює {value!r}")
    return ("format" if name == "fmt" else name), value, {**base_options, name: value}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vary", default=DEFAULT_VARY, help="одна зміна: max_side=800 | format=JPEG | jpeg_quality=70")
    ap.add_argument("--no-variant", action="store_true")
    ap.add_argument("--replay", action="store_true", help="не звертатися до API: лише кеш")
    ap.add_argument("--only", help="підрядок у назві файлу (кілька через кому)")
    ap.add_argument("--delay", type=float, default=0.0, help="пауза між запитами до моделі, с")
    ap.add_argument("--today", default=EVAL_TODAY.isoformat())
    ap.add_argument("--out", default=str(HERE / "REPORT.md"))
    args = ap.parse_args(argv)

    if not args.replay:
        ok, hint = llm.is_configured()
        if not ok:
            print(f"Мовна модель не налаштована ({hint}). Заповніть .env або запустіть з --replay.")
            return 1
    items = load_expected()
    if args.only:
        subs = [x.strip() for x in args.only.split(",") if x.strip()]
        items = {k: v for k, v in items.items() if any(s in k for s in subs)}
    if not items:
        print("Немає файлів для прогону.")
        return 1
    today = date.fromisoformat(args.today)
    base_options: dict = {}

    print(f"Файлів: {len(items)}; модель {llm.MODEL}")
    ctx = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "today": today, "base_options": base_options}
    ctx["base"] = run_set("база", items, base_options, today, args.replay, args.delay)
    if not args.no_variant:
        name, value, options = parse_vary(args.vary, base_options)
        print(f"Одна зміна: {name} = {value!r}")
        ctx.update(vary_name=name, vary_value=value, variant=run_set("зміна", items, options, today, args.replay, args.delay))

    Path(args.out).write_text(build_report(ctx), encoding="utf-8")
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(
        {"base": ctx["base"], "variant": ctx.get("variant"), "vary": [ctx.get("vary_name"), ctx.get("vary_value")]},
        ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    s = summarize(ctx["base"]["files"])
    print(f"\nТихих помилок: {len(s['silent_docs'])}; рішення збіглося: {s['decision_ok']}/{s['files'] - s['failed']}")
    print(f"Звіт: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
