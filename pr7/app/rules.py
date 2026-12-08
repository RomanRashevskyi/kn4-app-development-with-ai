"""Програмні правила: нормалізація й перевірка змісту вилучених даних.

Схема (`app/schema.py`) каже, що IBAN — рядок, а сума — число. Чи це справжній
IBAN і чи сходиться сума з позиціями, знає лише документ: у рахунку багато
надлишковості — контрольні розряди, підсумки, ПДВ. Модель, яка прочитала 8
замість 3, цю надлишковість порушує, і код це бачить. Правила не знають ні про
модель, ні про веб-рівень: на вході словник, перевірений схемою, на виході —
нормалізований документ і перелік проблем.

**Нормалізація** (детермінована, у коді, а не в моделі): дати → `YYYY-MM-DD`
(зокрема «3 вересня 2026 р.»), суми й кількості → `Decimal` («12 570,00»,
«12570.00», `12570`), IBAN → без пробілів, великими літерами, коди → цифри. Що не
вдалося розібрати, лишається рядком як було, а проблема `*_format` вказує на
поле: нормалізація не вигадує значення і не ховає помилку.

**Гроші — лише `Decimal`.** Ні `float`, ні проміжних округлень.

**Допуск арифметики `Decimal("0.01")`.** Усі суми друкуються з копійками.
Добуток «кількість × ціна» точний, а надрукований у рядку підсумок округлено
до копійки, тож вони можуть розійтися максимум на півкопійки; ще півкопійки —
запас на різні правила округлення (half-up чи half-even) у обліковій системі
постачальника. Допуск більший за копійку сховав би реальну помилку, менший —
давав би хибні тривоги на коректних рахунках.

**Серйозність.** `error` — проблема, через яку документ не може піти без
людини (кожна означає ризик для грошей або сумнів у прочитаному). `warning` —
відхилення, що не ставить під сумнів платіж: розбіжність *назви* з довідником
при збіжних коді й IBAN, розбіжність імені покупця при правильному коді,
відсутні назва чи одиниця виміру в рядку. Рішення за серйозністю ухвалює
`app/extraction.py`.

**Що правила принципово не ловлять:** узгоджені помилки (модель прочитала
ціну й суму рядка відповідно до однієї хибної цифри), хибну назву товару чи
одиницю виміру, і взагалі все, що не звʼязане жодною рівністю.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"

TOLERANCE = Decimal("0.01")
VAT_RATE = Decimal("0.20")
CENT = Decimal("0.01")

DOC_INVOICE = "рахунок на оплату"
DOC_WAYBILL = "накладна"
DOC_OTHER = "інше"

# Поля, без яких документ не може піти без людини (розділ 3 завдання).
CRITICAL_FIELDS = ("invoice_number", "invoice_date", "supplier_name", "supplier_code", "supplier_iban",
                   "buyer_name", "buyer_code", "items", "total_amount")

MONTHS = {"січ": 1, "лют": 2, "берез": 3, "квіт": 4, "трав": 5, "черв": 6, "лип": 7, "серп": 8,
          "верес": 9, "жовт": 10, "листопад": 11, "груд": 12}
LEGAL_FORMS = {"тов", "тзов", "фоп", "пп", "пат", "ат", "тдв", "прат", "ап"}
_APOSTROPHES = str.maketrans("", "", "ʼ’‘`'ʹ")
_QUOTES = str.maketrans("", "", "«»\"“”„")


@dataclass
class Issue:
    """Проблема, знайдена правилом.

    `field` — шлях до поля (`supplier_iban`, `items.1.total`: індекс рядка з
    нуля); сторінка підсвічує поле з таким шляхом. `rule` — коротка назва
    правила. `message` — пояснення для людини, яка перевірятиме документ.
    `severity` — `error` або `warning`.
    """

    field: str
    rule: str
    message: str
    severity: str = "error"


@dataclass
class Analysis:
    """Результат: нормалізований документ і знайдені проблеми."""

    document: dict
    issues: list[Issue] = field(default_factory=list)


def load_reference() -> tuple[dict, list[dict]]:
    """Прочитати реквізити своєї компанії й довідник постачальників."""
    company = json.loads((REFERENCE_DIR / "company.json").read_text(encoding="utf-8"))
    suppliers = json.loads((REFERENCE_DIR / "suppliers.json").read_text(encoding="utf-8"))
    return company, suppliers


# ----------------------------------------------------------- нормалізація

def parse_amount(value) -> Decimal:
    """«12 570,00», «12570.00», `12570`, `Decimal` → `Decimal`; інакше `ValueError`.

    Якщо в рядку є і кома, і крапка, десятковим роздільником вважається та, що
    стоїть правіше; єдина кома — десяткова (в українських документах), єдина
    крапка — десяткова. Неоднозначне («1,234,567») — помилка, а не здогадка.
    """
    if isinstance(value, bool):
        raise ValueError("не число")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    s = str(value).strip().casefold()
    s = re.sub(r"(грн\.?|гривень|гривні|uah|₴)", "", s)
    s = re.sub(r"[\s\u00a0\u202f\u2009]", "", s)
    if not re.fullmatch(r"[+-]?[\d.,]*\d[\d.,]*", s):
        raise ValueError(f"«{value}» не схоже на число")
    if "," in s and "." in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        s = s.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif s.count(",") > 1 or s.count(".") > 1:
        raise ValueError(f"«{value}»: неоднозначний запис числа")
    else:
        s = s.replace(",", ".")
    try:
        return Decimal(s)
    except InvalidOperation as exc:
        raise ValueError(f"«{value}» не схоже на число") from exc


def money(value: Decimal) -> Decimal:
    """Гроші з двома знаками, якщо значення їх не втрачає; інакше як є."""
    q = value.quantize(CENT)
    return q if q == value else value


def quantity(value: Decimal) -> Decimal:
    """Кількість без зайвих нулів: `20.000` → `20`."""
    return value.quantize(Decimal(1)) if value == value.to_integral_value() else value.normalize()


def parse_date(value) -> date:
    """Дата з надрукованого вигляду; інакше `ValueError` з поясненням.

    Приймає `2026-09-03`, `03.09.2026`, `3/9/2026`, `3 вересня 2026 р.`. Двозначний
    рік — помилка (додумувати століття не можна). Неіснуюча дата (31 лютого) —
    теж помилка.
    """
    s = str(value).strip().casefold().translate(_APOSTROPHES).translate(_QUOTES)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.fullmatch(r"(\d{1,2})[./\-](\d{1,2})[./\-](\d{4})\s*(?:р\.?|року)?", s)
        if m:
            d, mo, y = map(int, m.groups())
        else:
            m = re.fullmatch(r"(\d{1,2})\s+([а-щьюяіїєґ]+)\s+(\d{4})\s*(?:р\.?|року)?", s)
            if not m:
                raise ValueError(f"«{value}»: невідомий формат дати")
            d, y = int(m.group(1)), int(m.group(3))
            month = next((n for stem, n in MONTHS.items() if m.group(2).startswith(stem)), None)
            if month is None:
                raise ValueError(f"«{value}»: невідома назва місяця")
            mo = month
    try:
        return date(y, mo, d)
    except ValueError:
        raise ValueError(f"дати {d:02d}.{mo:02d}.{y} не існує") from None


def normalize_iban(value: str) -> str:
    return re.sub(r"[\s\-\u00a0]", "", value).upper()


def normalize_code(value: str) -> str:
    return re.sub(r"[\s\-\u00a0]", "", value)


def normalize_doc_type(value: str | None) -> str | None:
    """Звести довільний опис типу до одного з трьох значень."""
    if value is None:
        return None
    s = value.casefold()
    if "накладн" in s:
        return DOC_WAYBILL
    if "рахунок" in s and "акт" not in s:
        return DOC_INVOICE
    return DOC_OTHER


def norm_name(value: str) -> str:
    """Назва для порівняння: без регістру, лапок, апострофів і організаційної форми."""
    tokens = re.findall(r"[^\W_]+", value.casefold().translate(_APOSTROPHES).translate(_QUOTES))
    return " ".join(t for t in tokens if t not in LEGAL_FORMS)


def mask_iban(value: str | None) -> str:
    """IBAN для журналу: лише країна. Повний IBAN в журнал не пишемо."""
    return "UA**…****" if value else "—"


# --------------------------------------------------- контрольні розряди

def iban_format_ok(iban: str) -> bool:
    """Український IBAN: `UA` + 27 цифр = 29 символів."""
    return re.fullmatch(r"UA\d{27}", iban) is not None


def iban_checksum_ok(iban: str) -> bool:
    """ISO 13616: перші чотири символи в кінець, літери → числа (A=10…Z=35), залишок від ділення на 97 = 1."""
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{1,30}", iban):
        return False
    rearranged = iban[4:] + iban[:4]
    digits = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(digits) % 97 == 1


def edrpou_valid(code: str) -> bool:
    """ЄДРПОУ: 8 цифр, контрольний розряд — остання.

    Ваги перших семи цифр: `7,1,2,3,4,5,6` для кодів у діапазоні
    30 000 000–60 000 000, інакше `1,2,3,4,5,6,7`. Залишок від ділення суми на
    11; якщо він 10 — рахунок повторюють із вагами, збільшеними на 2
    (`9,3,4,5,6,7,8` або `3,4,5,6,7,8,9`); якщо й тоді 10 — контрольна цифра 0.
    Перевірено на реальних публічних кодах з обох діапазонів (див. тести).
    """
    if not re.fullmatch(r"\d{8}", code):
        return False
    digits = [int(c) for c in code]
    first, second = ((7, 1, 2, 3, 4, 5, 6), (9, 3, 4, 5, 6, 7, 8)) if 30_000_000 <= int(code) <= 60_000_000 \
        else ((1, 2, 3, 4, 5, 6, 7), (3, 4, 5, 6, 7, 8, 9))
    check = sum(d * w for d, w in zip(digits[:7], first)) % 11
    if check == 10:
        check = sum(d * w for d, w in zip(digits[:7], second)) % 11
        if check == 10:
            check = 0
    return check == digits[7]


def rnokpp_valid(code: str) -> bool:
    """РНОКПП: 10 цифр, ваги перших дев'яти `-1,5,7,9,4,6,10,5,7`; `(сума mod 11) mod 10` = остання цифра."""
    if not re.fullmatch(r"\d{10}", code):
        return False
    digits = [int(c) for c in code]
    weights = (-1, 5, 7, 9, 4, 6, 10, 5, 7)
    return (sum(d * w for d, w in zip(digits[:9], weights)) % 11) % 10 == digits[9]


def code_valid(code: str) -> tuple[bool, str]:
    """Код контрагента: ЄДРПОУ (8 цифр) або РНОКПП (10 цифр) з контрольним розрядом."""
    if not code.isdigit():
        return False, "код має складатися лише з цифр"
    if len(code) == 8:
        return (True, "") if edrpou_valid(code) else (False, "контрольний розряд ЄДРПОУ не сходиться")
    if len(code) == 10:
        return (True, "") if rnokpp_valid(code) else (False, "контрольний розряд РНОКПП не сходиться")
    return False, f"код має 8 (ЄДРПОУ) або 10 (РНОКПП) цифр, а тут {len(code)}"


# ---------------------------------------------------------- нормалізація документа

def _normalize(raw: dict, issues: list[Issue]) -> dict:
    doc: dict = {}
    doc["doc_type"] = normalize_doc_type(raw.get("doc_type"))
    for name in ("invoice_number", "supplier_name", "buyer_name"):
        doc[name] = raw.get(name)

    for name in ("invoice_date", "due_date"):
        value = raw.get(name)
        if value is None:
            doc[name] = None
            continue
        try:
            doc[name] = parse_date(value).isoformat()
        except ValueError as exc:
            doc[name] = value
            issues.append(Issue(name, "date_valid", f"дату не вдалося розібрати: {exc}", "error"))

    for name in ("supplier_code", "buyer_code"):
        value = raw.get(name)
        doc[name] = None if value is None else normalize_code(value)
    iban = raw.get("supplier_iban")
    doc["supplier_iban"] = None if iban is None else normalize_iban(iban)

    for name in ("subtotal_without_vat", "vat_amount", "total_amount"):
        value = raw.get(name)
        if value is None:
            doc[name] = None
            continue
        try:
            doc[name] = money(parse_amount(value))
        except ValueError as exc:
            doc[name] = value
            issues.append(Issue(name, "amount_format", f"суму не вдалося розібрати: {exc}", "error"))

    doc["items"] = []
    for i, item in enumerate(raw.get("items") or []):
        row = {"name": item.get("name"), "unit": item.get("unit")}
        for name in ("quantity", "price", "total"):
            value = item.get(name)
            if value is None:
                row[name] = None
                continue
            try:
                parsed = parse_amount(value)
                row[name] = quantity(parsed) if name == "quantity" else money(parsed)
            except ValueError as exc:
                row[name] = value
                issues.append(Issue(f"items.{i}.{name}", "amount_format",
                                    f"значення в рядку {i + 1} не вдалося розібрати: {exc}", "error"))
        doc["items"].append(row)
    doc["unreadable_fields"] = list(raw.get("unreadable_fields") or [])
    return doc


def normalize(raw: dict) -> dict:
    """Лише нормалізація (без перевірок): див. `analyze`."""
    return _normalize(raw, [])


# ------------------------------------------------------------------- правила

def _is_dec(value) -> bool:
    return isinstance(value, Decimal)


def _present(doc: dict, name: str) -> bool:
    value = doc.get(name)
    return bool(value) if name == "items" else value is not None


def missing_critical(doc: dict) -> list[str]:
    """Критичні поля, яких немає."""
    return [name for name in CRITICAL_FIELDS if not _present(doc, name)]


def analyze(raw: dict, today: date | None = None, company: dict | None = None,
            suppliers: list[dict] | None = None) -> Analysis:
    """Нормалізувати документ і застосувати всі правила.

    `raw` — результат `schema.validate`. `today` — «сьогодні» для перевірки
    дати рахунку (за замовчуванням системна дата; `eval/` задає фіксовану для
    відтворюваності). `company`, `suppliers` — довідники (за замовчуванням з
    `reference/`). Порожній перелік проблем означає, що правила нічого не
    знайшли, — а не що документ прочитано правильно.
    """
    if company is None or suppliers is None:
        ref_company, ref_suppliers = load_reference()
        company = company or ref_company
        suppliers = suppliers if suppliers is not None else ref_suppliers
    today = today or date.today()
    issues: list[Issue] = []
    doc = _normalize(raw, issues)

    def add(field_: str, rule: str, message: str, severity: str = "error") -> None:
        issues.append(Issue(field_, rule, message, severity))

    # 1. тип документа
    if doc["doc_type"] is None:
        add("doc_type", "document_type", "не вдалося визначити тип документа")
    elif doc["doc_type"] != DOC_INVOICE:
        add("doc_type", "document_type",
            f"це не рахунок на оплату, а «{doc['doc_type']}»: документ не для оплати й не має потрапити в реєстр платежів")

    # 2. обовʼязкові поля
    missing = missing_critical(doc)
    for name in missing:
        add(name, "missing_required", "обовʼязкового поля немає на знімку або воно не прочитане")

    # 3. IBAN
    iban = doc["supplier_iban"]
    iban_ok = False
    if iban:
        if not iban_format_ok(iban):
            add("supplier_iban", "iban_format",
                f"IBAN має бути «UA» і 27 цифр (29 символів), а тут {len(iban)} символів")
        elif not iban_checksum_ok(iban):
            add("supplier_iban", "iban_checksum", "контрольне число IBAN (mod 97) не сходиться: схоже на помилку читання чи друку")
        else:
            iban_ok = True

    # 4. коди
    for name in ("supplier_code", "buyer_code"):
        code = doc[name]
        if code:
            ok, why = code_valid(code)
            if not ok:
                add(name, "code_checksum", f"некоректний код: {why}")

    # 5. дати
    inv = due = None
    if doc["invoice_date"] and not any(i.field == "invoice_date" for i in issues):
        inv = date.fromisoformat(doc["invoice_date"])
        if inv > today:
            add("invoice_date", "date_future", f"дата рахунку {inv.isoformat()} у майбутньому (сьогодні {today.isoformat()})")
    if doc["due_date"] and not any(i.field == "due_date" for i in issues):
        due = date.fromisoformat(doc["due_date"])
    if inv and due and due < inv:
        add("due_date", "date_order", f"строк дії {due.isoformat()} раніше за дату рахунку {inv.isoformat()}")

    # 6. довідники: покупець
    if doc["buyer_code"] and doc["buyer_code"] != company["code"]:
        add("buyer_code", "buyer", f"рахунок виставлено не нам: код покупця {doc['buyer_code']}, а наш — {company['code']}")
        buyer_code_ok = False
    else:
        buyer_code_ok = bool(doc["buyer_code"])
    if doc["buyer_name"] and norm_name(doc["buyer_name"]) != norm_name(company["name"]):
        add("buyer_name", "buyer",
            f"назва покупця «{doc['buyer_name']}» не збігається з нашою «{company['name']}»",
            "warning" if buyer_code_ok else "error")

    # 6b. довідники: постачальник
    supplier = None
    if doc["supplier_code"]:
        supplier = next((s for s in suppliers if s["code"] == doc["supplier_code"]), None)
        if supplier is None:
            add("supplier_code", "supplier_registry",
                "постачальника з таким кодом немає в довіднику: невідомий контрагент або помилка читання коду")
    if supplier is not None:
        if iban and iban != supplier["iban"]:
            add("supplier_iban", "iban_registry",
                "IBAN не збігається з довідником для цього постачальника: зміна реквізитів — "
                "ознака шахрайства, потрібне підтвердження за відомим телефоном")
        if doc["supplier_name"] and norm_name(doc["supplier_name"]) != norm_name(supplier["name"]):
            add("supplier_name", "supplier_registry",
                f"назва «{doc['supplier_name']}» відрізняється від довідникової «{supplier['name']}» (код і IBAN — основні ознаки)",
                "warning")

    # 7. арифметика
    _check_arithmetic(doc, supplier, add)

    # 8. прочитані з сумнівом
    flagged = {i.field for i in issues if i.rule == "missing_required"}
    for name in doc["unreadable_fields"]:
        if name not in flagged:
            add(name, "unreadable",
                "модель повідомила, що поле є на знімку, але прочитати його не вдалося: значення ненадійне")
    return Analysis(document=doc, issues=issues)


def _check_arithmetic(doc: dict, supplier: dict | None, add) -> None:
    line_totals: list[Decimal] = []
    all_lines_ok = bool(doc["items"])
    for i, row in enumerate(doc["items"]):
        for name in ("quantity", "price", "total"):
            if row[name] is None:
                add(f"items.{i}.{name}", "item_incomplete", f"у рядку {i + 1} не прочитано «{name}»: рядок не можна перевірити")
                all_lines_ok = False
        for name in ("name", "unit"):
            if row[name] is None:
                add(f"items.{i}.{name}", "item_incomplete", f"у рядку {i + 1} не прочитано «{name}»", "warning")
        if _is_dec(row["total"]):
            line_totals.append(row["total"])
        else:
            all_lines_ok = False
        if all(_is_dec(row[n]) for n in ("quantity", "price", "total")):
            expected = row["quantity"] * row["price"]
            if abs(expected - row["total"]) > TOLERANCE:
                add(f"items.{i}.total", "arithmetic_line",
                    f"рядок {i + 1}: {row['quantity']} × {row['price']} = {money(expected)}, а надруковано {row['total']}")

    sub, vat, total = doc["subtotal_without_vat"], doc["vat_amount"], doc["total_amount"]
    for name, value in (("subtotal_without_vat", sub), ("vat_amount", vat)):
        if value is None:
            add(name, "missing_totals", "підсумок відсутній або не прочитаний: ланцюжок сум неможливо перевірити до кінця",
                "warning" if total is None else "error")

    if _is_dec(sub) and all_lines_ok and len(line_totals) == len(doc["items"]):
        if abs(sum(line_totals, Decimal(0)) - sub) > TOLERANCE:
            add("subtotal_without_vat", "arithmetic_subtotal",
                f"сума рядків {money(sum(line_totals, Decimal(0)))} не дорівнює «разом без ПДВ» {sub}")

    if _is_dec(sub) and _is_dec(vat):
        expected_vat = (sub * VAT_RATE).quantize(CENT, ROUND_HALF_UP)
        near_rate = abs(vat - expected_vat) <= TOLERANCE
        is_zero = abs(vat) <= TOLERANCE
        if supplier is not None and supplier.get("vat_payer"):
            if not near_rate:
                add("vat_amount", "arithmetic_vat",
                    f"ПДВ {vat} не дорівнює 20% від {sub} (очікувалось {expected_vat}); постачальник — платник ПДВ")
        elif supplier is not None:
            if not is_zero:
                add("vat_amount", "arithmetic_vat", f"ПДВ {vat}, а постачальник у довіднику — неплатник ПДВ (має бути 0)")
        elif not (near_rate or is_zero):
            add("vat_amount", "arithmetic_vat", f"ПДВ {vat} не дорівнює ні 20% від {sub} ({expected_vat}), ні нулю")

    if _is_dec(sub) and _is_dec(vat) and _is_dec(total):
        if abs(sub + vat - total) > TOLERANCE:
            add("total_amount", "arithmetic_total", f"{sub} + {vat} = {money(sub + vat)}, а «усього до сплати» {total}")


def check(document: dict, today: date | None = None) -> list[Issue]:
    """Застосувати правила до вилученого документа (див. `analyze`)."""
    return analyze(document, today=today).issues
