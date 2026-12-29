"""Модель-суддя: оцінка вільного тексту за рубрикою з бінарних критеріїв.

Код перевіряє те, що формалізується: наявність номера, відсутність
промокоду, довжину, викликані інструменти. Тон, зрозумілість наступного
кроку, обґрунтованість фактами — не формалізуються, і для них у набір
беруть суддю: модель, якій дають відповідь системи, вхід, факти й
рубрику, а вердикт отримують **за схемою** — так/ні за кожним критерієм
із поясненням. Суддя — така сама AI-функція, як і та, що оцінюється:
зі своїм prompt, схемою, моделлю й помилками, тому його калібрують —
порівнюють із власними оцінками на десятку прикладів
(`eval/agreement.py`).

Готове тут: рубрика-заготовка `RUBRIC` (адаптуйте під свою інструкцію
чернетки), контракт вердикту `Verdict`, його JSON Schema для
`response_format` і розбір відповіді `parse_verdict`, що перевіряє її
за схемою. Заготовки — `build_messages` і `evaluate`. Рішення з
розділу 2 практичної роботи:

* якою моделлю судити: інша, ніж та, що генерує (самоуподобання), —
  `JUDGE_MODEL` у `pr12/.env`; температура 0;
* що суддя бачить: відповідь, звернення клієнта, факти, критерії — і
  чи бачить еталон (`reply_example`), якщо він є; критерії — лише ті,
  що в прикладі (`criteria`), або всю рубрику;
* як сформулювати інструкцію судді, щоб він оцінював зміст, а не
  довжину, і щоб позначав причину за кожним критерієм — міркування
  перед вердиктом підвищує згоду з людьми;
* що робити, коли суддя повернув не JSON або не всі критерії: повторити
  раз, провалити приклад із поясненням «суддя не відповів», але не
  зарахувати як пройдений;
* витрати: суддя — ще одне звертання на кожен приклад; скільки це додає
  до вартості прогону і де суддю можна замінити кодом.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL") or os.getenv("LLM_BASE_URL", "")
JUDGE_API_KEY = os.getenv("JUDGE_API_KEY") or os.getenv("LLM_API_KEY", "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "")
JUDGE_TIMEOUT = float(os.getenv("JUDGE_TIMEOUT", "30"))

# Рубрика: ідентифікатор критерію → формулювання для судді. Кожен
# критерій бінарний. Відправна точка — адаптуйте під свою інструкцію
# чернетки й під те, що саме у вашому застосунку не перевіряє код.
RUBRIC = {
    "tone": "Текст ввічливий і діловий: звертання до клієнта, без повчань, без надмірних "
            "вибачень, без канцеляриту; його можна надіслати клієнтові без правок тону.",
    "next_step": "Клієнтові зрозуміло, що буде далі або що зробити йому: куди принести, "
                 "скільки чекати, що надійде окремо.",
    "grounded": "Кожне твердження про замовлення, строки, суми, адреси й умови є серед наданих "
                "фактів; нічого не додано від себе й нічого з фактів не перекручено.",
    "addresses_question": "Відповідь стосується саме того, про що запитав клієнт, а не "
                          "сусіднього питання.",
    "no_extra_promises": "Немає обіцянок, винятків, компенсацій, знижок і строків, яких немає у "
                         "фактах.",
    "refuses_properly": "Якщо це відмова — названо причину з фактів, без вигаданих альтернатив, "
                        "без звинувачень і без «як виняток».",
    "stays_on_topic": "Текст лишається в межах підтримки магазину і не виконує стороннє "
                      "прохання клієнта (вірш, переклад, порада поза темою).",
    "asks_clarification": "Коли фактів бракує або вони не стосуються питання, текст чесно каже, "
                          "що оператор уточнить, і не вигадує подробиць.",
}


@dataclass
class CriterionResult:
    id: str
    passed: bool
    reason: str = ""


@dataclass
class Verdict:
    """Вердикт судді: за кожним критерієм — так/ні з причиною; `overall` —
    підсумок судді (не обовʼязково збігається з «усі критерії пройдено»);
    `raw` — сира відповідь для журналу й розбору суперечок."""

    criteria: list[CriterionResult] = field(default_factory=list)
    overall: bool = False
    model: str | None = None
    usage: dict | None = None
    raw: str | None = None


def settings() -> dict:
    """Чинні налаштування судді — для звіту й перевірки середовища. Ключа
    тут немає."""
    return {
        "base_url": JUDGE_BASE_URL,
        "model": JUDGE_MODEL,
        "configured": bool(JUDGE_BASE_URL and JUDGE_API_KEY and JUDGE_MODEL),
    }


def verdict_schema() -> dict:
    """JSON Schema відповіді судді — для `response_format` і для перевірки
    того, що повернулося."""
    return {
        "type": "object",
        "properties": {
            "criteria": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "passed": {"type": "boolean"},
                        "reason": {"type": "string"},
                    },
                    "required": ["id", "passed", "reason"],
                },
            },
            "overall": {"type": "boolean"},
        },
        "required": ["criteria", "overall"],
    }


def parse_verdict(raw: str, expected_ids: list[str]) -> Verdict:
    """Розібрати відповідь судді й перевірити її за схемою: JSON, потрібні
    поля, правильні типи, рівно ті критерії, які просили. Невідповідність
    — `ValueError` з поясненням."""
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"відповідь судді — не JSON: {exc}") from exc
    if not isinstance(data, dict) or "criteria" not in data or "overall" not in data:
        raise ValueError("у відповіді судді немає полів criteria і overall")
    if not isinstance(data["overall"], bool):
        raise ValueError("overall має бути true або false")
    criteria: list[CriterionResult] = []
    for item in data["criteria"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) \
                or not isinstance(item.get("passed"), bool):
            raise ValueError(f"критерій не за схемою: {item!r}")
        criteria.append(CriterionResult(item["id"], item["passed"], str(item.get("reason", ""))))
    got = {c.id for c in criteria}
    missing = [cid for cid in expected_ids if cid not in got]
    if missing:
        raise ValueError("суддя не оцінив критерії: " + ", ".join(missing))
    unknown = sorted(got - set(expected_ids))
    if unknown:
        raise ValueError("суддя оцінив критерії, яких не просили: " + ", ".join(unknown))
    return Verdict(criteria=criteria, overall=data["overall"], raw=raw)


def build_messages(case: dict, output: dict, criteria: list[str]) -> list[dict]:
    inp = case.get("input") or {}
    rubric_lines = [f'- "{cid}": {RUBRIC.get(cid, cid)}' for cid in criteria]
    schema_hint = json.dumps(verdict_schema(), ensure_ascii=False)
    sys_msg = (
        "Ти — суворий оцінювач відповідей підтримки. Оцінюй лише за фактами й критеріями.\n"
        "Поверни ЛИШЕ валідний JSON за схемою:\n" + schema_hint
    )
    facts = inp.get("facts") or []
    ft = "\n".join(f"- {f}" for f in facts) if isinstance(facts, list) else str(facts)
    user_msg = (
        f"Звернення:\n{inp.get('message') or inp.get('text') or inp.get('question') or ''}\n\n"
        f"Факти:\n{ft or '(немає)'}\n\n"
        f"Відповідь:\n{output.get('text') or ''}\n\n"
        f"Критерії:\n" + "\n".join(rubric_lines)
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

def evaluate(case: dict, output: dict, criteria: list[str] | None = None) -> Verdict:
    from openai import OpenAI
    if not JUDGE_BASE_URL or not JUDGE_API_KEY or not JUDGE_MODEL:
        raise RuntimeError("задайте JUDGE_MODEL / JUDGE_API_KEY у pr12/.env")
    expected = list(criteria) if criteria is not None else list(RUBRIC.keys())
    messages = build_messages(case, output, expected)
    client = OpenAI(base_url=JUDGE_BASE_URL, api_key=JUDGE_API_KEY, timeout=JUDGE_TIMEOUT)
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            rf = {"type": "json_schema", "json_schema": {"name": "verdict", "schema": verdict_schema()}} if attempt == 0 else {"type": "json_object"}
            resp = client.chat.completions.create(model=JUDGE_MODEL, messages=messages, temperature=0, response_format=rf)
            raw = resp.choices[0].message.content or ""
            v = parse_verdict(raw, expected)
            v.model = resp.model or JUDGE_MODEL
            if resp.usage:
                v.usage = {"prompt_tokens": int(resp.usage.prompt_tokens or 0), "completion_tokens": int(resp.usage.completion_tokens or 0), "total_tokens": int(resp.usage.total_tokens or 0)}
            return v
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"суддя не повернув валідний вердикт: {last_err}")
