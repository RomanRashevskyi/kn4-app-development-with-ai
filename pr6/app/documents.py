"""Колекція документів: читання, метадані, поділ на фрагменти.

Це єдине місце, яке знає, як влаштовані файли в `docs/`: де в них
метадані, як розмічено текст, за якими межами його ділити. Решта
застосунку працює з готовими фрагментами (`Chunk`) і не читає файлів.

Розбір блоку метаданих реалізовано: це формат файлів, а не предмет
роботи. Поділ на фрагменти — заготовка: розмір, межі, перекриття і те,
що саме потрапляє в кожен фрагмент, — рішення з розділу 2 практичної
роботи.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Параметри поділу — у символах (для української це ≈ 3 символи на токен
# моделі, тож 1400 символів ≈ 470 токенів: у межах 512 токенів E5).
#
# CHUNK_SIZE    — цільовий розмір фрагмента: абзаци одного розділу
#                 пакуються, доки не перевищать його.
# CHUNK_OVERLAP — скільки символів попереднього абзацу повторюється на
#                 початку наступного фрагмента того ж розділу (лише для
#                 звичайних абзаців; таблиці й списки не дублюються).
# CHUNK_MAX     — жорстка стеля: таблиця чи список, що вміщуються в неї,
#                 лишаються цілими, навіть якщо довші за CHUNK_SIZE.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
CHUNK_MAX = int(os.getenv("CHUNK_MAX", "1400"))

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*?)\s*#*\s*$")
_LIST_ITEM_RE = re.compile(r"^\s{0,3}(?:[-*+]|\d+[.)])\s+")
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Chunk:
    """Фрагмент документа — одиниця індексування й пошуку.

    `text` — чистий текст фрагмента: те, що показується в результатах.
    `context` — «Назва документа | Розділ»; не показується як текст, але
    додається перед фрагментом, коли він перетворюється на вектор (див.
    `embed_text`).
    `source` — імʼя файлу, з якого взято фрагмент.
    `metadata` — поля документа (source, title, category, product,
    audience, date/updated, status) плюс heading, chunk_index,
    chunks_in_doc. Фільтри пошуку працюють саме з цим словником.
    """

    text: str
    source: str
    metadata: dict = field(default_factory=dict)
    context: str = ""

    @property
    def embed_text(self) -> str:
        """Текст, який бачить модель ембедінгів і пошук за словами."""
        return f"{self.context}\n{self.text}" if self.context else self.text


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Відокремити блок метаданих від тексту документа.

    Блок — рядки `ключ: значення` між двома рядками `---` на початку
    файлу. Повертає словник метаданих і решту тексту. Порожні значення
    (`product:` без нічого) стають порожнім рядком. Якщо блоку немає —
    порожній словник і текст як є.
    """
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    """Прочитати всі документи колекції.

    Повертає список трійок (імʼя файлу, метадані, текст) для кожного
    `*.md` у папці, крім `README.md` — він описує колекцію, а не є її
    частиною. Порядок — за іменем файлу, щоб індекс будувався однаково
    від запуску до запуску.
    """
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


# ---------------------------------------------------------------- поділ

def _blocks(lines: list[str]) -> list[tuple[str, str]]:
    """Розбити рядки розділу на неподільні блоки: (вид, текст).

    Види: `para` (абзац), `table` (суцільні рядки, що починаються з `|`),
    `list` (пункти списку разом із рядками-продовженнями). Порожній рядок
    завершує блок, окрім випадку, коли список триває наступним пунктом.
    Блок-вступ, що закінчується двокрапкою, склеюється з наступним
    блоком — «ось коди:» не має відриватися від самих кодів.
    """
    blocks: list[tuple[str, list[str]]] = []
    cur_kind: str | None = None
    cur: list[str] = []

    def flush() -> None:
        nonlocal cur_kind, cur
        if cur:
            blocks.append((cur_kind or "para", cur))
        cur_kind, cur = None, []

    for i, line in enumerate(lines):
        if not line.strip():
            if cur_kind == "list":
                nxt = next((l for l in lines[i + 1:] if l.strip()), "")
                if _LIST_ITEM_RE.match(nxt):
                    continue
            flush()
            continue
        if line.lstrip().startswith("|"):
            if cur_kind != "table":
                flush()
                cur_kind = "table"
            cur.append(line)
        elif _LIST_ITEM_RE.match(line):
            if cur_kind != "list":
                flush()
                cur_kind = "list"
            cur.append(line)
        elif cur_kind == "list" and line.startswith((" ", "\t")):
            cur.append(line)          # продовження пункту списку
        else:
            if cur_kind != "para":
                flush()
                cur_kind = "para"
            cur.append(line)
    flush()

    out: list[tuple[str, str]] = []
    for kind, ls in blocks:
        text = "\n".join(ls).strip()
        if out and out[-1][1].endswith(":") and out[-1][0] == "para":
            prev = out.pop()
            out.append((kind, prev[1] + "\n" + text))
        else:
            out.append((kind, text))
    return out


def _list_items(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        if _LIST_ITEM_RE.match(line) or not items:
            items.append(line)
        else:
            items[-1] += "\n" + line
    return items


def _split_oversize(kind: str, text: str, limit: int, overlap: int) -> list[str]:
    """Розрізати блок, що не вміщується в `limit`, по його природних швах.

    Таблиця — за рядками з повтором шапки в кожній частині; список — за
    пунктами; абзац — за реченнями (із перекриттям), а за потреби — за
    словами.
    """
    if len(text) <= limit:
        return [text]
    if kind == "table":
        rows = text.splitlines()
        head = rows[:2] if len(rows) > 2 and set(rows[1].replace("|", "").strip()) <= set("-: ") else rows[:1]
        body = rows[len(head):]
        parts, cur = [], list(head)
        for row in body:
            if len("\n".join(cur + [row])) > limit and len(cur) > len(head):
                parts.append("\n".join(cur))
                cur = list(head)
            cur.append(row)
        if len(cur) > len(head):
            parts.append("\n".join(cur))
        return parts or [text]
    if kind == "list":
        return _pack(_list_items(text), limit, "\n", 0)
    sentences = [s for s in _SENTENCE_RE.split(text) if s]
    pieces: list[str] = []
    for sent in sentences:
        if len(sent) <= limit:
            pieces.append(sent)
        else:                                   # речення довше за стелю
            words, cur = sent.split(), ""
            for w in words:
                if cur and len(cur) + 1 + len(w) > limit:
                    pieces.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
            if cur:
                pieces.append(cur)
    return _pack(pieces, limit, " ", overlap)


def _pack(units: list[str], size: int, joiner: str, overlap: int) -> list[str]:
    """Жадібно упакувати одиниці в частини не довші за `size`.

    Якщо `overlap` > 0, наступна частина починається з останньої одиниці
    попередньої, коли вона не довша за `overlap`.
    """
    parts: list[str] = []
    cur: list[str] = []
    for unit in units:
        candidate = joiner.join(cur + [unit])
        if cur and len(candidate) > size:
            parts.append(joiner.join(cur))
            tail = cur[-1]
            cur = [tail] if 0 < len(tail) <= overlap and len(tail) + len(joiner) + len(unit) <= size else []
        cur.append(unit)
    if cur:
        parts.append(joiner.join(cur))
    return parts


def _sections(body: str, doc_title: str) -> tuple[str, list[tuple[str, list[str]]]]:
    """Розбити текст на розділи за заголовками `##` / `###`.

    Повертає (заголовок першого рівня, [(заголовок розділу, рядки)]).
    Текст до першого `##` (вступна примітка, напр. «ця редакція діяла
    до…») не стає окремим фрагментом: він приєднується до першого розділу.
    """
    h1 = ""
    h2 = ""
    h3 = ""
    sections: list[tuple[str, list[str]]] = []
    cur_lines: list[str] = []
    cur_heading = ""
    started = False
    in_code = False

    def push() -> None:
        if cur_lines or started:
            sections.append((cur_heading, cur_lines[:]))

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING_RE.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            if level == 1:
                h1 = h1 or title
                continue
            if level == 2:
                push()
                h2, h3 = title, ""
            else:
                push()
                h3 = title
            cur_heading = f"{h2} / {h3}" if h3 else h2
            cur_lines = []
            started = True
            continue
        cur_lines.append(line)
    push()

    # вступ (рядки до першого заголовка) — до першого розділу
    if sections and not sections[0][0] and len(sections) > 1:
        intro = sections[0][1]
        if any(l.strip() for l in intro):
            sections[1] = (sections[1][0], intro + [""] + sections[1][1])
        sections = sections[1:]
    return h1 or doc_title, sections


def split(
    text: str,
    source: str,
    metadata: dict,
    chunk_size: int | None = None,
    overlap: int | None = None,
    chunk_max: int | None = None,
) -> list[Chunk]:
    """Поділити текст документа на фрагменти.

    Стратегія — за структурою, а не вікном фіксованої довжини:

    1. Межі — заголовки `##` / `###`: розділ про заряджання не змішується
       з розділом про скидання, тому вектор фрагмента «про одне».
    2. Усередині розділу текст ділиться на неподільні блоки: абзаци,
       таблиці, списки. Таблиця сервісних центрів і список кодів помилок
       не розриваються, якщо вміщуються в `chunk_max`; інакше їх ріжуть
       по рядках/пунктах (для таблиці шапка повторюється).
    3. Блоки пакуються у фрагменти до `chunk_size` символів; між
       сусідніми фрагментами одного розділу — перекриття до `overlap`
       символів (лише для абзаців).
    4. До тексту для ембедінгів додається контекст «Назва | Розділ»
       (`Chunk.context`), але `Chunk.text` лишається чистим фрагментом.

    Параметри за замовчуванням — з конфігурації (`.env`); аргументи
    потрібні для експериментів порівняння.
    """
    size = CHUNK_SIZE if chunk_size is None else chunk_size
    ovl = CHUNK_OVERLAP if overlap is None else overlap
    cmax = max(CHUNK_MAX if chunk_max is None else chunk_max, size)
    if size <= 0:
        raise ValueError("chunk_size має бути додатним")
    ovl = max(0, min(ovl, size - 1))

    title = metadata.get("title") or Path(source).stem
    _, sections = _sections(text, title)

    raw_chunks: list[tuple[str, str]] = []     # (heading, text)
    for heading, lines in sections:
        units: list[tuple[str, str]] = []      # (kind, text) — вже не довші за cmax
        for kind, block in _blocks(lines):
            if not block:
                continue
            for part in _split_oversize(kind, block, cmax, ovl):
                units.append((kind, part))
        # пакування: неподільні блоки (table/list) не склеюємо з абзацами
        # так, щоб вийти за size; абзаци мають перекриття
        cur: list[str] = []
        cur_len = 0
        last_para: str | None = None

        def emit() -> None:
            nonlocal cur, cur_len
            if cur:
                raw_chunks.append((heading, "\n\n".join(cur).strip()))
            cur, cur_len = [], 0

        for kind, block in units:
            add = len(block) + (2 if cur else 0)
            if cur and cur_len + add > size:
                emit()
                if kind == "para" and last_para and 0 < len(last_para) <= ovl \
                        and len(last_para) + 2 + len(block) <= size:
                    cur, cur_len = [last_para], len(last_para)
                    add = len(block) + 2
            cur.append(block)
            cur_len += add
            last_para = block if kind == "para" else None
        emit()

    raw_chunks = [(h, t) for h, t in raw_chunks if t]
    total = len(raw_chunks)
    chunks: list[Chunk] = []
    for i, (heading, body) in enumerate(raw_chunks):
        meta = dict(metadata)
        meta.setdefault("title", title)
        meta["source"] = source
        if "updated" in meta:
            meta["date"] = meta["updated"]
        meta["heading"] = heading
        meta["chunk_index"] = i
        meta["chunks_in_doc"] = total
        context = f"{meta['title']} | {heading}" if heading else meta["title"]
        chunks.append(Chunk(text=body, source=source, metadata=meta, context=context))
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR, **split_kwargs) -> list[Chunk]:
    """Прочитати колекцію й повернути всі її фрагменти."""
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata, **split_kwargs))
    return chunks
