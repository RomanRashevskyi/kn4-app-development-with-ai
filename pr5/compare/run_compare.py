"""Порівняння семантичного пошуку з BM25 на наборі запитів із відомими
відповідями.

Запуск із папки pr5:
    py compare/run_compare.py
    py compare/run_compare.py --skip-experiments
    py compare/run_compare.py --experiments prefixes,chunk,stem --top-k 5

Що робить:
  1. Будує індекс у памʼяті з поточних параметрів `.env` (диск не чіпає).
  2. Проганяє `queries.json` обома способами; для кожного запиту фіксує
     позицію очікуваного документа в повному ранжуванні, оцінку топ-1,
     оцінку очікуваного документа, що стоїть вище, час.
  3. Рахує hit@1 / hit@3, перевіряє запобіжники (клієнтський режим не
     має показувати персонал/архів), підбирає поріг схожості.
  4. Проводить контрольовані експерименти — міняється ОДИН параметр:
     префікси query:/passage:, розмір фрагмента, зведення слів до основи.
  5. Пише `compare/REPORT.md` і `compare/results.json`.
"""

import argparse
import json
import statistics
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import documents, embeddings, index, keyword  # noqa: E402

HERE = Path(__file__).parent
STEM_EXPERIMENT_LEN = 6
CHUNK_SIZES = (300, 1200)


# ------------------------------------------------------------ варіанти

@contextmanager
def use_prefixes(flag: bool):
    old = embeddings.USE_PREFIXES
    embeddings.USE_PREFIXES = flag
    try:
        yield
    finally:
        embeddings.USE_PREFIXES = old


class Variant:
    """Один повний набір: фрагменти + вектори + індекс за словами."""

    def __init__(self, name, *, chunk_size=None, overlap=None, prefixes=None, stem_len=None,
                 reuse: "Variant | None" = None):
        self.name = name
        self.prefixes = embeddings.USE_PREFIXES if prefixes is None else prefixes
        self.chunk_size = documents.CHUNK_SIZE if chunk_size is None else chunk_size
        self.stem_len = keyword.STEM_LEN if stem_len is None else stem_len
        if reuse is not None:          # змінюємо лише індекс за словами
            self.chunks, self.index = reuse.chunks, reuse.index
        else:
            self.chunks = documents.load_chunks(chunk_size=chunk_size, overlap=overlap)
            with use_prefixes(self.prefixes):
                vectors = embeddings.embed_passages([c.embed_text for c in self.chunks])
            self.index = index.build(self.chunks, vectors, embeddings.MODEL_NAME)
        self.kw = keyword.build(self.chunks, stem_len=self.stem_len)


_qcache: dict = {}


def encode_query(text: str, prefixes: bool):
    key = (text, prefixes)
    if key not in _qcache:
        with use_prefixes(prefixes):
            t0 = time.perf_counter()
            vec = embeddings.embed_query(text)
            _qcache[key] = (vec, time.perf_counter() - t0)
    return _qcache[key]


# ---------------------------------------------------------- прогін

def load_queries(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for q in data["запити"]:
        exp = q.get("очікуваний_документ") or []
        exp = [exp] if isinstance(exp, str) else list(exp)
        out.append({"kind": q["вид"], "query": q["запит"], "expected": [e for e in exp if e],
                    "filter": q.get("фільтр") or {}, "checks": q.get("перевіряє", "")})
    return out


def _pack(hits, expected, elapsed):
    rows = [{"source": h.chunk.source, "heading": h.chunk.metadata.get("heading", ""),
             "score": h.score, "audience": h.chunk.metadata.get("audience", ""),
             "status": h.chunk.metadata.get("status", "")} for h in hits]
    rank = next((i for i, r in enumerate(rows, 1) if r["source"] in expected), None) if expected else None
    return {
        "rank": rank,
        "top1_score": rows[0]["score"] if rows else None,
        "top1_source": rows[0]["source"] if rows else None,
        "expected_score": rows[rank - 1]["score"] if rank else None,
        "above": [f'{r["source"]} › {r["heading"]}' for r in rows[:(rank - 1 if rank else 3)]][:3],
        "top": rows[:5],
        "time": elapsed,
    }


def evaluate(v: Variant, queries: list[dict], client_mode: bool = False) -> list[dict]:
    """Прогнати набір. Сирий режим — без запобіжників, лише власний фільтр
    запиту; клієнтський — із запобіжниками (audience/status із фільтра
    запиту ігноруються)."""
    results = []
    n = len(v.index)
    for q in queries:
        flt = dict(q["filter"])
        if client_mode:
            flt.pop("audience", None)
            flt.pop("status", None)
        else:
            flt.setdefault("audience", "*")
            flt.setdefault("status", "*")
        vec, t_enc = encode_query(q["query"], v.prefixes)
        t0 = time.perf_counter()
        s_hits = index.search(v.index, vec, top_k=n, filters=flt, threshold=None,
                              apply_defaults=client_mode)
        t_sem = t_enc + (time.perf_counter() - t0)
        t0 = time.perf_counter()
        k_hits = keyword.search(v.kw, q["query"], top_k=n, filters=flt, apply_defaults=client_mode)
        t_kw = time.perf_counter() - t0
        s = _pack(s_hits, q["expected"], t_sem)
        s["encode_time"] = t_enc
        results.append({**q, "sem": s, "kw": _pack(k_hits, q["expected"], t_kw)})
    return results


def hit_rates(results: list[dict], method: str) -> dict:
    scored = [r for r in results if r["expected"]]
    total = len(scored)
    h1 = sum(1 for r in scored if r[method]["rank"] == 1)
    h3 = sum(1 for r in scored if r[method]["rank"] is not None and r[method]["rank"] <= 3)
    return {"total": total, "hit1": h1, "hit3": h3}


def leaks(results: list[dict], method: str, k: int) -> list[str]:
    bad = []
    for r in results:
        for row in r[method]["top"][:k]:
            if row["audience"] != "клієнти" or row["status"] != "чинний":
                bad.append(f'{r["query"]} → {row["source"]}')
    return bad


# ----------------------------------------------------------- поріг

def threshold_analysis(main: list[dict], client: list[dict]) -> dict:
    pos = [(r["query"], r["sem"]["expected_score"]) for r in main
           if r["expected"] and r["sem"]["expected_score"] is not None]
    neg = [(r["query"], r["sem"]["top1_score"]) for r in client
           if not r["expected"] and r["sem"]["top1_score"] is not None]
    if not pos or not neg:
        return {"pos": pos, "neg": neg, "rows": [], "best": None}
    allv = [s for _, s in pos + neg]
    lo, hi = int(min(allv) * 100) - 1, int(max(allv) * 100) + 2
    grid = [x / 100 for x in range(lo, hi + 1)]
    rows = []
    for t in grid:
        kept = sum(1 for _, s in pos if s >= t)
        rej = sum(1 for _, s in neg if s < t)
        rows.append({"t": t, "kept": kept, "rejected": rej, "obj": kept / len(pos) + rej / len(neg)})
    best = max(r["obj"] for r in rows)
    run, runs = [], []
    for r in rows:
        if abs(r["obj"] - best) < 1e-9:
            run.append(r["t"])
        elif run:
            runs.append(run); run = []
    if run:
        runs.append(run)
    longest = max(runs, key=len)
    rec = round((longest[0] + longest[-1]) / 2, 3)
    return {"pos": pos, "neg": neg, "rows": rows, "best": rec, "plateau": (longest[0], longest[-1]),
            "n_pos": len(pos), "n_neg": len(neg)}


# --------------------------------------------------------- звіт

def esc(x) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt_rank(r, expected):
    if not expected:
        return "—"
    return str(r) if r is not None else "немає"


def fmt_score(x):
    return "—" if x is None else f"{x:.3f}"


def ms(x):
    return f"{x * 1000:.0f}"


def rates_line(res, m):
    h = hit_rates(res, m)
    return f'{h["hit1"]}/{h["total"]}', f'{h["hit3"]}/{h["total"]}'


def build_report(ctx: dict) -> str:
    base, client, th = ctx["base"], ctx["client"], ctx["threshold"]
    top_k = ctx["top_k"]
    L: list[str] = []
    A = L.append
    A("# Звіт: семантичний пошук проти пошуку за ключовими словами\n")
    A(f"Згенеровано `compare/run_compare.py` {ctx['when']}. Усі числа нижче — з цього прогону; "
      "перегенерувати: `py compare/run_compare.py`.\n")
    A(f"- Модель: `{embeddings.MODEL_NAME}`, префікси query:/passage: — {'так' if ctx['prefixes'] else 'ні'}")
    A(f"- Фрагментів: {ctx['n_chunks']}; CHUNK_SIZE={documents.CHUNK_SIZE}, "
      f"CHUNK_OVERLAP={documents.CHUNK_OVERLAP}, CHUNK_MAX={documents.CHUNK_MAX}")
    A(f"- Запитів: {len(base)} ({sum(1 for r in base if r['expected'])} із відповіддю, "
      f"{sum(1 for r in base if not r['expected'])} поза колекцією); top-k для hit@k і «що вище»: {top_k} / 3")
    A("- Умови основного прогону: без порога; запобіжники (клієнти/чинні) вимкнено, діє лише власний "
      "фільтр запиту; позиція — у повному ранжуванні, а не лише в top-k")
    A("- Час семантичного пошуку **включає кодування запиту**; BM25 — лише пошук\n")

    A("## 1. Зведення\n")
    rows = []
    for m, name in (("sem", "семантичний"), ("kw", "BM25")):
        h1, h3 = rates_line(base, m)
        t = statistics.mean(r[m]["time"] for r in base)
        extra = f" (з них кодування запиту {ms(statistics.mean(r['sem']['encode_time'] for r in base))} мс)" if m == "sem" else ""
        rows.append([name, h1, h3, f"{ms(t)} мс{extra}"])
    scored = [r for r in base if r["expected"]]
    either1 = sum(1 for r in scored if 1 in (r["sem"]["rank"], r["kw"]["rank"]))
    either3 = sum(1 for r in scored if any(x is not None and x <= 3 for x in (r["sem"]["rank"], r["kw"]["rank"])))
    rows.append(["хоча б один із двох", f"{either1}/{len(scored)}", f"{either3}/{len(scored)}", "—"])
    A(table(["Спосіб", "hit@1", "hit@3", "середній час запиту"], rows))
    A("\nПри 13 запитах різниця в один запит — це шум, а не закономірність; дивіться на види запитів нижче.\n")

    A("## 2. По запитах\n")
    rows = []
    for i, r in enumerate(base, 1):
        e = ", ".join(r["expected"]) or "—"
        f = ", ".join(f"{k}={v}" for k, v in r["filter"].items()) or "—"
        s, k = r["sem"], r["kw"]
        rows.append([i, r["kind"], r["query"], e, f,
                     fmt_rank(s["rank"], r["expected"]), fmt_score(s["top1_score"]), fmt_score(s["expected_score"]),
                     fmt_rank(k["rank"], r["expected"]), fmt_score(k["top1_score"]), fmt_score(k["expected_score"])])
    A(table(["№", "вид", "запит", "очікуваний документ", "фільтр",
             "сем. позиція", "сем. топ-1", "сем. очік.", "BM25 позиція", "BM25 топ-1", "BM25 очік."], rows))
    A("\n«позиція» — місце першого фрагмента очікуваного документа (немає — не знайдено взагалі: "
      "для BM25 це нуль збігів слів). Оцінки двох способів у різних одиницях і між собою не порівнюються.\n")

    A("### Що стоїть вище за очікуваний документ (або на першому місці, якщо його не знайдено)\n")
    rows = []
    for i, r in enumerate(base, 1):
        if not r["expected"]:
            continue
        for m, name in (("sem", "сем."), ("kw", "BM25")):
            if r[m]["rank"] != 1:
                rows.append([i, name, r["query"], "; ".join(r[m]["above"]) or "нічого не знайдено"])
    A(table(["№", "спосіб", "запит", "вище"], rows) if rows else "Усі запити з відповіддю знайдено на першому місці обома способами.")
    A("")

    A("## 3. Хто на яких запитах виграє\n")
    sem_only = [r for r in scored if (r["sem"]["rank"] or 99) < (r["kw"]["rank"] or 99)]
    kw_only = [r for r in scored if (r["kw"]["rank"] or 99) < (r["sem"]["rank"] or 99)]
    tie = len(scored) - len(sem_only) - len(kw_only)
    lab = lambda rs, m, o: "; ".join(f'«{r["query"][:50]}» ({r["kind"]}: {fmt_rank(r[m]["rank"], True)} проти {fmt_rank(r[o]["rank"], True)})' for r in rs)
    A(f"- Семантичний краще (вища позиція) на {len(sem_only)} запитах: {lab(sem_only, 'sem', 'kw') or '—'}")
    A(f"- BM25 краще на {len(kw_only)} запитах: {lab(kw_only, 'kw', 'sem') or '—'}")
    A(f"- Однакова позиція: {tie}")
    both_fail = [r for r in scored if (r["sem"]["rank"] or 99) > 3 and (r["kw"]["rank"] or 99) > 3]
    A(f"- Обидва поза top-3: {'; '.join(f'«{r['query'][:50]}» ({r['kind']})' for r in both_fail) or 'таких немає'}\n")

    A("## 4. Запобіжники: чинне/архів і клієнти/персонал\n")
    A(f"Клієнтський режим (типові фільтри `audience=клієнти`, `status=чинний`; top-{top_k}):\n")
    rows = []
    for m, name in (("sem", "семантичний"), ("kw", "BM25")):
        lk = leaks(client, m, top_k)
        rows.append([name, len(lk), "; ".join(lk[:3]) or "—"])
    A(table(["спосіб", "витоків персонал/архів", "приклади"], rows))
    A("")
    raw_mix = []
    for i, r in enumerate(base, 1):
        for m, name in (("sem", "сем."), ("kw", "BM25")):
            odd = [f'{x["source"]} ({x["audience"]}/{x["status"]})' for x in r[m]["top"][:3]
                   if x["audience"] != "клієнти" or x["status"] != "чинний"]
            if odd:
                raw_mix.append([i, name, r["query"], "; ".join(odd)])
    A("Без запобіжників (основний прогін) у top-3 потрапляють внутрішні чи архівні документи:\n")
    A(table(["№", "спосіб", "запит", "що потрапило"], raw_mix) if raw_mix else "У top-3 основного прогону таких документів немає.")
    A("")
    c_rows = []
    for i, (rb, rc) in enumerate(zip(base, client), 1):
        if rb["expected"] and (rb["sem"]["rank"], rb["kw"]["rank"]) != (rc["sem"]["rank"], rc["kw"]["rank"]):
            c_rows.append([i, rb["query"], f'{fmt_rank(rb["sem"]["rank"], True)} → {fmt_rank(rc["sem"]["rank"], True)}',
                           f'{fmt_rank(rb["kw"]["rank"], True)} → {fmt_rank(rc["kw"]["rank"], True)}'])
    A("Позиція очікуваного документа: основний прогін → клієнтський режим (лише там, де змінилась):\n")
    A(table(["№", "запит", "сем.", "BM25"], c_rows) if c_rows else "Запобіжники не змінили позицій очікуваних документів.")
    A("\nЗапит про внутрішні ліміти в клієнтському режимі не знаходить внутрішній документ — так і задумано: "
      "щоб його побачити, аудиторію треба вибрати явно.\n")

    A("## 5. Поріг схожості\n")
    A("Позитивні — оцінка першого фрагмента очікуваного документа (основний прогін); "
      "негативні — оцінка топ-1 для запитів поза колекцією (клієнтський режим).\n")
    if th["best"] is None:
        A("Недостатньо даних: потрібні і запити з відповіддю, і запити поза колекцією.")
    else:
        A(table(["тип", "запит", "оцінка"],
                [["відповідь є", q, f"{s:.3f}"] for q, s in sorted(th["pos"], key=lambda x: x[1])] +
                [["поза колекцією", q, f"{s:.3f}"] for q, s in sorted(th["neg"], key=lambda x: -x[1])]))
        A("\nЯк змінюється результат зі зростанням порога (показано лише рядки, де щось змінилось):\n")
        prev, rows = None, []
        for r in th["rows"]:
            key = (r["kept"], r["rejected"])
            if key != prev:
                rows.append([f'{r["t"]:.2f}', f'{r["kept"]}/{th["n_pos"]}', f'{r["rejected"]}/{th["n_neg"]}'])
                prev = key
        A(table(["поріг ≥", "правильних відповідей збережено", "запитів поза колекцією відсічено"], rows))
        rec = th["best"]
        cut = [q for q, s in th["pos"] if s < rec]
        passed = [q for q, s in th["neg"] if s >= rec]
        A(f"\n**Пропонований `SIMILARITY_THRESHOLD={rec:.3f}`** (середина діапазону {th['plateau'][0]:.2f}–{th['plateau'][1]:.2f}, "
          "де сума часток «збережено» і «відсічено» найбільша).")
        A(f"- Відсікає правильних відповідей: {len(cut)} із {th['n_pos']}" + (f" — {'; '.join('«'+c[:40]+'»' for c in cut)}" if cut else ""))
        A(f"- Пропускає запитів поза колекцією: {len(passed)} із {th['n_neg']}" + (f" — {'; '.join('«'+c[:40]+'»' for c in passed)}" if passed else ""))
        safe = int(min(s for _, s in th["pos"]) * 100) / 100
        n_rej = sum(1 for _, s in th["neg"] if s < safe)
        A(f"- Консервативний варіант — найбільший поріг, що не відсікає жодної правильної відповіді: "
          f"`{safe:.2f}`; він відсікає запитів поза колекцією {n_rej} із {th['n_neg']}.")
        A("- Вибірка мала (кілька запитів поза колекцією): число — орієнтир, а не істина; перевірте на ширшому наборі. "
          "Поріг стосується лише косинусної оцінки; для BM25 його немає (нуль збігів слів — і так порожня видача).\n")

    A("## 6. Контрольовані експерименти (змінюється один параметр)\n")
    if not ctx["experiments"]:
        A("Пропущено (`--skip-experiments`).\n")
    else:
        rows = []
        for ex in ctx["experiments"]:
            for m, nm in (("sem", "сем."), ("kw", "BM25")):
                a1, a3 = rates_line(ex["base_results"], m)
                b1, b3 = rates_line(ex["results"], m)
                rows.append([ex["title"], nm, f"{a1} → {b1}", f"{a3} → {b3}", ex["n_chunks"]])
        A(table(["зміна", "спосіб", "hit@1 було → стало", "hit@3 було → стало", "фрагментів"], rows))
        A("")
        for ex in ctx["experiments"]:
            A(f"**{ex['title']}.** {ex['what']}")
            changes = []
            for i, (a, b) in enumerate(zip(ex["base_results"], ex["results"]), 1):
                if not a["expected"]:
                    continue
                for m, nm in (("sem", "сем."), ("kw", "BM25")):
                    if a[m]["rank"] != b[m]["rank"]:
                        changes.append(f'{i}. «{a["query"][:45]}» {nm}: {fmt_rank(a[m]["rank"], True)} → {fmt_rank(b[m]["rank"], True)}')
            A("- Запити, де змінилась позиція: " + ("; ".join(changes) if changes else "жодного."))
            A("")

    A("## 7. Висновки (за цифрами цього прогону)\n")
    s1, s3 = rates_line(base, "sem"); k1, k3 = rates_line(base, "kw")
    A(f"1. hit@1 / hit@3: семантичний {s1} / {s3}, BM25 {k1} / {k3}; хоча б один із двох знаходить у top-3: {either3}/{len(scored)}.")
    if kw_only:
        A("2. BM25 виграє там, де потрібен буквальний збіг: " + "; ".join(sorted({r['kind'] for r in kw_only})) + ".")
    else:
        A("2. Запитів, де BM25 стоїть вище за семантичний, у цьому наборі немає.")
    if sem_only:
        A("3. Семантичний виграє на: " + "; ".join(sorted({r['kind'] for r in sem_only})) + ".")
    else:
        A("3. Запитів, де семантичний стоїть вище за BM25, у цьому наборі немає.")
    A("4. " + (f"Обидва способи програють на: {'; '.join(sorted({r['kind'] for r in both_fail}))}." if both_fail else "Немає запитів, де програють обидва."))
    if th["best"] is not None:
        A(f"5. Поріг {th['best']:.3f}: відсікає {len([1 for _, s in th['pos'] if s < th['best']])} правильних відповідей із {th['n_pos']} "
          f"і пропускає {len([1 for _, s in th['neg'] if s >= th['best']])} із {th['n_neg']} запитів поза колекцією.")
    lk_s, lk_k = len(leaks(client, 'sem', top_k)), len(leaks(client, 'kw', top_k))
    A(f"6. Запобіжники: у клієнтському режимі витоків внутрішнього/архівного — семантичний {lk_s}, BM25 {lk_k} (має бути 0).")
    if ctx["experiments"]:
        for j, ex in enumerate(ctx["experiments"]):
            m = ex["method"]
            a1, a3 = rates_line(ex["base_results"], m); b1, b3 = rates_line(ex["results"], m)
            A(f"{7 + j}. {ex['title']}: hit@1 {a1} → {b1}, hit@3 {a3} → {b3} ({'сем.' if m == 'sem' else 'BM25'}).")
    A("\nЯкщо множини невдач способів не перетинаються (рядок «хоча б один із двох» вищий за кожен окремо), "
      "гібридний пошук виправданий; для злиття двох видач із несумірними оцінками зручний Reciprocal Rank Fusion "
      "(сума 1/(k+позиція)), бо він працює з позиціями, а не з оцінками.")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------- головне

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default=str(HERE / "queries.json"))
    ap.add_argument("--top-k", type=int, default=index.DEFAULT_TOP_K)
    ap.add_argument("--experiments", default="prefixes,chunk,stem")
    ap.add_argument("--skip-experiments", action="store_true")
    ap.add_argument("--out", default=str(HERE / "REPORT.md"))
    args = ap.parse_args()

    qpath = Path(args.queries)
    if not qpath.exists():
        print(f"Немає {qpath}: скопіюйте compare/queries.example.json у queries.json.")
        return 1
    queries = load_queries(qpath)
    print(f"Запитів: {len(queries)}. Будую індекс у памʼяті ({embeddings.MODEL_NAME})…")
    t0 = time.perf_counter()
    try:
        base_v = Variant("базовий")
        encode_query("прогрів", base_v.prefixes)
    except RuntimeError as exc:
        print(f"Помилка моделі: {exc}")
        return 1
    print(f"  {len(base_v.chunks)} фрагментів, {time.perf_counter() - t0:.1f} с")

    base = evaluate(base_v, queries)
    client = evaluate(base_v, queries, client_mode=True)
    th = threshold_analysis(base, client)
    ctx = {"base": base, "client": client, "threshold": th, "top_k": args.top_k,
           "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "prefixes": base_v.prefixes,
           "n_chunks": len(base_v.chunks), "experiments": []}

    wanted = set() if args.skip_experiments else {x.strip() for x in args.experiments.split(",") if x.strip()}

    def add(title, what, method, variant):
        print(f"Експеримент: {title}")
        ctx["experiments"].append({"title": title, "what": what, "method": method,
                                   "base_results": base, "results": evaluate(variant, queries),
                                   "n_chunks": len(variant.chunks)})

    if "prefixes" in wanted:
        if base_v.prefixes:
            add("Без префіксів query:/passage:", "Єдина різниця: фрагменти й запити кодуються без префіксів; "
                "поділ, модель і BM25 ті самі.", "sem", Variant("без префіксів", prefixes=False))
        else:
            print("  пропущено: поточна модель не використовує префіксів")
    if "chunk" in wanted:
        for size in CHUNK_SIZES:
            add(f"CHUNK_SIZE {documents.CHUNK_SIZE} → {size}",
                f"Єдина різниця: цільовий розмір фрагмента {size} символів (перекриття й стеля ті самі).",
                "sem", Variant(f"chunk{size}", chunk_size=size))
    if "stem" in wanted:
        add(f"BM25 зі зведенням слів до {STEM_EXPERIMENT_LEN} літер",
            "Єдина різниця: слова в індексі й запиті усікаються до основи-префікса; семантичний пошук не змінюється.",
            "kw", Variant("stem", stem_len=STEM_EXPERIMENT_LEN, reuse=base_v))

    report = build_report(ctx)
    Path(args.out).write_text(report, encoding="utf-8")
    (HERE / "results.json").write_text(
        json.dumps({"base": base, "client": client, "threshold": {k: v for k, v in th.items() if k != "rows"}},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    h = {m: hit_rates(base, m) for m in ("sem", "kw")}
    print(f"\nhit@1/hit@3: семантичний {h['sem']['hit1']}/{h['sem']['hit3']} із {h['sem']['total']}, "
          f"BM25 {h['kw']['hit1']}/{h['kw']['hit3']}")
    if th["best"] is not None:
        print(f"Пропонований SIMILARITY_THRESHOLD={th['best']:.3f}")
    print(f"Звіт: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
