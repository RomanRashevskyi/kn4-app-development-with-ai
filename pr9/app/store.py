"""Атомарне сховище стану звернень у RUNS_DIR (JSON-файл на звернення)."""

import json
import os
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from .state import Run, Step

load_dotenv()

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))


def _path(run_id: str) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return RUNS_DIR / f"{run_id}.json"


def _to_run(raw: dict) -> Run:
    steps = [Step(**s) for s in raw.get("steps", [])]
    data = {k: v for k, v in raw.items() if k != "steps"}
    return Run(**data, steps=steps)


def save(run: Run) -> None:
    target = _path(run.run_id)
    tmp = target.with_suffix(".json.tmp")
    payload = asdict(run)
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def load(run_id: str) -> Run | None:
    target = _path(run_id)
    if not target.exists():
        return None
    raw = json.loads(target.read_text(encoding="utf-8"))
    return _to_run(raw)


def list_runs(status: str | None = None) -> list[Run]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    runs: list[Run] = []
    for p in RUNS_DIR.glob("*.json"):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            r = _to_run(raw)
            if status is None or r.status == status:
                runs.append(r)
        except Exception:
            continue
    runs.sort(key=lambda r: r.updated_at or r.created_at or "", reverse=True)
    return runs
