"""Цикл помічника (ПР8): модель → виклики інструментів → результат → відповідь."""

import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from . import llm, tools

load_dotenv()

MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "3"))


@dataclass
class ToolTrace:
    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def _add_usage(total: dict, chunk: dict | None) -> None:
    if not chunk:
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] = total.get(key, 0) + int(chunk.get(key) or 0)


def answer(question: str, customer_id: str) -> Answer:
    """Відповісти клієнтові, за потреби викликаючи інструменти."""
    messages = llm.build_messages(question)
    tool_specs = tools.specs()
    ctx = tools.Context(customer_id=customer_id)

    traces: list[ToolTrace] = []
    total_model_s = 0.0
    total_tools_s = 0.0
    usage_sum = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    last_model: str | None = None

    for round_idx in range(1, MAX_ROUNDS + 1):
        res = llm.chat(messages, tool_specs, tool_choice="auto")
        total_model_s += float(res.get("elapsed") or 0.0)
        last_model = res.get("model") or last_model
        _add_usage(usage_sum, res.get("usage"))

        msg = res["message"]
        # Повертаємо повідомлення моделі таким, яким воно прийшло (зі службовими полями).
        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return Answer(
                text=msg.get("content") or "",
                calls=traces,
                rounds=round_idx,
                stopped="answer",
                model=last_model,
                elapsed={"model": round(total_model_s, 3), "tools": round(total_tools_s, 3)},
                usage=usage_sum,
            )

        for tc in tool_calls:
            tc_id = tc.get("id", "")
            fn = tc.get("function") or {}
            fn_name = fn.get("name", "")
            fn_args = fn.get("arguments", "{}")

            t0 = time.monotonic()
            tool_res = tools.call(fn_name, fn_args, ctx)
            dt = round(time.monotonic() - t0, 4)
            total_tools_s += dt

            traces.append(
                ToolTrace(
                    round=round_idx,
                    name=fn_name,
                    arguments=fn_args,
                    status=tool_res.status,
                    reason=tool_res.reason,
                    result=tool_res.content,
                    elapsed=dt,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": str(tool_res.content),
                }
            )

    # Якщо ліміт раундів вичерпано — робимо фінальний запит без інструментів.
    final = llm.chat(messages, tool_specs, tool_choice="none")
    total_model_s += float(final.get("elapsed") or 0.0)
    last_model = final.get("model") or last_model
    _add_usage(usage_sum, final.get("usage"))
    final_msg = final["message"]

    return Answer(
        text=final_msg.get("content") or "Не вдалося завершити відповідь за відведену кількість кроків.",
        calls=traces,
        rounds=MAX_ROUNDS,
        stopped="limit",
        model=last_model,
        elapsed={"model": round(total_model_s, 3), "tools": round(total_tools_s, 3)},
        usage=usage_sum,
    )
