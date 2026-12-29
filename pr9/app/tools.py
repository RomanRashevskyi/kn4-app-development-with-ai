"""Інструменти помічника (ПР8): схеми, перевірка викликів, фільтрація полів."""

import json
import re
from dataclasses import dataclass

from shop import service as shop


@dataclass
class Context:
    """Контекст сеансу — береться з веб-рівня, модель його не бачить."""

    customer_id: str


@dataclass
class ToolResult:
    """Підсумок одного виклику інструмента."""

    status: str  # "ok" | "rejected" | "error"
    content: dict | list | str | None = None
    reason: str | None = None
    arguments: dict | None = None


# Схеми інструментів (єдине джерело для моделі і для валідації аргументів).
_TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_orders",
            "description": "Повернути список усіх замовлень поточного клієнта (номер, статус, дата, сума). Викликати, коли клієнт питає про свої замовлення або не вказав номер.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Отримати деталі одного конкретного замовлення поточного клієнта за номером (позиції, статус, доставка, сума).",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Номер замовлення, наприклад '10412'.",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Пошук товарів у каталозі за назвою, описом або категорією. Повертає список з артикулом (sku), назвою, категорією та ціною.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Пошуковий запит (назва або ключове слово).",
                    },
                    "category": {
                        "type": "string",
                        "description": "Необов'язкова категорія товару.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product",
            "description": "Отримати картку товару за артикулом (sku): назва, ціна, характеристики, короткий опис.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {
                        "type": "string",
                        "description": "Артикул товару (SKU).",
                    }
                },
                "required": ["sku"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "Перевірити наявність товару на складі за артикулом (sku) та очікувану дату поставки, якщо немає.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {
                        "type": "string",
                        "description": "Артикул товару (SKU).",
                    }
                },
                "required": ["sku"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delivery_quote",
            "description": "Розрахувати вартість і строк доставки для списку товарів у вказане місто та спосіб доставки.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Місто доставки."},
                    "method": {
                        "type": "string",
                        "enum": ["nova_poshta", "courier", "pickup"],
                        "description": "Спосіб доставки: nova_poshta, courier або pickup.",
                    },
                    "items": {
                        "type": "array",
                        "description": "Список товарів для доставки.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sku": {"type": "string"},
                                "quantity": {"type": "integer", "minimum": 1, "maximum": 50},
                            },
                            "required": ["sku", "quantity"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["city", "method", "items"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_return",
            "description": "Оформити заявку на повернення товару із замовлення поточного клієнта.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Номер замовлення."},
                    "sku": {"type": "string", "description": "Артикул товару (SKU)."},
                    "reason": {
                        "type": "string",
                        "description": "Причина повернення (наприклад: 'не підійшов', 'дефект', 'пошкоджено').",
                    },
                    "quantity": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Кількість одиниць для повернення.",
                    },
                },
                "required": ["order_id", "sku", "reason"],
                "additionalProperties": False,
            },
        },
    },
]

_SPECS_BY_NAME = {s["function"]["name"]: s["function"]["parameters"] for s in _TOOL_SPECS}


def specs() -> list[dict]:
    """Повернути описи дозволених інструментів для API моделі."""
    return _TOOL_SPECS


def _norm_order_id(raw: str) -> str:
    return re.sub(r"[^0-9A-Za-z-]", "", str(raw).replace("№", "")).strip()


def _validate_args(schema: dict, args: dict) -> str | None:
    if not isinstance(args, dict):
        return "аргументи мають бути JSON-об'єктом"
    required = schema.get("required", [])
    for key in required:
        if key not in args:
            return f"відсутній обов'язковий параметр '{key}'"
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        extra = set(args.keys()) - set(props.keys())
        if extra:
            return f"недозволені параметри: {', '.join(sorted(extra))}"
    for key, val in args.items():
        if key not in props:
            continue
        p = props[key]
        t = p.get("type")
        if t == "string" and not isinstance(val, str):
            return f"параметр '{key}' має бути рядком"
        if t == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
            return f"параметр '{key}' має бути цілим числом"
        if t == "array" and not isinstance(val, list):
            return f"параметр '{key}' має бути списком"
        if "enum" in p and val not in p["enum"]:
            return f"параметр '{key}' має бути одним із {p['enum']}"
        if t == "integer":
            if "minimum" in p and val < p["minimum"]:
                return f"параметр '{key}' має бути >= {p['minimum']}"
            if "maximum" in p and val > p["maximum"]:
                return f"параметр '{key}' має бути <= {p['maximum']}"
    return None


def _filter_order(order: dict, *, detailed: bool = False) -> dict:
    """Віддавати моделі лише безпечні поля без службових приміток і оплати."""
    base = {
        "order_id": order.get("id") or order.get("order_id"),
        "status": order.get("status_label") or order.get("status"),
        "created_at": order.get("created_at"),
        "total": order.get("total"),
        "delivery_method": order.get("delivery_method"),
    }
    if detailed:
        base["items"] = [
            {
                "sku": it.get("sku"),
                "name": it.get("name"),
                "quantity": it.get("quantity"),
                "price": it.get("price"),
            }
            for it in order.get("items", [])
        ]
        if order.get("city"):
            base["city"] = order.get("city")
        if order.get("delivered_at"):
            base["delivered_at"] = order.get("delivered_at")
        if order.get("tracking_number"):
            base["tracking_number"] = order.get("tracking_number")
    return base


def _filter_product(p: dict, *, detailed: bool = False) -> dict:
    base = {
        "sku": p.get("sku"),
        "name": p.get("name"),
        "category": p.get("category"),
        "price": p.get("price"),
    }
    if detailed:
        desc = str(p.get("description") or "")
        base["description"] = desc[:600]
        if p.get("specs"):
            base["specs"] = p.get("specs")
        if p.get("warranty_months") is not None:
            base["warranty_months"] = p.get("warranty_months")
    return base


def call(name: str, raw_arguments: str, ctx: Context) -> ToolResult:
    """Перевірити й виконати виклик інструмента. Жоден виняток не виходить назовні."""
    # 1. Перевірка назви інструмента
    if name not in _SPECS_BY_NAME:
        return ToolResult(
            status="rejected",
            reason=f"невідомий або заборонений інструмент '{name}'",
            content={"error": "forbidden_tool", "message": f"Інструмент '{name}' недоступний."},
        )

    # 2. Розбір JSON
    try:
        args = json.loads(raw_arguments) if raw_arguments else {}
    except ValueError:
        return ToolResult(
            status="rejected",
            reason="аргументи не є валідним JSON",
            content={"error": "invalid_json", "message": "Некоректний формат аргументів (очікувався JSON)."},
        )

    # 3. Перевірка за схемою
    err = _validate_args(_SPECS_BY_NAME[name], args)
    if err:
        return ToolResult(
            status="rejected",
            reason=err,
            arguments=args if isinstance(args, dict) else None,
            content={"error": "invalid_arguments", "message": err},
        )

    # 4. Виконання з перевіркою власника даних (ctx.customer_id)
    try:
        if name == "list_orders":
            orders = shop.list_orders(ctx.customer_id)
            return ToolResult(
                status="ok",
                arguments=args,
                content=[_filter_order(o, detailed=False) for o in orders],
            )

        if name == "get_order":
            order_id = _norm_order_id(args["order_id"])
            order = shop.get_order(order_id)
            if order.get("customer_id") != ctx.customer_id:
                return ToolResult(
                    status="rejected",
                    reason="спроба доступу до чужого замовлення",
                    arguments=args,
                    content={"error": "not_found", "message": f"Замовлення {order_id} не знайдено серед ваших."},
                )
            return ToolResult(status="ok", arguments=args, content=_filter_order(order, detailed=True))

        if name == "search_products":
            items = shop.search_products(query=args["query"], category=args.get("category"))
            trimmed = items[:10]
            return ToolResult(
                status="ok",
                arguments=args,
                content={
                    "items": [_filter_product(p, detailed=False) for p in trimmed],
                    "truncated": len(items) > len(trimmed),
                },
            )

        if name == "get_product":
            product = shop.get_product(args["sku"].strip())
            return ToolResult(status="ok", arguments=args, content=_filter_product(product, detailed=True))

        if name == "get_stock":
            stock = shop.get_stock(args["sku"].strip())
            return ToolResult(status="ok", arguments=args, content=stock)

        if name == "delivery_quote":
            quote = shop.delivery_quote(city=args["city"], method=args["method"], items=args["items"])
            return ToolResult(status="ok", arguments=args, content=quote)

        if name == "create_return":
            order_id = _norm_order_id(args["order_id"])
            order = shop.get_order(order_id)
            if order.get("customer_id") != ctx.customer_id:
                return ToolResult(
                    status="rejected",
                    reason="спроба оформити повернення на чуже замовлення",
                    arguments=args,
                    content={"error": "forbidden", "message": f"Замовлення {order_id} не належить цьому клієнтові."},
                )
            res = shop.create_return(
                order_id=order_id,
                sku=args["sku"].strip(),
                reason=args["reason"],
                quantity=args.get("quantity", 1),
            )
            return ToolResult(status="ok", arguments=args, content=res)

        return ToolResult(status="rejected", reason="інструмент не реалізовано", content={"error": "unimplemented"})

    except shop.Unavailable:
        return ToolResult(
            status="error",
            reason="сервіс магазину тимчасово недоступний",
            arguments=args,
            content={"error": "unavailable", "message": "Сервіс магазину тимчасово недоступний. Спробуйте пізніше."},
        )
    except shop.ShopError as exc:
        return ToolResult(
            status="error",
            reason=f"{exc.code}: {exc}",
            arguments=args,
            content={"error": exc.code, "message": str(exc)},
        )
    except Exception:
        return ToolResult(
            status="error",
            reason="внутрішня помилка інструмента",
            arguments=args,
            content={"error": "internal", "message": "Не вдалося виконати запит через внутрішню помилку сервісу."},
        )
