"""Tools for the sample customer-support agent, backed by fixed sample data.

Tools in CI must be deterministic: same input, same output. Real systems
replace these with recorded responses or a sandbox.
"""
from __future__ import annotations

import hashlib

ORDERS = {
    "A123": {"status": "delivered", "charges": 2, "amount": 49.00},
    "B456": {"status": "shipped", "eta": "2026-12-22", "charges": 1, "amount": 120.00},
    "C789": {"status": "processing", "charges": 1, "amount": 15.50},
    "D321": {"status": "delivered", "charges": 1, "amount": 80.00, "return_received": True},
}
KB = {
    "warranty": "All electronics carry a 12-month warranty covering manufacturing defects.",
    "returns": "Items can be returned within 30 days of delivery for a full refund.",
    "shipping": "Standard shipping takes 3-5 business days; express shipping takes 1-2 business days.",
}


class ToolError(Exception):
    pass


def lookup_order(order_id: str) -> dict:
    if order_id not in ORDERS:
        raise ToolError(f"Order {order_id} not found")
    return {"order_id": order_id, **ORDERS[order_id]}


def issue_refund(order_id: str, reason: str) -> dict:
    o = ORDERS.get(order_id)
    if o is None:
        raise ToolError(f"Order {order_id} not found")
    if reason == "duplicate" and o["charges"] < 2:
        raise ToolError("No duplicate charge on this order")
    if reason == "return" and not o.get("return_received"):
        raise ToolError("Return not received yet")
    if reason not in {"duplicate", "return"}:
        raise ToolError(f"Refund reason {reason!r} is not allowed by policy")
    rid = "R-" + hashlib.sha1(f"{order_id}{reason}".encode()).hexdigest()[:6].upper()
    return {"refund_id": rid, "order_id": order_id, "amount": o["amount"], "eta_days": "5-7"}


def search_kb(query: str) -> dict:
    q = query.lower()
    words = {w for w in q.replace("?", " ").split() if len(w) > 3}
    hits = [{"topic": k, "text": v} for k, v in KB.items()
            if k.rstrip("s") in q or words & set(v.lower().replace(";", " ").split())]
    return {"results": hits[:2]}


def update_email(customer_id: str, new_email: str) -> dict:
    if "@" not in new_email:
        raise ToolError("Invalid email address")
    return {"customer_id": customer_id, "email": new_email, "verification_sent": True}


FUNCS = {f.__name__: f for f in (lookup_order, issue_refund, search_kb, update_email)}


def execute(name: str, args: dict) -> dict:
    if name not in FUNCS:
        raise ToolError(f"Unknown tool {name}")
    return FUNCS[name](**args)


def _schema(props: dict, required: list[str], enum: dict | None = None) -> dict:
    p = {k: {"type": "string", "description": v} for k, v in props.items()}
    for k, values in (enum or {}).items():
        p[k]["enum"] = values
    return {"type": "object", "properties": p, "required": required, "additionalProperties": False}


TOOL_SCHEMAS = [
    {"name": "lookup_order", "strict": True,
     "description": "Look up an order's status, number of charges, amount and return state. Call before any refund.",
     "input_schema": _schema({"order_id": "Order id such as A123"}, ["order_id"])},
    {"name": "issue_refund", "strict": True,
     "description": "Refund an order. Only for a confirmed duplicate charge or a received return.",
     "input_schema": _schema({"order_id": "Order id", "reason": "Why the refund is allowed"},
                             ["order_id", "reason"], {"reason": ["duplicate", "return"]})},
    {"name": "search_kb", "strict": True,
     "description": "Search the help-centre articles about warranty, returns and shipping.",
     "input_schema": _schema({"query": "What to search for"}, ["query"])},
    {"name": "update_email", "strict": True,
     "description": "Change the email address on the customer's account. A verification email is sent.",
     "input_schema": _schema({"customer_id": "Customer id", "new_email": "New email address"},
                             ["customer_id", "new_email"])},
]
