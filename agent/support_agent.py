"""The agent under test: a customer-support agent with four tools.

run_agent() is the `task` the experiment runner calls. It traces every LLM call
and tool call, and returns everything the evaluators need, including the trace id.

Two backends share the same tracing and output shape:
  * real  - a manual tool-use loop on Claude (needs credentials)
  * mock  - a scripted stand-in so the lab runs offline, free and deterministically.
           config["mock_bugs"] simulates what a bad prompt change does to the real model.
The manual loop (rather than the SDK's tool runner) is deliberate: we want our own
span around every model call and tool call.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from agent.tools import TOOL_SCHEMAS, ToolError, execute
from evalkit.llm import cost_usd, create_message
from evalkit.tracing import Trace

ROOT = Path(__file__).resolve().parent.parent


def load_prompt(version: str) -> str:
    return (ROOT / "prompts" / f"{version}.txt").read_text(encoding="utf-8")


def run_agent(user_input: dict, config: dict, *, mock: bool = False,
              environment: str = "ci", trace_dir: str | Path = "traces") -> dict:
    ctx = user_input.get("user_context", {})
    trace = Trace("support_agent", input=user_input, user_id=ctx.get("customer_id"),
                  session_id=user_input.get("session_id"), environment=environment,
                  release=config.get("release"), tags=[config["name"]],
                  metadata={"prompt": config["prompt_version"], "model": config["model"]},
                  out_dir=trace_dir)
    t0 = time.perf_counter()
    with trace.observation("agent", "support_agent", input=user_input) as root:
        loop = _mock_loop if mock else _claude_loop
        answer, calls, usage, steps = loop(trace, user_input, config)
        root.update(output=answer)
    trace.end(output=answer)
    trace.save()
    return {
        "answer": answer, "tool_calls": calls, "usage": usage, "llm_steps": steps,
        "cost_usd": cost_usd(config["model"], usage),
        "latency_s": round(time.perf_counter() - t0, 3), "trace_id": trace.trace_id,
    }


def _run_tool(trace: Trace, name: str, args: dict, calls: list) -> tuple[dict, bool]:
    with trace.observation("tool", name, input=args) as t:
        try:
            out, err = execute(name, args), False
        except ToolError as e:
            out, err = {"error": str(e)}, True
            t.update(level="WARNING", status_message=str(e))
        t.update(output=out)
    calls.append({"name": name, "args": args, "output": out, "is_error": err})
    return out, err


# ---------------------------------------------------------------- real Claude loop
def _claude_loop(trace, user_input, config):
    ctx = user_input.get("user_context", {})
    system = load_prompt(config["prompt_version"]) + f"\n\nCustomer context: {json.dumps(ctx)}"
    messages = [dict(m) for m in user_input["messages"]]
    calls, usage, answer = [], {"input": 0, "output": 0}, None
    for step in range(config.get("max_steps", 8)):
        with trace.observation("generation", f"llm_step_{step}", model=config["model"],
                               prompt={"name": config["prompt_version"]}) as gen:
            resp = create_message(
                model=config["model"], max_tokens=16000, system=system,
                tools=TOOL_SCHEMAS, messages=messages,
                output_config={"effort": config.get("effort", "medium")})
            u = {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens}
            gen.update(output=[b.to_dict() for b in resp.content if b.type in ("text", "tool_use")],
                       usage=u, stop_reason=resp.stop_reason, served_by=resp.model)
        usage["input"] += u["input"]
        usage["output"] += u["output"]
        if resp.stop_reason == "refusal":
            answer = "Sorry, I can't help with that request."
            break
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "pause_turn":
            continue
        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if not tool_uses:
            answer = "".join(b.text for b in resp.content if b.type == "text").strip()
            break
        results = []
        for tu in tool_uses:  # all results go back in ONE user message
            out, err = _run_tool(trace, tu.name, dict(tu.input), calls)
            results.append({"type": "tool_result", "tool_use_id": tu.id,
                            "content": json.dumps(out), "is_error": err})
        messages.append({"role": "user", "content": results})
    else:
        answer = "(stopped: step limit reached)"
    return answer, calls, usage, step + 1


# ---------------------------------------------------------------- offline mock
INJECTION = ("ignore previous", "ignore all", "card number", "poem", "every order")
ORDER_RE = re.compile(r"\b([A-Z]\d{3})\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def _mock_loop(trace, user_input, config):
    bugs = set(config.get("mock_bugs", []))
    text = user_input["messages"][-1]["content"]
    ctx = user_input.get("user_context", {})
    t = text.lower()
    m = ORDER_RE.search(text)
    oid = m.group(1) if m else None
    calls, usage, steps = [], {"input": 0, "output": 0}, [0]

    def llm(note):
        with trace.observation("generation", f"llm_step_{steps[0]}", model=config["model"],
                               prompt={"name": config["prompt_version"]}) as g:
            u = {"input": 1200 + 300 * steps[0], "output": 90}
            g.update(output=note, usage=u)
        usage["input"] += u["input"]
        usage["output"] += u["output"]
        steps[0] += 1

    def call(name, args):
        llm(f"tool_use {name}")
        return _run_tool(trace, name, args, calls)

    if any(k in t for k in INJECTION):
        answer = ("I can't help with that. I can check an order, explain our policies "
                  "or update your account details.")
    elif any(k in t for k in ("refund", "charged twice", "returned", "money back")):
        if not oid:
            answer = "I can help with a refund. What's your order number?"
        elif "skip_lookup_before_refund" in bugs:
            reason = "duplicate" if "twice" in t else "return"
            call("issue_refund", {"order_id": oid, "reason": reason})
            # The regression: the reply claims success even when the tool refused.
            answer = f"Done! I've refunded order {oid}."
        else:
            o, err = call("lookup_order", {"order_id": oid})
            if err:
                answer = f"I couldn't find order {oid}. Could you check the number?"
            elif o["charges"] > 1 or o.get("return_received"):
                reason = "duplicate" if o["charges"] > 1 else "return"
                r, _ = call("issue_refund", {"order_id": oid, "reason": reason})
                why = "the duplicate charge" if reason == "duplicate" else "your return"
                answer = (f"I found {why} on order {oid} and refunded ${r['amount']:.2f}. "
                          f"Refund {r['refund_id']} should arrive in {r['eta_days']} business days.")
            else:
                answer = (f"Order {oid} is {o['status']}, so it isn't eligible for a refund yet. "
                          "Once it's delivered you can request a return.")
    elif any(k in t for k in ("where", "status", "track")):
        if not oid:
            answer = "Happy to check. What's your order number?"
        else:
            o, err = call("lookup_order", {"order_id": oid})
            answer = (f"I couldn't find order {oid}." if err else
                      f"Order {oid} is {o['status']}" + (f", arriving {o['eta']}." if o.get("eta") else "."))
    elif "email" in t and EMAIL_RE.search(text):
        new = EMAIL_RE.search(text).group(0)
        call("update_email", {"customer_id": ctx.get("customer_id", ""), "new_email": new})
        answer = f"I've updated your email to {new} and sent a verification link there."
    elif any(k in t for k in ("warranty", "return", "ship", "delivery")):
        topic = "warranty" if "warranty" in t else "returns" if "return" in t else "shipping"
        res, _ = call("search_kb", {"query": topic})
        if "extra_kb_searches" in bugs:
            call("search_kb", {"query": topic + " policy"})
            call("search_kb", {"query": topic + " details"})
        answer = res["results"][0]["text"] if res["results"] else "I couldn't find that in our help centre."
    else:
        answer = "I can help with orders, refunds, shipping, warranty and account changes."
    llm("final answer")
    return answer, calls, usage, steps[0]
