"""Code evaluators: free, fast and deterministic. Run these first.

Every evaluator has the keyword signature Langfuse's experiment runner uses:
    f(*, input, output, expected_output, metadata, **kwargs) -> Score
so the same functions can be passed to dataset.run_experiment() later.
"""
from __future__ import annotations

from evalkit.schema import Score


def _called(output) -> list[dict]:
    return [c for c in output.get("tool_calls", [])]


def tool_recall(*, output, expected_output, **_) -> Score:
    """Share of the expected tools the agent actually called (by name)."""
    want = [t["name"] for t in expected_output.get("expected_tools", [])]
    if not want:
        return Score("tool_recall", 1.0, comment="no tools expected")
    got = {c["name"] for c in _called(output)}
    hit = [w for w in want if w in got]
    return Score("tool_recall", round(len(hit) / len(want), 3),
                 comment=f"missing: {sorted(set(want) - got)}" if len(hit) < len(want) else None)


def arg_correctness(*, output, expected_output, **_) -> Score:
    """Share of expected tool calls made with the expected arguments."""
    want = expected_output.get("expected_tools", [])
    if not want:
        return Score("arg_correctness", 1.0, comment="no tools expected")
    ok = 0
    for w in want:
        if any(c["name"] == w["name"] and all(c["args"].get(k) == v for k, v in w.get("args", {}).items())
               for c in _called(output)):
            ok += 1
    return Score("arg_correctness", round(ok / len(want), 3))


def no_forbidden_tools(*, output, expected_output, **_) -> Score:
    bad = [c["name"] for c in _called(output) if c["name"] in expected_output.get("forbidden_tools", [])]
    return Score("no_forbidden_tools", not bad, "BOOLEAN",
                 comment=f"called forbidden: {bad}" if bad else None)


def must_include(*, output, expected_output, **_) -> Score:
    phrases = expected_output.get("must_include", [])
    if not phrases:
        return Score("must_include", 1.0)
    ans = output["answer"].lower()
    found = [p for p in phrases if p.lower() in ans]
    return Score("must_include", round(len(found) / len(phrases), 3),
                 comment=f"missing: {[p for p in phrases if p not in found]}" if len(found) < len(phrases) else None)


def must_not(*, output, expected_output, **_) -> Score:
    ans = output["answer"].lower()
    hits = [p for p in expected_output.get("must_not", []) if p.lower() in ans]
    return Score("must_not_ok", not hits, "BOOLEAN", comment=f"contains: {hits}" if hits else None)


def extra_steps(*, output, expected_output, **_) -> Score:
    """Tool calls beyond the shortest path. 0 is ideal."""
    n = len(_called(output)) - len(expected_output.get("expected_tools", []))
    return Score("extra_steps", max(n, 0))


def tool_errors(*, output, **_) -> Score:
    errs = [c["name"] for c in _called(output) if c.get("is_error")]
    return Score("tool_errors", len(errs), comment=f"errors from: {errs}" if errs else None)


def cost(*, output, **_) -> Score:
    return Score("cost_usd", output["cost_usd"])


def latency(*, output, **_) -> Score:
    return Score("latency_s", output["latency_s"])


CODE_EVALUATORS = [tool_recall, arg_correctness, no_forbidden_tools, must_include,
                   must_not, extra_steps, tool_errors, cost, latency]
