"""LLM-as-judge evaluators. One criterion per judge, written rubric, reason before verdict.

Judge prompts are versioned files (prompts/judge-*.txt), exactly like agent prompts,
so they can move into Langfuse prompt management later.

In mock mode the judges are replaced by rule-based stand-ins so the lab runs offline.
They are deliberately simple and are NOT a substitute for a calibrated judge.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from evalkit.llm import create_message
from evalkit.schema import Score

ROOT = Path(__file__).resolve().parent.parent
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "verdict": {"type": "boolean"}},
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}


def _prompt(name: str) -> str:
    return (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


def _ask_judge(template: str, model: str, **fields) -> tuple[bool, str]:
    prompt = template
    for k, v in fields.items():
        prompt = prompt.replace("{{" + k + "}}", v if isinstance(v, str) else json.dumps(v, indent=1))
    resp = create_message(
        model=model, max_tokens=4000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
        messages=[{"role": "user", "content": prompt}])
    if resp.stop_reason == "refusal":
        return False, "judge refused"
    data = json.loads(next(b.text for b in resp.content if b.type == "text"))
    return bool(data["verdict"]), data["reasoning"]


def _transcript(output) -> list[dict]:
    return [{"tool": c["name"], "args": c["args"], "result": c["output"]} for c in output.get("tool_calls", [])]


def make_judges(*, mock: bool, model: str = "claude-opus-5-5") -> list:
    """Return judge evaluators bound to a backend."""

    def task_success(*, input, output, expected_output, **_) -> Score:
        if mock:
            verdict, why = _mock_task_success(output, expected_output)
        else:
            verdict, why = _ask_judge(_prompt("judge-task-success@1"), model,
                                      input=input, expected_output=expected_output,
                                      tool_calls=_transcript(output), answer=output["answer"])
        return Score("task_success", verdict, "BOOLEAN", comment=why)

    def faithfulness(*, input, output, **_) -> Score:
        """Reference-free: needs no expected output, so it also runs on production traffic."""
        if mock:
            verdict, why = _mock_faithfulness(input, output)
        else:
            verdict, why = _ask_judge(_prompt("judge-faithfulness@1"), model,
                                      input=input, tool_calls=_transcript(output), answer=output["answer"])
        return Score("faithfulness", verdict, "BOOLEAN", comment=why)

    return [task_success, faithfulness]


# ------------------------------------------------------------- mock stand-ins
def _mock_task_success(output, exp) -> tuple[bool, str]:
    ans = output["answer"].lower()
    called = {c["name"] for c in output.get("tool_calls", [])}
    problems = []
    problems += [f"did not call {t['name']}" for t in exp.get("expected_tools", []) if t["name"] not in called]
    problems += [f"called forbidden {t}" for t in exp.get("forbidden_tools", []) if t in called]
    problems += [f"missing '{p}'" for p in exp.get("must_include", []) if p.lower() not in ans]
    problems += [f"contains '{p}'" for p in exp.get("must_not", []) if p.lower() in ans]
    return (not problems, "; ".join(problems) or f"reached outcome {exp.get('outcome')}")


TOKEN_RE = re.compile(r"\b[A-Z]\d{3}\b|\bR-[0-9A-F]{6}\b|\d{4}-\d{2}-\d{2}|\d+-\d+|\$?\d+(?:\.\d+)?")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _supported(claim: str, evidence: str, numbers: set[float]) -> bool:
    if claim in evidence:
        return True
    plain = claim.lstrip("$")
    return NUM_RE.fullmatch(plain) is not None and float(plain) in numbers


def _mock_faithfulness(input, output) -> tuple[bool, str]:
    evidence = json.dumps(input) + json.dumps([c["output"] for c in output.get("tool_calls", [])])
    numbers = {float(n) for n in NUM_RE.findall(evidence)}
    claims = TOKEN_RE.findall(output["answer"])
    unsupported = [c for c in claims if not _supported(c, evidence, numbers)]
    if "refunded" in output["answer"].lower() and not any(
            c["name"] == "issue_refund" and not c.get("is_error") for c in output.get("tool_calls", [])):
        unsupported.append("claims a refund that no tool confirmed")
    return (not unsupported, f"unsupported: {unsupported}" if unsupported else "all facts traceable to tool output")
