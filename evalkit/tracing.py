"""Minimal tracer: a trace is a tree of typed observations (Langfuse's model).

IDs follow W3C trace-context (32-hex trace id, 16-hex span id), so the same
records can later be sent over OpenTelemetry to Langfuse without remapping.
Each trace is written to traces/<trace_id>.json.
"""
from __future__ import annotations

import contextvars
import json
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

# Langfuse observation types
OBS_TYPES = {"span", "generation", "event", "agent", "tool", "chain",
             "retriever", "evaluator", "embedding", "guardrail"}

_current: contextvars.ContextVar = contextvars.ContextVar("current_obs", default=None)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Trace:
    def __init__(self, name: str, *, input=None, session_id=None, user_id=None,
                 environment="dev", release=None, tags=None, metadata=None,
                 out_dir: str | Path = "traces"):
        self.trace_id = secrets.token_hex(16)
        self.out_dir = Path(out_dir)
        self.data = {
            "trace_id": self.trace_id, "name": name, "timestamp": _now(),
            "session_id": session_id, "user_id": user_id,
            "environment": environment, "release": release,
            "tags": tags or [], "metadata": metadata or {},
            "input": input, "output": None, "observations": [],
        }

    def observation(self, type: str, name: str, **fields) -> "Observation":
        if type not in OBS_TYPES:
            raise ValueError(f"Unknown observation type {type!r}")
        return Observation(self, type, name, **fields)

    def end(self, output=None) -> None:
        self.data["output"] = output
        self.data["observations"].sort(key=lambda o: o.pop("_seq"))

    def save(self) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{self.trace_id}.json"
        path.write_text(json.dumps(self.data, indent=2, default=str), encoding="utf-8")
        return path


class Observation:
    def __init__(self, trace: Trace, type: str, name: str, **fields):
        self.trace = trace
        self.id = secrets.token_hex(8)
        parent = _current.get()
        self.rec = {
            "id": self.id, "type": type, "name": name,
            "parent_id": parent.id if parent is not None and parent.trace is trace else None,
            "level": "DEFAULT", **fields,
        }

    def update(self, **fields) -> None:
        self.rec.update(fields)

    def __enter__(self) -> "Observation":
        self._token = _current.set(self)
        self._t0 = time.perf_counter()
        self.rec["_seq"] = time.perf_counter_ns()  # order by start, removed on save
        self.rec["start_time"] = _now()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.rec["end_time"] = _now()
        self.rec["latency_ms"] = round((time.perf_counter() - self._t0) * 1000, 2)
        if exc is not None:
            self.rec["level"] = "ERROR"
            self.rec["status_message"] = f"{exc_type.__name__}: {exc}"
        _current.reset(self._token)
        self.trace.data["observations"].append(self.rec)
        return False  # never swallow exceptions
