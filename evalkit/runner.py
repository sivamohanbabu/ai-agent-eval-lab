"""Experiment runner: task x dataset -> one run with scores, saved as JSONL."""
from __future__ import annotations

import concurrent.futures as cf
import json
import statistics
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from evalkit.schema import DatasetItem, Score, write_jsonl


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def run_experiment(*, name: str, items: list[DatasetItem], task, evaluators: list,
                   config: dict, dataset_name: str, workers: int = 8,
                   out_dir: str | Path = "runs") -> dict:
    run_id = f"{name}-{uuid.uuid4().hex[:6]}"

    def one(item: DatasetItem) -> dict:
        try:
            output = task(item.input)
        except Exception as e:  # a crashed item is a failed item, not a crashed run
            return {"item_id": item.id, "error": f"{type(e).__name__}: {e}", "scores": []}
        scores = []
        for ev in evaluators:
            try:
                s = ev(input=item.input, output=output, expected_output=item.expected_output,
                       metadata=item.metadata)
            except Exception as e:
                s = Score(ev.__name__, None, comment=f"evaluator error: {e}")
            s.trace_id = output["trace_id"]
            scores.append(s.to_dict())
        return {"run_id": run_id, "item_id": item.id, "trace_id": output["trace_id"],
                "metadata": item.metadata, "output": output, "scores": scores}

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, items))

    summary = summarize(rows)
    run_meta = {
        "run_id": run_id, "dataset": dataset_name, "items": len(items),
        "config": config, "git_sha": _git_sha(),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
    }
    d = Path(out_dir) / run_id
    write_jsonl(d / "results.jsonl", rows)
    (d / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    return run_meta | {"rows": rows, "dir": str(d)}


def summarize(rows: list[dict]) -> dict:
    """Mean per metric (booleans become pass rates), plus p95 latency and error count."""
    by: dict[str, list[float]] = {}
    for r in rows:
        for s in r["scores"]:
            if s["value"] is None or s["data_type"] == "CATEGORICAL":
                continue
            by.setdefault(s["name"], []).append(float(s["value"]))
    out = {k: round(statistics.mean(v), 4) for k, v in sorted(by.items())}
    lat = sorted(by.get("latency_s", []))
    if lat:
        out["latency_p95"] = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
    out["crashed_items"] = sum(1 for r in rows if "error" in r)
    return out


def failures(rows: list[dict], metrics=("task_success", "no_forbidden_tools", "must_not_ok", "faithfulness")) -> list[dict]:
    """Items where a key boolean metric failed: the list a human should read first."""
    out = []
    for r in rows:
        bad = [s for s in r["scores"] if s["name"] in metrics and s["value"] is False]
        if bad or "error" in r:
            out.append({"item_id": r["item_id"], "trace_id": r.get("trace_id"),
                        "failed": [f"{s['name']}: {s['comment']}" for s in bad] or [r.get("error")]})
    return out
