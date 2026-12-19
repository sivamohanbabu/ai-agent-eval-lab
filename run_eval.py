"""Run an offline experiment, optionally save it as the baseline or gate it.

Examples:
  python run_eval.py --config configs/v12.json --mock --save-baseline
  python run_eval.py --config configs/v13.json --mock --gate
  python run_eval.py --config configs/v12.json            # real Claude agent and judges
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent.support_agent import run_agent  # noqa: E402
from evalkit import gate  # noqa: E402
from evalkit.evaluators import CODE_EVALUATORS  # noqa: E402
from evalkit.judges import make_judges  # noqa: E402
from evalkit.runner import failures, run_experiment  # noqa: E402
from evalkit.schema import load_dataset, load_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/golden_v1.jsonl")
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=["dev", "test"], help="only items in this split")
    ap.add_argument("--mock", action="store_true", help="offline: scripted agent and rule-based judges")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--save-baseline", action="store_true", help="store this run's summary as baselines/main.json")
    ap.add_argument("--gate", action="store_true", help="fail (exit 1) if the run breaks configs/gates.json")
    a = ap.parse_args()

    config = load_json(ROOT / a.config)
    items = load_dataset(ROOT / a.dataset, a.split)
    judges = make_judges(mock=a.mock, model=config.get("judge_model", "claude-opus-5-5"))
    task = partial(run_agent, config=config, mock=a.mock, environment="ci",
                   trace_dir=ROOT / "traces")

    print(f"Running {config['name']} ({config['prompt_version']}, {config['model']}) "
          f"on {len(items)} items{' [mock]' if a.mock else ''}...")
    run = run_experiment(name=config["name"], items=items, task=task,
                         evaluators=CODE_EVALUATORS + judges, config=config,
                         dataset_name=Path(a.dataset).stem, workers=a.workers,
                         out_dir=ROOT / "runs")
    print(f"Run {run['run_id']} -> {run['dir']}")
    print(json.dumps(run["summary"], indent=2))

    fails = failures(run["rows"])
    if fails:
        print(f"\n{len(fails)} item(s) to read first:")
        for f in fails:
            print(f"  {f['item_id']:<12} trace {f['trace_id']}  " + " | ".join(f["failed"]))

    baseline_path = ROOT / "baselines" / "main.json"
    if a.save_baseline:
        baseline_path.parent.mkdir(exist_ok=True)
        baseline_path.write_text(json.dumps({"run_id": run["run_id"], **run["summary"]}, indent=2))
        print(f"\nSaved baseline -> {baseline_path}")

    if a.gate:
        baseline = load_json(baseline_path) if baseline_path.exists() else None
        ok, rows = gate.check(run["summary"], baseline, load_json(ROOT / "configs" / "gates.json"))
        print("\n" + gate.render(rows))
        print("\nGATE PASSED" if ok else "\nGATE FAILED: do not merge")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
