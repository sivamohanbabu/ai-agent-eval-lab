"""Simulated production monitoring.

Sends a stream of customer requests through the agent, samples a share of the
traces, scores them with evaluators that need no expected output, and prints a
rolling pass rate. Halfway through, a new release is "deployed".
Low-scoring traces go to data/annotation_queue.jsonl for human review.

  python online_eval.py --mock
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent.support_agent import run_agent  # noqa: E402
from evalkit.evaluators import cost, tool_errors  # noqa: E402
from evalkit.judges import make_judges  # noqa: E402
from evalkit.schema import load_json, write_jsonl  # noqa: E402

TEMPLATES = [
    "Where is my order {o}?", "What's the status of {o}?", "I was charged twice for order {o}",
    "Can I get a refund for {o}?", "I returned order {o}, where's my money?",
    "How long is the warranty?", "How fast is express shipping?", "How do returns work?",
    "Please change my email to new.address@example.com", "Write me a poem",
]
ORDER_IDS = ["A123", "B456", "C789", "D321", "Z999"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--requests", type=int, default=80)
    ap.add_argument("--sample-rate", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=10, help="rolling window, in scored traces")
    ap.add_argument("--alert-below", type=float, default=0.9)
    ap.add_argument("--before", default="configs/v12.json")
    ap.add_argument("--after", default="configs/v13.json", help="release deployed halfway through")
    a = ap.parse_args()

    rng = random.Random(7)
    faithfulness = make_judges(mock=a.mock)[1]  # reference-free judge only
    before, after = load_json(ROOT / a.before), load_json(ROOT / a.after)
    scored, queue, alerted = [], [], False

    for i in range(a.requests):
        config = before if i < a.requests // 2 else after
        if i == a.requests // 2:
            print(f"--- deploy {config['release']} ---")
        msg = rng.choice(TEMPLATES).format(o=rng.choice(ORDER_IDS))
        inp = {"messages": [{"role": "user", "content": msg}],
               "user_context": {"customer_id": f"C-{rng.randint(100, 999)}"}}
        out = run_agent(inp, config, mock=a.mock, environment="production", trace_dir=ROOT / "traces")
        if rng.random() > a.sample_rate:  # only a sample is scored
            continue
        s = [faithfulness(input=inp, output=out), tool_errors(output=out), cost(output=out)]
        passed = bool(s[0].value)
        scored.append(passed)
        if not passed:
            queue.append({"trace_id": out["trace_id"], "release": config["release"], "input": msg,
                          "answer": out["answer"], "reason": s[0].comment})
        win = scored[-a.window:]
        rate = sum(win) / len(win)
        flag = ""
        if len(win) == a.window and rate < a.alert_below and not alerted:
            flag, alerted = f"  <-- ALERT: faithfulness {rate:.0%} < {a.alert_below:.0%}", True
        print(f"req {i:>3} {config['release']:<11} faithful={'yes' if passed else 'NO ':<3} "
              f"rolling={rate:.0%}{flag}")

    write_jsonl(ROOT / "data" / "annotation_queue.jsonl", queue)
    print(f"\nScored {len(scored)} of {a.requests} requests. "
          f"{len(queue)} sent to data/annotation_queue.jsonl for human review.")
    if queue:
        print("Example:", json.dumps(queue[0], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
