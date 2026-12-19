"""Migration step: move the golden dataset into Langfuse and rerun the experiment there.

Because our evaluators already use Langfuse's keyword signature and our dataset
items already use its field names, this script is short: it uploads the items,
then calls dataset.run_experiment() with the same agent and evaluators.

Needs:  pip install "langfuse>=3"   and   LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST
NOTE: written against the Langfuse Python SDK v3 docs; this lab did not run it
against a live Langfuse project. Check the current SDK reference before relying on it.

  python export_langfuse.py --dataset data/golden_v1.jsonl --config configs/v12.json --mock
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent.support_agent import run_agent  # noqa: E402
from evalkit.evaluators import CODE_EVALUATORS  # noqa: E402
from evalkit.judges import make_judges  # noqa: E402
from evalkit.schema import load_dataset, load_json  # noqa: E402


def to_langfuse_evaluator(fn):
    """Wrap one of our evaluators so it returns a langfuse.Evaluation."""
    from langfuse import Evaluation

    def wrapped(*, input, output, expected_output, metadata, **kwargs):
        s = fn(input=input, output=output, expected_output=expected_output or {}, metadata=metadata or {})
        value = float(s.value) if isinstance(s.value, bool) else s.value
        return Evaluation(name=s.name, value=value, comment=s.comment)

    wrapped.__name__ = fn.__name__
    return wrapped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/golden_v1.jsonl")
    ap.add_argument("--name", default="support-golden")
    ap.add_argument("--config", default="configs/v12.json")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--upload-only", action="store_true")
    a = ap.parse_args()

    from langfuse import get_client
    langfuse = get_client()

    # 1. Dataset: same ids, input, expected_output and metadata as our JSONL
    langfuse.create_dataset(name=a.name, description="Golden set v1 for the support agent")
    items = load_dataset(ROOT / a.dataset)
    for it in items:
        langfuse.create_dataset_item(dataset_name=a.name, id=it.id, input=it.input,
                                     expected_output=it.expected_output, metadata=it.metadata)
    print(f"Uploaded {len(items)} items to dataset {a.name!r}")
    if a.upload_only:
        return 0

    # 2. Experiment: the same task and evaluators, now recorded in Langfuse
    config = load_json(ROOT / a.config)
    agent = partial(run_agent, config=config, mock=a.mock, environment="ci", trace_dir=ROOT / "traces")

    def task(*, item, **kwargs):
        return agent(item.input)

    evaluators = [to_langfuse_evaluator(f) for f in CODE_EVALUATORS + make_judges(mock=a.mock)]
    dataset = langfuse.get_dataset(a.name)
    result = dataset.run_experiment(name=config["name"], description=f"prompt {config['prompt_version']}",
                                    task=task, evaluators=evaluators)
    print(result.format() if hasattr(result, "format") else result)
    langfuse.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
