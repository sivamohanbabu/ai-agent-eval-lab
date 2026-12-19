# eval-lab: an agent evaluation framework, built from scratch

Lab code for **Part 2** of the agent-evaluation lecture. It evaluates a sample
customer-support agent (four tools, Claude Opus 5.5) and covers the whole loop:
tracing, a golden dataset, code checks, LLM judges, an experiment runner, a CI gate,
judge calibration against human labels, production monitoring, and the move to Langfuse.

Everything runs **offline with `--mock`**: a scripted stand-in replaces the model and the
LLM judges, so students can run the full lab with no API key and get the same numbers
every time. Drop `--mock` to run the real Claude agent and judges.

## Layout

```
agent/            the agent under test
  tools.py        lookup_order, issue_refund, search_kb, update_email (fixed sample data)
  support_agent.py  run_agent(): traced tool-use loop (real Claude or mock)
evalkit/          the framework
  schema.py       DatasetItem, Score (Langfuse field names), JSONL helpers
  tracing.py      Trace and typed observations, W3C ids, saved to traces/
  evaluators.py   code checks: tool_recall, arg_correctness, no_forbidden_tools, must_include, ...
  judges.py       LLM judges: task_success (needs reference), faithfulness (reference-free)
  runner.py       run_experiment(): task x dataset -> runs/<run_id>/
  gate.py         thresholds and baseline comparison
  llm.py          Claude client, refusal fallback, pricing
prompts/          versioned agent and judge prompts (support-system@12 / @13, judge-*@1)
configs/          v12.json (good), v13.json (the regression), gates.json
data/             golden_v1.jsonl (13 items), human_labels_v13.jsonl
run_eval.py       offline experiment + CI gate
calibrate_judge.py  judge vs human agreement and Cohen's kappa
online_eval.py    simulated production sampling, rolling pass rate, alert, review queue
export_langfuse.py  upload the dataset and rerun the experiment in Langfuse
.github/workflows/eval.yml  CI job
```

## Run the lab (offline)

```
python run_eval.py --config configs/v12.json --mock --save-baseline   # 1. baseline on "main"
python run_eval.py --config configs/v13.json --mock --gate            # 2. a PR with prompt v13: gate fails, exit 1
python calibrate_judge.py --run runs/<support-v13-run> --labels data/human_labels_v13.jsonl   # 3. check the judge
python online_eval.py --mock                                          # 4. production: alert after the v13 deploy
```

Traces land in `traces/<trace_id>.json`; each run in `runs/<run_id>/` (`results.jsonl`, `run.json`).

## Run with the real Claude agent

```
pip install -r requirements.txt
ant auth login        # or set ANTHROPIC_API_KEY
python run_eval.py --config configs/v12.json --save-baseline
python run_eval.py --config configs/v13.json --gate
```

Real runs call Claude Opus 5.5 for every agent step and every judge verdict, so they cost
money (about 13 items x (3-4 agent calls + 2 judge calls)). The mock's `mock_bugs` in
`configs/v13.json` only simulate prompt v13; the real model decides for itself what v13 does.

Requests use the server-side refusal fallback (`fallbacks: "default"`, beta
`server-side-fallback-2026-07-01`): if a safety classifier declines, the API reruns the
request on a fallback model in the same call.

## Notes for the instructor

- Save the baseline from the same split the CI gate uses (`--split test`).
- The judges here use the same model family as the agent. In production, prefer a
  different model for judging, or at least calibrate carefully (calibrate_judge.py).
- `export_langfuse.py` follows the Langfuse Python SDK v3 docs but was not run against a live
  Langfuse project while preparing this lab.
