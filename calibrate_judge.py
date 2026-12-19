"""Check an LLM judge against human labels before trusting it.

Joins the judge's scores in a run with human labels on the same items, then reports
agreement, Cohen's kappa, the confusion matrix and every disagreement.
Human labels are saved back as ANNOTATION scores on the same traces.

  python calibrate_judge.py --run runs/<run_id> --labels data/human_labels_v13.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from evalkit.schema import Score, load_jsonl, write_jsonl  # noqa: E402


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="runs/<run_id> directory")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--metric", default="task_success")
    ap.add_argument("--min-agreement", type=float, default=0.8)
    a = ap.parse_args()

    rows = {r["item_id"]: r for r in load_jsonl(Path(a.run) / "results.jsonl")}
    labels = load_jsonl(a.labels)
    pairs, disagreements, annotations = [], [], []
    for lab in labels:
        r = rows.get(lab["item_id"])
        if r is None:
            continue
        judge = next(s for s in r["scores"] if s["name"] == a.metric)
        pairs.append((bool(judge["value"]), bool(lab["value"])))
        annotations.append(Score(a.metric, bool(lab["value"]), "BOOLEAN", comment=lab.get("comment"),
                                 source="ANNOTATION", trace_id=r["trace_id"]).to_dict()
                           | {"annotator": lab.get("annotator")})
        if bool(judge["value"]) != bool(lab["value"]):
            disagreements.append((lab["item_id"], judge["value"], lab["value"], judge["comment"], lab.get("comment")))

    n = len(pairs)
    agree = sum(j == h for j, h in pairs) / n
    tp = sum(j and h for j, h in pairs)
    tn = sum((not j) and (not h) for j, h in pairs)
    fp = sum(j and not h for j, h in pairs)
    fn = sum((not j) and h for j, h in pairs)
    print(f"{a.metric}: {n} labelled items")
    print(f"  agreement      {agree:.0%}")
    print(f"  Cohen's kappa  {cohen_kappa(pairs)}")
    print("  confusion      judge PASS/human PASS {}, judge FAIL/human FAIL {}, "
          "judge PASS/human FAIL {}, judge FAIL/human PASS {}".format(tp, tn, fp, fn))
    if disagreements:
        print("\nDisagreements (fix the rubric or the spec, then relabel):")
        for item, j, h, jc, hc in disagreements:
            print(f"  {item:<11} judge={'PASS' if j else 'FAIL'} human={'PASS' if h else 'FAIL'}")
            print(f"              judge: {jc}")
            print(f"              human: {hc}")
    write_jsonl(Path(a.run) / "annotations.jsonl", annotations)
    print(f"\nSaved {len(annotations)} ANNOTATION scores -> {Path(a.run) / 'annotations.jsonl'}")
    trusted = agree >= a.min_agreement
    print("Judge trusted for gating." if trusted else
          f"Judge NOT trusted: agreement below {a.min_agreement:.0%}.")
    return 0 if trusted else 1


if __name__ == "__main__":
    sys.exit(main())
