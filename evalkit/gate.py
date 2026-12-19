"""CI gate: compare a run's summary with the baseline from main and the thresholds.

Rules per metric (configs/gates.json):
  min / max          absolute floor or ceiling
  max_drop           allowed fall below baseline (for higher-is-better metrics)
  max_increase_pct   allowed rise above baseline, in percent (for cost, latency)
"""
from __future__ import annotations


def check(current: dict, baseline: dict | None, gates: dict) -> tuple[bool, list[dict]]:
    rows, ok = [], True
    for metric, rule in gates.items():
        cur = current.get(metric)
        base = (baseline or {}).get(metric)
        reasons = []
        if cur is None:
            reasons.append("metric missing")
        else:
            if "min" in rule and cur < rule["min"]:
                reasons.append(f"below min {rule['min']}")
            if "max" in rule and cur > rule["max"]:
                reasons.append(f"above max {rule['max']}")
            if base is not None and "max_drop" in rule and cur < base - rule["max_drop"]:
                reasons.append(f"dropped {base - cur:.3f} vs baseline (limit {rule['max_drop']})")
            if base not in (None, 0) and "max_increase_pct" in rule:
                pct = (cur - base) / base * 100
                if pct > rule["max_increase_pct"]:
                    reasons.append(f"+{pct:.0f}% vs baseline (limit {rule['max_increase_pct']}%)")
        passed = not reasons
        ok &= passed
        rows.append({"metric": metric, "baseline": base, "current": cur,
                     "delta": None if cur is None or base is None else round(cur - base, 4),
                     "status": "PASS" if passed else "FAIL", "why": "; ".join(reasons)})
    return ok, rows


def render(rows: list[dict]) -> str:
    def f(v):
        return "-" if v is None else (f"{v:.4f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))
    lines = [f"{'metric':<20}{'baseline':>10}{'current':>10}{'delta':>10}  status",
             "-" * 60]
    for r in rows:
        lines.append(f"{r['metric']:<20}{f(r['baseline']):>10}{f(r['current']):>10}{f(r['delta']):>10}  "
                     f"{r['status']}" + (f"  ({r['why']})" if r["why"] else ""))
    return "\n".join(lines)
