#!/usr/bin/env python3
"""Analyze H23 against its frozen action-coverage and paired-outcome gates."""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h23/required_green_time_action_relevance_v1"


def gate_from_rows(
    base_decision: Dict[str, Any], pair_rows: List[Dict[str, Any]], seed_rows: List[Dict[str, Any]]
) -> Dict[str, Any]:
    changed_pairs = sum(int(row["changed_intersections"]) > 0 for row in pair_rows)
    median_changed = statistics.median(int(row["changed_intersections"]) for row in pair_rows)
    queue_gain = float(base_decision["queue"]["improvement_percent"])
    delay_gain = float(base_decision["delay"]["improvement_percent"])
    seed_throughput: Dict[str, Dict[str, List[float]]] = {}
    for row in pair_rows:
        values = seed_throughput.setdefault(
            str(row["simulator_seed"]), {"baseline": [], "candidate": []}
        )
        values["baseline"].append(float(row["baseline_throughput"]))
        values["candidate"].append(float(row["candidate_throughput"]))
    throughput_worse_seeds = sum(
        statistics.mean(values["candidate"]) < statistics.mean(values["baseline"])
        for values in seed_throughput.values()
    )
    conditions = {
        "integrity_and_safety": bool(base_decision["integrity_passed"] and base_decision["safety_passed"]),
        "changed_pairs_at_least_10": changed_pairs >= 10,
        "median_changed_intersections_at_least_4": median_changed >= 4,
        "queue_gain_at_least_2_percent": queue_gain >= 2.0,
        "delay_gain_at_least_2_percent": delay_gain >= 2.0,
        "dual_metric_seed_wins_at_least_2": int(base_decision["seed_dual_wins"]) >= 2,
        "positive_paired_medians": (
            float(base_decision["queue"]["paired_median_improvement_percent"]) > 0
            and float(base_decision["delay"]["paired_median_improvement_percent"]) > 0
        ),
        "throughput_worse_in_at_most_one_seed": throughput_worse_seeds <= 1,
    }
    passed = all(conditions.values())
    return {
        "decision": (
            "PASS_H23_AUTHORIZE_NEUTRAL_ABLATION_AND_PAIRED_PPO_SMOKE_REGISTRATION"
            if passed
            else "FAIL_H23_CLOSE_REQUIRED_GREEN_TIME_FUSION"
        ),
        "passed": passed,
        "conditions": conditions,
        "pairs": len(pair_rows),
        "changed_pairs": changed_pairs,
        "median_changed_intersections": median_changed,
        "seed_dual_wins": int(base_decision["seed_dual_wins"]),
        "throughput_worse_seeds": throughput_worse_seeds,
        "queue": base_decision["queue"],
        "delay": base_decision["delay"],
        "dual_ten_percent_descriptive": queue_gain >= 10.0 and delay_gain >= 10.0,
        "policy_updates": 0,
        "training_authorized": False,
    }


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def analyze() -> Dict[str, Any]:
    from scripts import analyze_b28_network_coordinated_behavior_prior as base_analysis

    base_analysis.EXPECTED_SAMPLES = 240
    base_decision = base_analysis.analyze(OUT)
    pair_rows = _read_csv(OUT / "pair_results.csv")
    seed_rows = _read_csv(OUT / "seed_summary.csv")
    decision = gate_from_rows(base_decision, pair_rows, seed_rows)
    temporary = OUT / "decision.json.tmp"
    temporary.write_text(json.dumps(decision, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(OUT / "decision.json")
    report = f"""# H23 required-green-time action-relevance result

## Decision

`{decision['decision']}`

All {decision['pairs']} registered pairs were retained. The fused action changed
at least one intersection in {decision['changed_pairs']}/15 pairs; the median was
{decision['median_changed_intersections']:.1f} changed intersections.

| Metric | PPO | PPO + required-green-time rank | Improvement |
|---|---:|---:|---:|
| Mean network stopped count | {decision['queue']['baseline_mean']:.6f} | {decision['queue']['candidate_mean']:.6f} | {decision['queue']['improvement_percent']:.3f}% |
| Dimensionless lane speed-loss delay | {decision['delay']['baseline_mean']:.6f} | {decision['delay']['candidate_mean']:.6f} | {decision['delay']['improvement_percent']:.3f}% |

Dual-metric wins occurred on {decision['seed_dual_wins']}/3 seeds. The paired
median improvements were {decision['queue']['paired_median_improvement_percent']:.3f}%
for queue and {decision['delay']['paired_median_improvement_percent']:.3f}% for
delay. The independent dual 10% benchmark was
**{'met' if decision['dual_ten_percent_descriptive'] else 'not met'}**.

## Frozen gate

```json
{json.dumps(decision['conditions'], indent=2)}
```

H23 is a controlled-synthetic, fixed-route short-horizon action-relevance test.
It is not policy training, field validation, or evidence of algorithm optimality.
"""
    (OUT / "summary_report.md").write_text(report, encoding="utf-8")
    return decision


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
