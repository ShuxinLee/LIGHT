#!/usr/bin/env python3
"""Analyze the frozen B28 paired network counterfactual validation."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/b28_network_coordinated_behavior_prior/counterfactual_v1"
EXPECTED_SAMPLES = 120


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def improvement(baseline: float, candidate: float) -> float:
    if baseline == 0:
        return 0.0 if candidate == 0 else float("-inf")
    return (baseline - candidate) / baseline * 100.0


def signal_integrity(timeseries_path: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    with timeseries_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "time": float(row["time"]),
                "states": json.loads(row["signal_states"]),
            })
    direct_green_changes = 0
    completed_yellow_lengths: List[int] = []
    if rows:
        for rank in range(len(rows[0]["states"])):
            yellow_count = 0
            previous = rows[0]["states"][rank]
            for row in rows:
                current = row["states"][rank]
                previous_green = "y" not in previous.lower() and any(char in previous for char in "Gg")
                current_green = "y" not in current.lower() and any(char in current for char in "Gg")
                if previous_green and current_green and previous != current:
                    direct_green_changes += 1
                if "y" in current.lower():
                    yellow_count += 1
                elif yellow_count:
                    completed_yellow_lengths.append(yellow_count)
                    yellow_count = 0
                previous = current
    return {
        "rows": len(rows),
        "direct_green_changes": direct_green_changes,
        "completed_yellow_lengths": completed_yellow_lengths,
        "yellow_duration_ok": all(length == 6 for length in completed_yellow_lengths),
    }


def _read_results(registration: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    for spec in registration["runs"]:
        path = ROOT / spec["output_dir"] / "result.json"
        if not path.exists():
            raise FileNotFoundError(f"missing result: {path}")
        results[spec["run_name"]] = json.loads(path.read_text(encoding="utf-8"))
    return results


def _action_signature(preaction: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            key: item[key]
            for key in ("rank", "intersection_id", "logits", "prior", "adjusted_logits", "baseline_action", "candidate_action", "action_changed", "phase_services")
        }
        for item in preaction["action_diagnostics"]
    ]


def analyze(root: Path = OUT) -> Dict[str, Any]:
    registration = json.loads((root / "registration.json").read_text(encoding="utf-8"))
    results = _read_results(registration)
    groups: Dict[Tuple[int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    specs_by_name = {item["run_name"]: item for item in registration["runs"]}
    for name, result in results.items():
        key = (int(result["simulator_seed"]), int(result["decision_time"]))
        groups[key][result["branch"]] = result
    if len(groups) != 15 or any(set(pair) != {"baseline", "candidate"} for pair in groups.values()):
        raise RuntimeError("expected 15 complete baseline/candidate pairs")

    pair_rows: List[Dict[str, Any]] = []
    all_integrity = True
    safety_ok = True
    for (seed, decision_time), pair in sorted(groups.items()):
        baseline = pair["baseline"]
        candidate = pair["candidate"]
        baseline_spec = specs_by_name[baseline["run_name"]]
        candidate_spec = specs_by_name[candidate["run_name"]]
        baseline_pre = json.loads((ROOT / baseline_spec["output_dir"] / "preaction.json").read_text(encoding="utf-8"))
        candidate_pre = json.loads((ROOT / candidate_spec["output_dir"] / "preaction.json").read_text(encoding="utf-8"))
        baseline_signal = signal_integrity(ROOT / baseline_spec["output_dir"] / "timeseries.csv")
        candidate_signal = signal_integrity(ROOT / candidate_spec["output_dir"] / "timeseries.csv")
        state_match = baseline_pre["state_hash"] == candidate_pre["state_hash"]
        action_diagnostics_match = _action_signature(baseline_pre) == _action_signature(candidate_pre)
        samples_ok = baseline["samples"] == candidate["samples"] == EXPECTED_SAMPLES
        boundaries_ok = all(
            item["only_signal_control"]
            and item["disable_route_guidance"]
            and item["disable_reroute"]
            and item["disable_dynamic_assignment"]
            and not item["behavior_reward_enabled"]
            and item["route_mismatch_count"] == 0
            for item in (baseline, candidate)
        )
        transitions_ok = all(
            item["rows"] == EXPECTED_SAMPLES
            and item["direct_green_changes"] == 0
            and item["yellow_duration_ok"]
            for item in (baseline_signal, candidate_signal)
        )
        integrity = state_match and action_diagnostics_match and samples_ok and boundaries_ok and transitions_ok
        all_integrity = all_integrity and integrity
        pair_safety = candidate["teleport_starts"] <= baseline["teleport_starts"] and candidate["collisions"] <= baseline["collisions"]
        safety_ok = safety_ok and pair_safety
        queue_gain = improvement(float(baseline["queue_mean"]), float(candidate["queue_mean"]))
        delay_gain = improvement(float(baseline["delay_mean"]), float(candidate["delay_mean"]))
        pair_rows.append({
            "simulator_seed": seed,
            "checkpoint_seed": baseline["checkpoint_seed"],
            "decision_time": decision_time,
            "changed_intersections": candidate["changed_intersections"],
            "state_match": state_match,
            "action_diagnostics_match": action_diagnostics_match,
            "samples_ok": samples_ok,
            "boundaries_ok": boundaries_ok,
            "transitions_ok": transitions_ok,
            "integrity_pass": integrity,
            "baseline_queue": baseline["queue_mean"],
            "candidate_queue": candidate["queue_mean"],
            "queue_improvement_percent": queue_gain,
            "baseline_delay": baseline["delay_mean"],
            "candidate_delay": candidate["delay_mean"],
            "delay_improvement_percent": delay_gain,
            "baseline_throughput": baseline["throughput"],
            "candidate_throughput": candidate["throughput"],
            "baseline_teleports": baseline["teleport_starts"],
            "candidate_teleports": candidate["teleport_starts"],
            "baseline_collisions": baseline["collisions"],
            "candidate_collisions": candidate["collisions"],
            "safety_pass": pair_safety,
        })

    seed_rows: List[Dict[str, Any]] = []
    for seed in registration["simulator_seeds"]:
        rows = [row for row in pair_rows if row["simulator_seed"] == seed]
        baseline_queue = statistics.mean(row["baseline_queue"] for row in rows)
        candidate_queue = statistics.mean(row["candidate_queue"] for row in rows)
        baseline_delay = statistics.mean(row["baseline_delay"] for row in rows)
        candidate_delay = statistics.mean(row["candidate_delay"] for row in rows)
        seed_rows.append({
            "simulator_seed": seed,
            "pairs": len(rows),
            "changed_pairs": sum(row["changed_intersections"] > 0 for row in rows),
            "baseline_queue": baseline_queue,
            "candidate_queue": candidate_queue,
            "queue_improvement_percent": improvement(baseline_queue, candidate_queue),
            "baseline_delay": baseline_delay,
            "candidate_delay": candidate_delay,
            "delay_improvement_percent": improvement(baseline_delay, candidate_delay),
            "dual_metric_win": candidate_queue < baseline_queue and candidate_delay < baseline_delay,
        })

    global_baseline_queue = statistics.mean(row["baseline_queue"] for row in pair_rows)
    global_candidate_queue = statistics.mean(row["candidate_queue"] for row in pair_rows)
    global_baseline_delay = statistics.mean(row["baseline_delay"] for row in pair_rows)
    global_candidate_delay = statistics.mean(row["candidate_delay"] for row in pair_rows)
    queue_gain = improvement(global_baseline_queue, global_candidate_queue)
    delay_gain = improvement(global_baseline_delay, global_candidate_delay)
    queue_median = statistics.median(row["queue_improvement_percent"] for row in pair_rows)
    delay_median = statistics.median(row["delay_improvement_percent"] for row in pair_rows)
    seed_dual_wins = sum(row["dual_metric_win"] for row in seed_rows)
    changed_pairs = sum(row["changed_intersections"] > 0 for row in pair_rows)
    candidate_lower_means = global_candidate_queue < global_baseline_queue and global_candidate_delay < global_baseline_delay
    gate_passed = all_integrity and safety_ok and candidate_lower_means and seed_dual_wins >= 2 and queue_median > 0 and delay_median > 0
    decision_label = "PASS_B28_AUTHORIZE_SEPARATE_PPO_SMOKE_REGISTRATION" if gate_passed else "FAIL_B28_CLOSE_FIXED_BEHAVIOR_PRIOR_DIRECTION"

    def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(root / "pair_results.csv", pair_rows)
    write_csv(root / "seed_summary.csv", seed_rows)
    decision = {
        "experiment": registration["experiment"],
        "decision": decision_label,
        "passed": gate_passed,
        "integrity_passed": all_integrity,
        "safety_passed": safety_ok,
        "pairs": len(pair_rows),
        "changed_pairs": changed_pairs,
        "unchanged_pairs_retained": len(pair_rows) - changed_pairs,
        "seed_dual_wins": seed_dual_wins,
        "queue": {
            "baseline_mean": global_baseline_queue,
            "candidate_mean": global_candidate_queue,
            "improvement_percent": queue_gain,
            "paired_median_improvement_percent": queue_median,
        },
        "delay": {
            "baseline_mean": global_baseline_delay,
            "candidate_mean": global_candidate_delay,
            "improvement_percent": delay_gain,
            "paired_median_improvement_percent": delay_median,
        },
        "dual_ten_percent_descriptive": queue_gain >= 10.0 and delay_gain >= 10.0,
        "interpretation": (
            "B28 passed its frozen short-horizon counterfactual gate. This authorizes only a separately preregistered paired PPO smoke/screen."
            if gate_passed
            else "B28 failed its frozen short-horizon counterfactual gate. The fixed behavior-service prior direction is closed without PPO training."
        ),
    }
    atomic_json(root / "decision.json", decision)
    report = f"""# B28 network-coordinated behavior-service prior result

## Decision

`{decision_label}`

All 15 registered pairs were retained. Integrity: **{'PASS' if all_integrity else 'FAIL'}**. Safety guardrail: **{'PASS' if safety_ok else 'FAIL'}**. The frozen prior changed at least one intersection action in {changed_pairs}/15 pairs.

## Primary outcomes

| Metric | PPO | PPO + frozen prior | Improvement |
|---|---:|---:|---:|
| Mean network stopped count | {global_baseline_queue:.6f} | {global_candidate_queue:.6f} | {queue_gain:.3f}% |
| Dimensionless lane speed-loss delay | {global_baseline_delay:.6f} | {global_candidate_delay:.6f} | {delay_gain:.3f}% |

Dual-metric seed wins: {seed_dual_wins}/3. Paired median improvements across the 15 checkpoints were {queue_median:.3f}% for queue and {delay_median:.3f}% for delay. The dual 10% target is reported descriptively and was **{'met' if decision['dual_ten_percent_descriptive'] else 'not met'}**.

## Scope

This is a fresh 60 s paired counterfactual validation using fixed OD, departure times, route paths, PPO checkpoints, reward, and phase action space. It is not policy training and does not establish global algorithm optimality.
"""
    (root / "summary_report.md").write_text(report, encoding="utf-8")
    return decision


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
