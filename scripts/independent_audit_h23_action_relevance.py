#!/usr/bin/env python3
"""Independent raw-artifact audit for H23."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h23/required_green_time_action_relevance_v1"
EXPECTED_ROWS = 240


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline * 100.0


def read_timeseries(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "rows": len(rows),
        "queue": statistics.mean(float(row["queue"]) for row in rows),
        "delay": statistics.mean(float(row["lane_delay_mean"]) for row in rows),
    }


def action_signature(preaction: Dict[str, Any]) -> List[Dict[str, Any]]:
    keys = (
        "rank", "intersection_id", "logits", "prior", "adjusted_logits",
        "baseline_action", "candidate_action", "action_changed", "phase_services",
    )
    return [{key: item[key] for key in keys} for item in preaction["action_diagnostics"]]


def audit() -> Dict[str, Any]:
    registration = json.loads((OUT / "registration.json").read_text(encoding="utf-8"))
    published = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))
    hashes_match = all(
        (ROOT / relative).is_file() and sha256(ROOT / relative) == expected
        for relative, expected in registration["fixed_hashes"].items()
    )
    staged_match = True
    groups: Dict[Tuple[int, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    raw_metric_match = True
    for spec in registration["runs"]:
        for filename, expected in spec["checkpoint_files"].items():
            path = ROOT / spec["policy_output_dir"] / "model" / filename
            staged_match = staged_match and path.is_file() and sha256(path) == expected
        run_dir = ROOT / spec["output_dir"]
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        series = read_timeseries(run_dir / "timeseries.csv")
        raw_metric_match = raw_metric_match and series["rows"] == EXPECTED_ROWS
        raw_metric_match = raw_metric_match and abs(series["queue"] - float(result["queue_mean"])) < 1e-12
        raw_metric_match = raw_metric_match and abs(series["delay"] - float(result["delay_mean"])) < 1e-12
        preaction = json.loads((run_dir / "preaction.json").read_text(encoding="utf-8"))
        result["preaction"] = preaction
        groups[(int(result["simulator_seed"]), int(result["decision_time"]))][str(result["branch"])] = result

    pair_rows: List[Dict[str, Any]] = []
    integrity = len(groups) == 15
    safety = True
    for (seed, decision_time), pair in sorted(groups.items()):
        integrity = integrity and set(pair) == {"baseline", "candidate"}
        baseline = pair["baseline"]
        candidate = pair["candidate"]
        state_match = baseline["state_hash"] == candidate["state_hash"]
        diagnostics_match = action_signature(baseline["preaction"]) == action_signature(candidate["preaction"])
        boundaries = all(
            item["samples"] == EXPECTED_ROWS
            and item["only_signal_control"]
            and item["disable_route_guidance"]
            and item["disable_reroute"]
            and item["disable_dynamic_assignment"]
            and not item["behavior_reward_enabled"]
            and item["route_mismatch_count"] == 0
            for item in (baseline, candidate)
        )
        integrity = integrity and state_match and diagnostics_match and boundaries
        pair_safety = (
            candidate["teleport_starts"] <= baseline["teleport_starts"]
            and candidate["collisions"] <= baseline["collisions"]
        )
        safety = safety and pair_safety
        pair_rows.append({
            "seed": seed,
            "decision_time": decision_time,
            "changed": int(candidate["changed_intersections"]),
            "baseline_queue": float(baseline["queue_mean"]),
            "candidate_queue": float(candidate["queue_mean"]),
            "baseline_delay": float(baseline["delay_mean"]),
            "candidate_delay": float(candidate["delay_mean"]),
            "baseline_throughput": int(baseline["throughput"]),
            "candidate_throughput": int(candidate["throughput"]),
            "safety": pair_safety,
        })

    baseline_queue = statistics.mean(row["baseline_queue"] for row in pair_rows)
    candidate_queue = statistics.mean(row["candidate_queue"] for row in pair_rows)
    baseline_delay = statistics.mean(row["baseline_delay"] for row in pair_rows)
    candidate_delay = statistics.mean(row["candidate_delay"] for row in pair_rows)
    queue_gain = improvement(baseline_queue, candidate_queue)
    delay_gain = improvement(baseline_delay, candidate_delay)
    queue_median = statistics.median(improvement(row["baseline_queue"], row["candidate_queue"]) for row in pair_rows)
    delay_median = statistics.median(improvement(row["baseline_delay"], row["candidate_delay"]) for row in pair_rows)
    seed_dual_wins = 0
    throughput_worse = 0
    for seed in (1501, 1502, 1503):
        rows = [row for row in pair_rows if row["seed"] == seed]
        bq = statistics.mean(row["baseline_queue"] for row in rows)
        cq = statistics.mean(row["candidate_queue"] for row in rows)
        bd = statistics.mean(row["baseline_delay"] for row in rows)
        cd = statistics.mean(row["candidate_delay"] for row in rows)
        seed_dual_wins += cq < bq and cd < bd
        throughput_worse += statistics.mean(row["candidate_throughput"] for row in rows) < statistics.mean(row["baseline_throughput"] for row in rows)
    changed_pairs = sum(row["changed"] > 0 for row in pair_rows)
    median_changed = statistics.median(row["changed"] for row in pair_rows)
    conditions = {
        "integrity_and_safety": integrity and safety,
        "changed_pairs_at_least_10": changed_pairs >= 10,
        "median_changed_intersections_at_least_4": median_changed >= 4,
        "queue_gain_at_least_2_percent": queue_gain >= 2,
        "delay_gain_at_least_2_percent": delay_gain >= 2,
        "dual_metric_seed_wins_at_least_2": seed_dual_wins >= 2,
        "positive_paired_medians": queue_median > 0 and delay_median > 0,
        "throughput_worse_in_at_most_one_seed": throughput_worse <= 1,
    }
    numeric_match = all((
        abs(queue_gain - float(published["queue"]["improvement_percent"])) < 1e-12,
        abs(delay_gain - float(published["delay"]["improvement_percent"])) < 1e-12,
        abs(queue_median - float(published["queue"]["paired_median_improvement_percent"])) < 1e-12,
        abs(delay_median - float(published["delay"]["paired_median_improvement_percent"])) < 1e-12,
        changed_pairs == int(published["changed_pairs"]),
        median_changed == float(published["median_changed_intersections"]),
        seed_dual_wins == int(published["seed_dual_wins"]),
        conditions == published["conditions"],
    ))
    passed_audit = hashes_match and staged_match and raw_metric_match and integrity and numeric_match
    result = {
        "decision": "PASS_INDEPENDENT_H23_AUDIT" if passed_audit else "FAIL_INDEPENDENT_H23_AUDIT",
        "passed": passed_audit,
        "scientific_decision_reproduced": "FAIL_H23_CLOSE_REQUIRED_GREEN_TIME_FUSION",
        "fixed_hashes_match": hashes_match,
        "staged_checkpoints_match": staged_match,
        "raw_metrics_match_results": raw_metric_match,
        "pair_integrity": integrity,
        "safety_passed": safety,
        "pairs": len(pair_rows),
        "changed_pairs": changed_pairs,
        "median_changed_intersections": median_changed,
        "queue_improvement_percent": queue_gain,
        "delay_improvement_percent": delay_gain,
        "seed_dual_wins": seed_dual_wins,
        "conditions": conditions,
        "published_values_match": numeric_match,
        "training_authorized": False,
    }
    audit_dir = OUT / "independent_audit"
    audit_dir.mkdir(exist_ok=False)
    (audit_dir / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
