#!/usr/bin/env python3
"""Independently recompute retained H24 screen arithmetic with standard library."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "outputs/behavior_signal_summary/dbh_h24/screen_v1_recovery1"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    reg = json.loads((DIRECTORY / "registration.json").read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}
    for path, expected in reg["hashes"].items():
        checks["hash:" + path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    records: dict[tuple[str, int], dict[str, Any]] = {}
    initial_hashes: dict[tuple[str, int], str] = {}
    for spec in reg["runs"]:
        path = ROOT / spec["output_dir"]
        raw = read_csv(path / "decisions.csv")
        runtime = json.loads((path / "runtime.json").read_text(encoding="utf-8"))
        checks[spec["run_name"] + ":samples"] = len(raw) == 180
        checks[spec["run_name"] + ":times"] = [float(r["time"]) for r in raw] == list(range(10, 1801, 10))
        item = {k: mean(float(v[k]) for v in raw) for k in ("queue", "delay")}
        item.update({k: runtime[k] for k in ("travel_time", "throughput")})
        for key in ("collisions", "teleports"):
            counters = [int(row[key + "_cumulative"]) for row in raw]
            checks[spec["run_name"] + ":" + key + "_counter_matches"] = counters[-1] == runtime[key]
            checks[spec["run_name"] + ":" + key + "_monotone"] = counters[0] >= 0 and all(
                a <= b for a, b in zip(counters, counters[1:]))
            item[key] = counters[-1]
        records[spec["method"], spec["seed"]] = item
        initial_hashes[spec["method"], spec["seed"]] = runtime["initial_state_hash"]
        checks[spec["run_name"] + ":joint_actions"] = all(len(actions) == 16 and
            all(isinstance(a, int) and 0 <= a < 4 for a in actions)
            for actions in (json.loads(row["joint_action"]) for row in raw))
        checks[spec["run_name"] + ":signal_only"] = all(runtime["boundaries"].values())
        checks[spec["run_name"] + ":routes"] = runtime["route_mismatches"] == 0
        checks[spec["run_name"] + ":updates"] = runtime["optimizer_steps"] == 0
        checks[spec["run_name"] + ":duration"] = runtime["world_steps"] == 3600
    seeds = (1601, 1602, 1603)
    metrics = ("queue", "delay", "travel_time", "throughput")
    methods = ("maxpressure", "neutral_nmpc", "behavior_nmpc")
    checks["matrix"] = set(records) == {(m, s) for m in methods for s in seeds}
    for seed in seeds:
        checks[f"initial_state_seed:{seed}"] = len({initial_hashes[m, seed] for m in methods}) == 1
    aggregates = {m: {k: mean(records[m, s][k] for s in seeds) for k in metrics} for m in methods}
    for row in read_csv(DIRECTORY / "summary_by_seed.csv"):
        for key in metrics:
            checks[f"seed_csv:{row['method']}:{row['seed']}:{key}"] = abs(
                float(row[key]) - records[row["method"], int(row["seed"])][key]) < 1e-8
    for row in read_csv(DIRECTORY / "summary_mean_std.csv"):
        for key in metrics:
            checks[f"mean_csv:{row['method']}:{key}"] = abs(float(row[key + "_mean"]) - aggregates[row["method"]][key]) < 1e-8
            checks[f"std_csv:{row['method']}:{key}"] = abs(float(row[key + "_std"]) -
                stdev(records[row["method"], s][key] for s in seeds)) < 1e-8
    for row in read_csv(DIRECTORY / "paired_effects.csv"):
        c, b, seed = row["candidate"], row["baseline"], int(row["seed"])
        for key in metrics:
            difference = records[c, seed][key] - records[b, seed][key]
            benefit = -100 * difference / records[b, seed][key] * (-1 if key == "throughput" else 1)
            checks[f"pair_difference:{c}:{b}:{seed}:{key}"] = abs(float(row[key + "_candidate_minus_baseline"]) - difference) < 1e-8
            checks[f"pair_gain:{c}:{b}:{seed}:{key}"] = abs(float(row[key + "_gain_pct"]) - benefit) < 1e-8
    for row in read_csv(DIRECTORY / "aggregate_effects.csv"):
        c, b = row["candidate"], row["baseline"]
        for key in metrics:
            benefit = (1 - aggregates[c][key] / aggregates[b][key]) * 100 * (-1 if key == "throughput" else 1)
            checks[f"aggregate_gain:{c}:{b}:{key}"] = abs(float(row[key + "_aggregate_gain_pct"]) - benefit) < 1e-8
            paired = [(1 - records[c, s][key] / records[b, s][key]) * 100 * (-1 if key == "throughput" else 1) for s in seeds]
            checks[f"aggregate_std:{c}:{b}:{key}"] = abs(float(row[key + "_paired_gain_std"]) - stdev(paired)) < 1e-8
        wins = sum(all(records[c, s][k] < records[b, s][k] for k in ("queue", "delay")) for s in seeds)
        checks[f"wins:{c}:{b}"] = int(row["dual_primary_seed_wins"]) == wins
    c, n, mp = (aggregates[m] for m in ("behavior_nmpc", "neutral_nmpc", "maxpressure"))
    engineering = json.loads((DIRECTORY / "decision.json").read_text(encoding="utf-8"))["passed"]
    predicates = {
        "engineering_integrity": engineering,
        "queue_gain_ge_2_pct_vs_neutral": 100 * (1 - c["queue"] / n["queue"]) >= 2,
        "delay_gain_ge_2_pct_vs_neutral": 100 * (1 - c["delay"] / n["delay"]) >= 2,
        "paired_dual_wins_ge_2_of_3": sum(all(records["behavior_nmpc", s][k] < records["neutral_nmpc", s][k]
            for k in ("queue", "delay")) for s in seeds) >= 2,
        "no_extra_collisions_or_teleports_any_seed": all(records["behavior_nmpc", s][k] <= records[b, s][k]
            for b in ("maxpressure", "neutral_nmpc") for s in seeds for k in ("collisions", "teleports")),
        "aggregate_throughput_loss_le_2_pct_vs_neutral": 100 * (c["throughput"] / n["throughput"] - 1) >= -2,
        "aggregate_travel_time_increase_le_2_pct_vs_neutral": 100 * (c["travel_time"] / n["travel_time"] - 1) <= 2,
        "queue_not_worse_than_mp": c["queue"] <= mp["queue"],
        "delay_not_worse_than_mp": c["delay"] <= mp["delay"],
    }
    decision = json.loads((DIRECTORY / "screen_gate_decision.json").read_text(encoding="utf-8"))
    checks["all_gate_predicates_independently_reproduced"] = predicates == decision["predicates"]
    checks["gate_decision"] = all(predicates.values()) == decision["screen_gate_passed"]
    passed = all(checks.values())
    result = {"passed": passed, "check_count": len(checks), "checks": checks,
        "screen_gate_passed": all(predicates.values()), "policy_training_authorized": False,
        "final_acceptance_met": False, "optimality_established": False,
        "raw_artifact_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for r in reg["runs"] for p in (ROOT / r["output_dir"]).glob("*.csv")}}
    (DIRECTORY / "independent_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"passed": passed, "checks": len(checks), "screen_gate_passed": all(predicates.values()),
        "failed_checks": [k for k, v in checks.items() if not v]}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
