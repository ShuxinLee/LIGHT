#!/usr/bin/env python3
"""Descriptive analysis of the frozen H24 screen, without tuning or simulation."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "outputs/behavior_signal_summary/dbh_h24/screen_v1_recovery1"
METHODS = ("maxpressure", "neutral_nmpc", "behavior_nmpc")
SEEDS = (1601, 1602, 1603)
METRICS = ("queue", "delay", "travel_time", "throughput")


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gain(baseline: float, candidate: float) -> float:
    if not np.isfinite([baseline, candidate]).all() or baseline <= 0:
        raise ValueError("finite positive comparison baseline required")
    return 100.0 * (baseline - candidate) / baseline


def calculate_gates(aggregates: dict[str, dict[str, float]],
                    pairs: list[dict[str, Any]], engineering_passed: bool) -> dict[str, bool]:
    behavior, neutral, mp = (aggregates[k] for k in ("behavior_nmpc", "neutral_nmpc", "maxpressure"))
    main_pairs = [p for p in pairs if p["comparison"] == "behavior_nmpc_vs_neutral_nmpc"]
    return {
        "engineering_integrity": engineering_passed,
        "queue_gain_ge_2_pct_vs_neutral": gain(neutral["queue"], behavior["queue"]) >= 2.0,
        "delay_gain_ge_2_pct_vs_neutral": gain(neutral["delay"], behavior["delay"]) >= 2.0,
        "paired_dual_wins_ge_2_of_3": sum(p["dual_primary_win"] for p in main_pairs) >= 2,
        "no_extra_collisions_or_teleports_any_seed": all(p["safety_pass"] for p in pairs
            if p["candidate"] == "behavior_nmpc"),
        "aggregate_throughput_loss_le_2_pct_vs_neutral":
            -gain(neutral["throughput"], behavior["throughput"]) >= -2.0,
        "aggregate_travel_time_increase_le_2_pct_vs_neutral":
            gain(neutral["travel_time"], behavior["travel_time"]) >= -2.0,
        "queue_not_worse_than_mp": behavior["queue"] <= mp["queue"],
        "delay_not_worse_than_mp": behavior["delay"] <= mp["delay"],
    }


def main() -> None:
    registration = json.loads((DIRECTORY / "registration.json").read_text(encoding="utf-8"))
    expected = {(m, s) for m in METHODS for s in SEEDS}
    if {(r["method"], r["seed"]) for r in registration["runs"]} != expected or len(registration["runs"]) != 9:
        raise RuntimeError("registered screen matrix mismatch")
    hashes = registration["hashes"]
    for path, value in hashes.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != value:
            raise RuntimeError(f"frozen hash changed: {path}")
    rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    for spec in registration["runs"]:
        path = ROOT / spec["output_dir"]
        status = json.loads((path / "status.json").read_text(encoding="utf-8"))
        if status["status"] not in ("COMPLETED", "FAILED"):
            raise RuntimeError("screen still active; no interim efficacy analysis")
        runtime = json.loads((path / "runtime.json").read_text(encoding="utf-8"))
        with (path / "decisions.csv").open(encoding="utf-8") as handle:
            raw = list(csv.DictReader(handle))
        if len(raw) != 180 or [float(v["time"]) for v in raw] != list(range(10, 1801, 10)):
            raise RuntimeError("raw common samples do not match frozen physical boundaries")
        values = {k: float(np.mean([float(v[k]) for v in raw])) for k in ("queue", "delay")}
        for k in values:
            if abs(values[k] - runtime["common"][k]) > 1e-7:
                raise RuntimeError(f"raw arithmetic mismatch: {spec['run_name']}/{k}")
        values.update({k: float(runtime[k]) for k in ("travel_time", "throughput")})
        if not np.isfinite(list(values.values())).all():
            raise RuntimeError("nonfinite raw result; preserve failure, no synthetic replacement")
        rows.append({"run_name": spec["run_name"], "method": spec["method"], "seed": spec["seed"],
            "status": status["status"], **values, "collisions": runtime["collisions"],
            "teleports": runtime["teleports"], "samples": len(raw),
            "actual_departures": len(runtime["departure_records"]),
            "optimizer_steps": runtime["optimizer_steps"],
            "requested_route_sha256": runtime["requested_route_file_sha256"],
            "queue_definition": "legacy_detected_waiting_history_count_per_intersection",
            "delay_definition": "dimensionless_incoming_road_mean_lane_speed_loss",
            "source": (path / "decisions.csv").relative_to(ROOT).as_posix()})
        if spec["method"] != "maxpressure":
            lines = [json.loads(line) for line in (path / "planner_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()]
            if len(lines) != 180:
                raise RuntimeError("planner decision coverage mismatch")
            diagnostic_rows.append({"method": spec["method"], "seed": spec["seed"],
                "decisions": len(lines), "mean_inference_seconds": float(np.mean([v["inference_seconds"] for v in lines])),
                "max_conservation_error": max(v["model_conservation_error"] for v in lines),
                "max_new_capacity_excess": max(v["model_new_capacity_excess"] for v in lines),
                "max_reward_algebra_error": max(v["reward_algebra_error"] for v in lines),
                "unknown_stopped_type_observations": sum(v["unknown_stopped_types"] for v in lines),
                "mean_accepted_coordinate_changes": float(np.mean([v["accepted_coordinate_changes"] for v in lines])),
                "future_demand_access": any(v["future_departure_or_trajectory_access"] for v in lines)})
    aggregate_rows: list[dict[str, Any]] = []
    means: dict[str, dict[str, float]] = {}
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        means[method] = {k: float(np.mean([r[k] for r in group])) for k in METRICS}
        row = {"method": method, "n_seeds": len(group)}
        for key in METRICS:
            row[key + "_mean"] = means[method][key]
            row[key + "_std"] = float(np.std([r[key] for r in group], ddof=1))
        aggregate_rows.append(row)
    pairs: list[dict[str, Any]] = []
    comparisons = [("behavior_nmpc", "neutral_nmpc"), ("behavior_nmpc", "maxpressure"), ("neutral_nmpc", "maxpressure")]
    for candidate, baseline in comparisons:
        for seed in SEEDS:
            a = next(r for r in rows if r["method"] == candidate and r["seed"] == seed)
            b = next(r for r in rows if r["method"] == baseline and r["seed"] == seed)
            pair = {"comparison": f"{candidate}_vs_{baseline}", "candidate": candidate,
                "baseline": baseline, "seed": seed}
            for k in METRICS:
                pair[k + "_candidate_minus_baseline"] = a[k] - b[k]
                pair[k + "_gain_pct"] = gain(b[k], a[k]) * (-1 if k == "throughput" else 1)
            pair["dual_primary_win"] = a["queue"] < b["queue"] and a["delay"] < b["delay"]
            pair["safety_pass"] = a["collisions"] <= b["collisions"] and a["teleports"] <= b["teleports"]
            pairs.append(pair)
    effects = []
    for candidate, baseline in comparisons:
        selection = [p for p in pairs if p["candidate"] == candidate and p["baseline"] == baseline]
        effect = {"comparison": f"{candidate}_vs_{baseline}", "candidate": candidate, "baseline": baseline,
            "n_seeds": 3, "dual_primary_seed_wins": sum(v["dual_primary_win"] for v in selection)}
        for key in METRICS:
            effect[key + "_aggregate_gain_pct"] = gain(means[baseline][key], means[candidate][key]) * (-1 if key == "throughput" else 1)
            effect[key + "_paired_gain_std"] = float(np.std([v[key + "_gain_pct"] for v in selection], ddof=1))
        effects.append(effect)
    engineering = json.loads((DIRECTORY / "decision.json").read_text(encoding="utf-8"))
    predicates = calculate_gates(means, pairs, engineering["passed"])
    passed = all(predicates.values())
    decision = {"decision": "PASS_H24_SCREEN_PENDING_INDEPENDENT_AUDIT" if passed else "FAIL_H24_CLOSE_V1",
        "predicates": predicates, "screen_gate_passed": passed, "independent_audit_required": True,
        "policy_training_authorized": False, "formal_validation_authorized": False,
        "actual_queue_dual_ten_percent_certified": False, "optimality_established": False,
        "limitations": ["legacy waiting-history queue proxy", "dimensionless delay", "n=3 exploratory seeds",
            "perfect synthetic style identification", "truncated current-observation model", "strongest baseline unresolved"]}
    save_csv(DIRECTORY / "summary_by_seed.csv", rows)
    save_csv(DIRECTORY / "summary_mean_std.csv", aggregate_rows)
    save_csv(DIRECTORY / "paired_effects.csv", pairs)
    save_csv(DIRECTORY / "aggregate_effects.csv", effects)
    save_csv(DIRECTORY / "model_diagnostics.csv", diagnostic_rows)
    (DIRECTORY / "screen_gate_decision.json").write_text(json.dumps(decision, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"decision": decision, "effects": effects}, allow_nan=False))


if __name__ == "__main__":
    main()
