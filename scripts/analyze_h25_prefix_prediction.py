"""Frozen H25 descriptive gates; no fitting, dropping seeds or significance claims."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h25_prefix_behavior_control import assert_hashes, out, save, name


def gain(baseline: float, candidate: float) -> float:
    if baseline <= 0:
        raise ValueError("nonpositive denominator cannot support relative improvement")
    return 100.0 * (baseline - candidate) / baseline


def prediction_gate(rows: list[dict[str, Any]], engineering: bool) -> dict[str, Any]:
    count = sum(r["service_n"] for r in rows)
    queue_count = sum(r["queue_n"] for r in rows)
    neutral = sum(r["neutral_service_abs_error_sum"] for r in rows) / count
    prefix = sum(r["prefix_service_abs_error_sum"] for r in rows) / count
    neutral_queue = sum(r["neutral_queue_abs_error_sum"] for r in rows) / queue_count
    prefix_queue = sum(r["prefix_queue_abs_error_sum"] for r in rows) / queue_count
    improvement = gain(neutral, prefix)
    checks = {"engineering": engineering, "two_frozen_seeds": [r["seed"] for r in rows] == [1611, 1612],
        "coverage_each_seed": all(r["service_n"] >= 100 and r["owner_n"] >= 8 for r in rows),
        "service_mae_gain_at_least_5pct": improvement >= 5.0,
        "service_not_worse_either_seed": all(r["prefix_service_mae"] <= r["neutral_service_mae"] for r in rows),
        "physical_queue_mae_not_worse": prefix_queue <= neutral_queue}
    return {"passed": all(checks.values()), "checks": checks,
        "decision": "PASS_H25_PREDICTION_ONLY" if all(checks.values()) else "FAIL_H25_CLOSE_V1",
        "service_n": count, "queue_n": queue_count, "neutral_service_mae": neutral,
        "prefix_service_mae": prefix, "service_mae_gain_pct": improvement,
        "neutral_queue_mae": neutral_queue, "prefix_queue_mae": prefix_queue,
        "control_screen_authorized_pending_independent_audit": all(checks.values()),
        "training_authorized": False, "formal_validation_authorized": False,
        "control_benefit_established": False}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_prediction() -> dict[str, Any]:
    directory = out("prediction")
    registration = json.loads((directory / "registration.json").read_text())
    assert_hashes(registration)
    engineering = json.loads((directory / "decision.json").read_text())["passed"]
    summaries: list[dict[str, Any]] = []
    for spec in registration["runs"]:
        run = ROOT / spec["output_dir"]
        runtime = json.loads((run / "runtime.json").read_text())
        owners = runtime["owner"]
        count, qcount, owners_used = 0, 0, set()
        sn, sp, qn, qp = 0.0, 0.0, 0.0, 0.0
        for line in (run / "forecasts.jsonl").read_text().splitlines():
            row = json.loads(line)
            for lane, eligible in enumerate(row["eligible"]):
                if eligible:
                    count += 1
                    owners_used.add(owners[lane])
                    sn += abs(row["neutral_service"][lane] - row["actual_service"][lane])
                    sp += abs(row["prefix_service"][lane] - row["actual_service"][lane])
                if owners[lane] >= 0 and row["initial_queue"][lane] > 0:
                    qcount += 1
                    qn += abs(row["neutral_queue"][lane] - row["actual_queue"][lane])
                    qp += abs(row["prefix_queue"][lane] - row["actual_queue"][lane])
        if not count or not qcount:
            raise RuntimeError("no eligible prediction data; cannot promote")
        summaries.append({"seed": spec["seed"], "service_n": count, "owner_n": len(owners_used),
            "queue_n": qcount, "neutral_service_abs_error_sum": sn, "prefix_service_abs_error_sum": sp,
            "neutral_queue_abs_error_sum": qn, "prefix_queue_abs_error_sum": qp,
            "neutral_service_mae": sn / count, "prefix_service_mae": sp / count,
            "service_mae_gain_pct": gain(sn, sp), "neutral_queue_mae": qn / qcount,
            "prefix_queue_mae": qp / qcount})
    write_csv(directory / "prediction_by_seed.csv", summaries)
    decision = prediction_gate(summaries, engineering)
    save(directory / "prediction_gate_decision.json", decision)
    return decision


def analyze_screen() -> dict[str, Any]:
    directory = out("screen")
    registration = json.loads((directory / "registration.json").read_text())
    assert_hashes(registration)
    records, pairs = [], []
    for spec in registration["runs"]:
        r = json.loads((ROOT / spec["output_dir"] / "runtime.json").read_text())
        records.append({"seed": spec["seed"], "method": spec["method"],
            "physical_queue": r["physical_queue"], "dimensionless_delay": r["common"]["delay"],
            "legacy_queue_proxy": r["common"]["queue"], "travel_time": r["travel_time"],
            "throughput": r["throughput"], "collisions": r["collisions"], "teleports": r["teleports"]})
    for seed in (1621, 1622, 1623):
        b = next(r for r in records if r["seed"] == seed and r["method"] == "neutral_nmpc")
        c = next(r for r in records if r["seed"] == seed and r["method"] == "prefix_behavior_nmpc")
        pairs.append({"seed": seed, "physical_queue_gain_pct": gain(b["physical_queue"], c["physical_queue"]),
            "delay_gain_pct": gain(b["dimensionless_delay"], c["dimensionless_delay"]),
            "travel_time_gain_pct": gain(b["travel_time"], c["travel_time"]),
            "throughput_gain_pct": -gain(b["throughput"], c["throughput"]),
            "safety_passed": c["collisions"] == 0 and c["teleports"] <= b["teleports"]})
    means = {method: {field: sum(r[field] for r in records if r["method"] == method) / 3
        for field in ("physical_queue", "dimensionless_delay", "legacy_queue_proxy", "travel_time", "throughput")}
        for method in ("neutral_nmpc", "prefix_behavior_nmpc")}
    b, c = means["neutral_nmpc"], means["prefix_behavior_nmpc"]
    gains = {field: gain(b[field], c[field]) * (-1 if field == "throughput" else 1) for field in b}
    wins = sum(p["physical_queue_gain_pct"] > 0 and p["delay_gain_pct"] > 0 for p in pairs)
    checks = {"engineering": json.loads((directory / "decision.json").read_text())["passed"],
        "queue_gain_at_least_2pct": gains["physical_queue"] >= 2,
        "delay_gain_at_least_2pct": gains["dimensionless_delay"] >= 2,
        "dual_seed_wins_at_least_two": wins >= 2, "safety_all_seeds": all(p["safety_passed"] for p in pairs),
        "throughput_guardrail": gains["throughput"] >= -2, "travel_guardrail": gains["travel_time"] >= -2}
    decision = {"passed": all(checks.values()), "checks": checks, "means": means, "gains_pct": gains,
        "dual_seed_wins": wins, "decision": "PASS_H25_SHORT_SCREEN_ONLY" if all(checks.values()) else "FAIL_H25_CLOSE_V1",
        "formal_validation_authorized": False, "training_authorized": False}
    write_csv(directory / "screen_by_seed.csv", records)
    write_csv(directory / "paired_screen.csv", pairs)
    save(directory / "screen_gate_decision.json", decision)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prediction", "screen"), default="prediction")
    args = parser.parse_args()
    print(json.dumps(analyze_prediction() if args.stage == "prediction" else analyze_screen()))
