"""Independent raw-label arithmetic audit using only the Python standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8)


def main(stage: str) -> dict[str, Any]:
    directory = ROOT / "outputs/behavior_signal_summary/dbh_h25" / f"{stage}_v1"
    registration = read(directory / "registration.json")
    checks = {"hash:" + p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h
              for p, h in registration["hashes"].items()}
    service_n = queue_n = 0
    ns = ps = nq = pq = 0.0
    by_seed = []
    runtimes = {}
    for spec in registration["runs"]:
        run = ROOT / spec["output_dir"]
        runtime = read(run / "runtime.json")
        runtimes[spec["seed"], spec["method"]] = runtime
        status = read(run / "status.json")
        checks[spec["run_name"] + ":completed"] = status["status"] == "COMPLETED"
        raw = list(csv.DictReader((run / "decisions.csv").open(encoding="utf-8")))
        checks[spec["run_name"] + ":samples"] = len(raw) == spec["seconds"] // 10
        for field in ("physical_queue", "queue", "delay"):
            avg = sum(float(r[field]) for r in raw) / len(raw)
            value = runtime["physical_queue"] if field == "physical_queue" else runtime["common"][field]
            checks[spec["run_name"] + ":" + field] = close(avg, value)
        checks[spec["run_name"] + ":boundaries"] = all(runtime["boundaries"].values()) and runtime["optimizer_steps"] == 0
        checks[spec["run_name"] + ":sensing"] = runtime["halting_count_max_difference"] == 0 and runtime["neutral_limit_max_error"] < 1e-8
        if stage != "prediction":
            continue
        forecasts = [json.loads(line) for line in (run / "forecasts.jsonl").read_text().splitlines()]
        events = [json.loads(line) for line in (run / "crossings.jsonl").read_text().splitlines()]
        lane_count = len(runtime["owner"])
        sn = sp = qn = qp = 0.0
        count = qcount = 0
        owners = set()
        checks[spec["run_name"] + ":forecasts"] = len(forecasts) == spec["seconds"] // 10
        for i, row in enumerate(forecasts):
            actual = [0] * lane_count
            excluded = {"teleport": 0, "unconnected_transition": 0, "disappeared": 0}
            for e in events:
                if row["time"] < e["time"] <= row["end_time"]:
                    if e["kind"] == "confirmed_crossing":
                        actual[e["source"]] += 1
                    else:
                        excluded[e["reason"]] += 1
            checks[f"{spec['run_name']}:raw_crossings:{i}"] = actual == row["actual_service"] and excluded == row["exclusions"]
            physical = sum(row["actual_queue"]) / 16
            checks[f"{spec['run_name']}:queue_label:{i}"] = close(physical, float(raw[i]["physical_queue"]))
            checks[f"{spec['run_name']}:clock:{i}"] = row["time"] == 10 * i and row["end_time"] == 10 * (i + 1)
            served = set(lane for node, action in enumerate(row["action"])
                         for lane in runtime["phase_served_lanes"][node][action])
            eligible_expected = [owner >= 0 and row["initial_queue"][lane] >= 3 and lane in served
                                 for lane, owner in enumerate(runtime["owner"])]
            checks[f"{spec['run_name']}:eligibility:{i}"] = row["eligible"] == eligible_expected
            checks[f"{spec['run_name']}:actual_action:{i}"] = row["action"] == json.loads(raw[i]["joint_action"])
            for lane, eligible in enumerate(row["eligible"]):
                if eligible:
                    count += 1
                    owners.add(runtime["owner"][lane])
                    sn += abs(row["neutral_service"][lane] - actual[lane])
                    sp += abs(row["prefix_service"][lane] - actual[lane])
                if runtime["owner"][lane] >= 0 and row["initial_queue"][lane] > 0:
                    qcount += 1
                    qn += abs(row["neutral_queue"][lane] - row["actual_queue"][lane])
                    qp += abs(row["prefix_queue"][lane] - row["actual_queue"][lane])
        with (directory / "prediction_by_seed.csv").open(encoding="utf-8") as handle:
            published = next(r for r in csv.DictReader(handle) if int(r["seed"]) == spec["seed"])
        for key, value in {"service_n": count, "queue_n": qcount, "owner_n": len(owners),
            "neutral_service_abs_error_sum": sn, "prefix_service_abs_error_sum": sp,
            "neutral_queue_abs_error_sum": qn, "prefix_queue_abs_error_sum": qp}.items():
            checks[spec["run_name"] + ":arithmetic:" + key] = close(float(published[key]), value)
        service_n += count
        queue_n += qcount
        ns += sn
        ps += sp
        nq += qn
        pq += qp
        by_seed.append((spec["seed"], count, len(owners), sn, sp))
    if stage == "prediction":
        published = read(directory / "prediction_gate_decision.json")
        improvement = 100 * (ns - ps) / ns
        gate = read(directory / "decision.json")["passed"] and len(by_seed) == 2 and all(
            count >= 100 and owners >= 8 and sp <= sn for _, count, owners, sn, sp in by_seed) and improvement >= 5 and pq <= nq
        for key, value in {"service_n": service_n, "queue_n": queue_n, "service_mae_gain_pct": improvement,
            "neutral_service_mae": ns / service_n, "prefix_service_mae": ps / service_n,
            "neutral_queue_mae": nq / queue_n, "prefix_queue_mae": pq / queue_n}.items():
            checks["aggregate:" + key] = close(published[key], value)
        checks["gate_reproduced"] = gate == published["passed"]
    else:
        published = read(directory / "screen_gate_decision.json")
        means = {method: {field: sum((r["common"]["delay"] if field == "dimensionless_delay"
                else r["common"]["queue"] if field == "legacy_queue_proxy" else r[field])
                for (seed, m), r in runtimes.items() if m == method) / 3
            for field in ("physical_queue", "dimensionless_delay", "legacy_queue_proxy", "travel_time", "throughput")}
            for method in ("neutral_nmpc", "prefix_behavior_nmpc")}
        gains = {}
        for field in means["neutral_nmpc"]:
            b, c = means["neutral_nmpc"][field], means["prefix_behavior_nmpc"][field]
            gains[field] = 100 * (b - c) / b * (-1 if field == "throughput" else 1)
            checks["gain:" + field] = close(published["gains_pct"][field], gains[field])
        wins, safety = 0, True
        for seed in (1621, 1622, 1623):
            b, c = runtimes[seed, "neutral_nmpc"], runtimes[seed, "prefix_behavior_nmpc"]
            wins += c["physical_queue"] < b["physical_queue"] and c["common"]["delay"] < b["common"]["delay"]
            safety &= c["collisions"] == 0 and c["teleports"] <= b["teleports"]
            checks[f"pair:{seed}"] = c["initial_state_hash"] == b["initial_state_hash"]
        gate = read(directory / "decision.json")["passed"] and gains["physical_queue"] >= 2 and gains["dimensionless_delay"] >= 2 and wins >= 2 and safety and gains["throughput"] >= -2 and gains["travel_time"] >= -2
        checks["gate_reproduced"] = gate == published["passed"] and wins == published["dual_seed_wins"]
    result = {"passed": all(checks.values()), "checks": checks, "check_count": len(checks),
        "efficacy_or_prediction_gate_passed": gate, "stage": stage}
    temp = directory / "independent_audit.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(directory / "independent_audit.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prediction", "screen"), default="prediction")
    args = parser.parse_args()
    r = main(args.stage)
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}))
    if not r["passed"]:
        raise SystemExit(1)
