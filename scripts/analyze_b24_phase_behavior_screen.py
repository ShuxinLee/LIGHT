"""Analyze the frozen B24 paired screen without refitting or seed selection."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from scripts.run_b24_phase_behavior_smoke import MARKER, parse_mechanism


ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs/behavior_signal_summary/b24_phase_behavior_residual/screen_v1"
ANALYSIS = SCREEN / "analysis_v1"
SEEDS = (1231, 1232, 1233)
HARMFUL = ("traceback", "killed", "out of memory", "cuda error", "typeerror")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def lower_gain(base: float, candidate: float) -> float:
    return (base - candidate) / base * 100.0


def main() -> None:
    registration = json.loads((SCREEN / "registration.json").read_text())
    rows = []
    harmful = []
    for spec in registration["runs"]:
        directory = SCREEN / spec["run_name"]
        status = json.loads((directory / "status.json").read_text())
        decision = json.loads((directory / "decision.json").read_text())
        log_text = (ROOT / spec["log_path"]).read_text(errors="replace")
        for token in HARMFUL:
            if token in log_text.lower():
                harmful.append({"run": spec["run_name"], "token": token})
        mechanism = parse_mechanism(log_text) if spec["method"] == "pbr_ppo" else {}
        rows.append({
            "run_name": spec["run_name"], "method": spec["method"], "seed": spec["seed"],
            "status": status.get("status"), "passed_engineering": decision.get("passed_engineering"),
            "queue": decision.get("metrics", {}).get("queue"), "delay": decision.get("metrics", {}).get("delay"),
            "travel_time": decision.get("travel_time"), "throughput": decision.get("throughput"),
            "final_test_teleports": decision.get("final_test_teleports"),
            "mechanism_pass": (
                True if spec["method"] == "ppo" else
                mechanism.get("ranks") == list(range(16))
                and mechanism.get("all_three_labels_observed") is True
                and int(mechanism.get("nonconstant_action_ranks", 0)) >= 12
                and mechanism.get("reconciliation_failures") == 0
                and mechanism.get("unknown_type_count") == 0
                and mechanism.get("residual_nonzero_ranks") == 16
            ),
        })
    checks = {
        "six_runs": len(rows) == 6,
        "paired_matrix": {(row["method"], int(row["seed"])) for row in rows} == {(m, s) for m in ("ppo", "pbr_ppo") for s in SEEDS},
        "all_completed": all(row["status"] == "COMPLETED" for row in rows),
        "all_engineering": all(row["passed_engineering"] is True for row in rows),
        "finite": all(isinstance(row[key], (int, float)) and math.isfinite(float(row[key])) for row in rows for key in ("queue", "delay", "travel_time", "throughput")),
        "mechanism": all(row["mechanism_pass"] for row in rows),
        "clean_logs": not harmful,
        "hashes": all((ROOT / path).exists() and digest(ROOT / path) == expected for path, expected in registration["hashes"].items()),
    }
    save(ANALYSIS / "integrity.json", {"passed": all(checks.values()), "checks": checks, "harmful": harmful})
    if not all(checks.values()):
        raise RuntimeError("B24 analysis integrity failed")
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    with (ANALYSIS / "metrics_by_seed.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summaries = {}
    for method in ("ppo", "pbr_ppo"):
        group = [row for row in rows if row["method"] == method]
        summaries[method] = {
            **{f"{metric}_{suffix}": function(float(row[metric]) for row in group)
               for metric in ("queue", "delay", "travel_time", "throughput")
               for suffix, function in (("mean", statistics.mean), ("std", statistics.stdev))},
            "final_test_teleports_total": sum(int(row["final_test_teleports"]) for row in group),
        }
    base, candidate = summaries["ppo"], summaries["pbr_ppo"]
    paired = []
    for seed in SEEDS:
        ppo = next(row for row in rows if row["method"] == "ppo" and int(row["seed"]) == seed)
        pbr = next(row for row in rows if row["method"] == "pbr_ppo" and int(row["seed"]) == seed)
        paired.append({"seed": seed, "queue_gain_pct": lower_gain(float(ppo["queue"]), float(pbr["queue"])), "delay_gain_pct": lower_gain(float(ppo["delay"]), float(pbr["delay"]))})
    queue_gain = lower_gain(base["queue_mean"], candidate["queue_mean"])
    delay_gain = lower_gain(base["delay_mean"], candidate["delay_mean"])
    travel_cost = (candidate["travel_time_mean"] - base["travel_time_mean"]) / base["travel_time_mean"] * 100.0
    throughput_loss = (base["throughput_mean"] - candidate["throughput_mean"]) / base["throughput_mean"] * 100.0
    queue_wins = sum(row["queue_gain_pct"] > 0 for row in paired)
    delay_wins = sum(row["delay_gain_pct"] > 0 for row in paired)
    gates = {
        "lower_mean_queue": queue_gain > 0,
        "lower_mean_delay": delay_gain > 0,
        "queue_wins_2_of_3": queue_wins >= 2,
        "delay_wins_2_of_3": delay_wins >= 2,
        "travel_cost_le_1pct": travel_cost <= 1,
        "throughput_loss_le_1pct": throughput_loss <= 1,
        "teleports_no_worse": candidate["final_test_teleports_total"] <= base["final_test_teleports_total"],
    }
    decision = {
        "status": "COMPLETED", "integrity_passed": True,
        "ppo": base, "pbr_ppo": candidate, "paired": paired,
        "queue_improvement_pct": queue_gain, "delay_improvement_pct": delay_gain,
        "travel_time_degradation_pct": travel_cost, "throughput_loss_pct": throughput_loss,
        "paired_queue_wins": queue_wins, "paired_delay_wins": delay_wins,
        "meets_dual_ten_percent_target": queue_gain >= 10 and delay_gain >= 10,
        "gates": gates, "advances_to_confirmation": all(gates.values()),
        "next": "freeze_200ep_confirmation" if all(gates.values()) else "stop_b24_candidate",
    }
    save(ANALYSIS / "decision.json", decision)
    with (ANALYSIS / "paired_vs_ppo.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0])); writer.writeheader(); writer.writerows(paired)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
