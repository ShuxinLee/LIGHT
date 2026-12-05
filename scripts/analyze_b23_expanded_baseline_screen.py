"""Analyze the frozen B23 PPO/MAPPO/MA2C/MADDPG paired screen."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs/behavior_signal_summary/b23_expanded_baselines/screen_v1"
ANALYSIS = SCREEN / "analysis_v1"
PROTOCOL = ROOT / "experiments/b23-expanded-baselines/protocol_screen_analysis_v1.md"
METHODS = ("ppo", "mappo", "ma2c", "maddpg")
SEEDS = (1211, 1212, 1213)
HARMFUL = (
    "traceback",
    "killed",
    "cuda out of memory",
    "out of memory",
    "typeerror",
    "phase index",
    "observation shape",
    "action space error",
    "reward shape",
    "behavior_data error",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty analysis table")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(values: Iterable[float]) -> tuple[float, float]:
    data = list(values)
    return statistics.mean(data), statistics.stdev(data)


def lower_improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline * 100.0


def pareto_set(rows: list[dict[str, Any]]) -> set[str]:
    frontier: set[str] = set()
    for candidate in rows:
        dominated = any(
            other["method"] != candidate["method"]
            and other["queue_mean"] <= candidate["queue_mean"]
            and other["delay_mean"] <= candidate["delay_mean"]
            and (
                other["queue_mean"] < candidate["queue_mean"]
                or other["delay_mean"] < candidate["delay_mean"]
            )
            for other in rows
        )
        if not dominated:
            frontier.add(candidate["method"])
    return frontier


def evaluate_candidate(
    ppo: dict[str, Any],
    candidate: dict[str, Any],
    queue_wins: int,
    delay_wins: int,
) -> dict[str, Any]:
    queue_gain = lower_improvement(ppo["queue_mean"], candidate["queue_mean"])
    delay_gain = lower_improvement(ppo["delay_mean"], candidate["delay_mean"])
    travel_cost = (
        (candidate["travel_time_mean"] - ppo["travel_time_mean"])
        / ppo["travel_time_mean"] * 100.0
    )
    throughput_loss = (
        (ppo["throughput_mean"] - candidate["throughput_mean"])
        / ppo["throughput_mean"] * 100.0
    )
    gates = {
        "all_engineering_passed": candidate["engineering_pass_count"] == 3,
        "lower_mean_queue": queue_gain > 0.0,
        "lower_mean_delay": delay_gain > 0.0,
        "paired_queue_wins_at_least_2": queue_wins >= 2,
        "paired_delay_wins_at_least_2": delay_wins >= 2,
        "travel_time_cost_within_1pct": travel_cost <= 1.0,
        "throughput_loss_within_1pct": throughput_loss <= 1.0,
        "final_teleports_no_worse_than_ppo": (
            candidate["final_test_teleports_total"]
            <= ppo["final_test_teleports_total"]
        ),
    }
    return {
        "queue_improvement_vs_ppo_pct": queue_gain,
        "delay_improvement_vs_ppo_pct": delay_gain,
        "travel_time_degradation_vs_ppo_pct": travel_cost,
        "throughput_loss_vs_ppo_pct": throughput_loss,
        "paired_queue_wins": queue_wins,
        "paired_delay_wins": delay_wins,
        "meets_dual_ten_percent_target": queue_gain >= 10.0 and delay_gain >= 10.0,
        "gates": gates,
        "advances": all(gates.values()),
    }


def main() -> None:
    registration = json.loads((SCREEN / "registration.json").read_text())
    registered = registration["runs"]
    checks: dict[str, bool] = {
        "analysis_protocol_exists": PROTOCOL.exists(),
        "run_count_12": len(registered) == 12,
        "methods_exact": {run["method"] for run in registered} == set(METHODS),
        "seeds_exact": {run["seed"] for run in registered} == set(SEEDS),
        "three_runs_per_method": all(
            sum(run["method"] == method for run in registered) == 3
            for method in METHODS
        ),
        "registered_hashes_match": all(
            (ROOT / path).exists() and digest(ROOT / path) == expected
            for path, expected in registration["hashes"].items()
        ),
    }
    rows: list[dict[str, Any]] = []
    harmful_hits: list[dict[str, str]] = []
    for spec in registered:
        directory = SCREEN / spec["run_name"]
        status_path = directory / "status.json"
        decision_path = directory / "decision.json"
        if not status_path.exists() or not decision_path.exists():
            raise RuntimeError(f"Incomplete B23 screen run: {spec['run_name']}")
        status = json.loads(status_path.read_text())
        decision = json.loads(decision_path.read_text())
        log_text = (ROOT / spec["log_path"]).read_text(errors="replace").lower()
        for pattern in HARMFUL:
            if pattern in log_text:
                harmful_hits.append({"run_name": spec["run_name"], "pattern": pattern})
        metrics = decision.get("metrics", {})
        rows.append({
            "run_name": spec["run_name"],
            "method": spec["method"],
            "seed": spec["seed"],
            "status": status.get("status"),
            "passed_engineering": decision.get("passed_engineering"),
            "safety_eligible": decision.get("safety_eligible"),
            "queue": metrics.get("queue"),
            "delay": metrics.get("delay"),
            "travel_time": decision.get("travel_time"),
            "throughput": decision.get("throughput"),
            "final_test_teleports": decision.get("final_test_teleports"),
            "train_teleports": decision.get("train_teleports"),
            "optimizer_steps": decision.get("optimizer_steps"),
        })
    checks.update({
        "all_completed": all(row["status"] == "COMPLETED" for row in rows),
        "all_engineering_passed": all(row["passed_engineering"] is True for row in rows),
        "all_metrics_finite": all(
            isinstance(row[key], (int, float)) and math.isfinite(float(row[key]))
            for row in rows for key in ("queue", "delay", "travel_time", "throughput")
        ),
        "no_harmful_log_pattern": not harmful_hits,
        "no_seed_removed": len(rows) == 12,
    })
    integrity = {
        "passed": all(checks.values()),
        "checks": checks,
        "harmful_hits": harmful_hits,
        "analysis_protocol_sha256": digest(PROTOCOL),
        "registration_sha256": digest(SCREEN / "registration.json"),
    }
    write_json(ANALYSIS / "integrity_audit.json", integrity)
    if not integrity["passed"]:
        raise RuntimeError("B23 screen integrity gate failed")

    write_csv(ANALYSIS / "metrics_by_seed.csv", rows)
    summaries: list[dict[str, Any]] = []
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        summary: dict[str, Any] = {
            "method": method,
            "seeds": 3,
            "engineering_pass_count": sum(bool(row["passed_engineering"]) for row in method_rows),
            "safety_eligible_count": sum(bool(row["safety_eligible"]) for row in method_rows),
            "final_test_teleports_total": sum(int(row["final_test_teleports"]) for row in method_rows),
            "train_teleports_total": sum(int(row["train_teleports"]) for row in method_rows),
        }
        for metric in ("queue", "delay", "travel_time", "throughput"):
            mean, std = summarize(float(row[metric]) for row in method_rows)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        summaries.append(summary)

    ppo = next(row for row in summaries if row["method"] == "ppo")
    ppo_by_seed = {int(row["seed"]): row for row in rows if row["method"] == "ppo"}
    paired: list[dict[str, Any]] = []
    evaluations: dict[str, dict[str, Any]] = {}
    for summary in summaries:
        method_rows = [row for row in rows if row["method"] == summary["method"]]
        queue_wins = 0
        delay_wins = 0
        for row in method_rows:
            base = ppo_by_seed[int(row["seed"])]
            q_gain = lower_improvement(float(base["queue"]), float(row["queue"]))
            d_gain = lower_improvement(float(base["delay"]), float(row["delay"]))
            queue_wins += q_gain > 0.0
            delay_wins += d_gain > 0.0
            paired.append({
                "method": row["method"],
                "seed": row["seed"],
                "queue_difference_method_minus_ppo": float(row["queue"]) - float(base["queue"]),
                "queue_improvement_vs_ppo_pct": q_gain,
                "delay_difference_method_minus_ppo": float(row["delay"]) - float(base["delay"]),
                "delay_improvement_vs_ppo_pct": d_gain,
            })
        evaluation = evaluate_candidate(ppo, summary, queue_wins, delay_wins)
        evaluations[summary["method"]] = evaluation
        summary.update({key: value for key, value in evaluation.items() if key != "gates"})
    write_csv(ANALYSIS / "method_mean_std.csv", summaries)
    write_csv(ANALYSIS / "paired_vs_ppo.csv", paired)

    frontier = pareto_set(summaries)
    advanced = [method for method in METHODS if method != "ppo" and evaluations[method]["advances"]]
    decision = {
        "status": "COMPLETED",
        "integrity_passed": True,
        "screen_is_independent_confirmation": False,
        "pareto_non_dominated_methods": sorted(frontier),
        "advanced_candidates": advanced,
        "candidate_evaluations": evaluations,
        "strongest_baseline_confirmed": False,
        "next": (
            "freeze_fresh_seed_200ep_confirmation_for_advanced_candidates"
            if advanced else "retain_ppo_as_current_reproduced_comparator_and_stop_b23"
        ),
        "reason": (
            "All listed candidates passed every preregistered screen gate."
            if advanced else "No candidate passed every preregistered efficacy, paired-seed, guardrail and safety gate."
        ),
    }
    write_json(ANALYSIS / "decision.json", decision)

    lines = [
        "# B23 expanded learned-baseline screen analysis",
        "",
        "Integrity: PASS. All 12 registered runs and all three seeds per method were retained.",
        "",
        "| Method | Queue mean +/- std | Delay mean +/- std | Travel time mean +/- std | Throughput mean +/- std | Final teleports | Queue wins | Delay wins | Advances |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summaries:
        evaluation = evaluations[row["method"]]
        lines.append(
            f"| {row['method']} | {row['queue_mean']:.6f} +/- {row['queue_std']:.6f} | "
            f"{row['delay_mean']:.6f} +/- {row['delay_std']:.6f} | "
            f"{row['travel_time_mean']:.3f} +/- {row['travel_time_std']:.3f} | "
            f"{row['throughput_mean']:.1f} +/- {row['throughput_std']:.1f} | "
            f"{row['final_test_teleports_total']} | {evaluation['paired_queue_wins']}/3 | "
            f"{evaluation['paired_delay_wins']}/3 | {evaluation['advances']} |"
        )
    lines.extend([
        "",
        f"Pareto set: {', '.join(sorted(frontier))}.",
        f"Advanced candidates: {', '.join(advanced) if advanced else 'none'}.",
        "This screen does not establish a globally optimal or strongest baseline.",
        "Reward is excluded. Delay is a dimensionless speed-loss proxy. With n=3,",
        "paired outcomes are descriptive and no significance claim is made.",
    ])
    (ANALYSIS / "summary_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
