"""Analyze the frozen B22 PPO versus Shared-PPO-LC confirmation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/b22_baselines/shared_confirmation_v1"
PROTOCOL = ROOT / "experiments/b22-baseline-selection/protocol_shared_confirmation_v1.md"
ANALYSIS = SOURCE / "analysis_v1"
EXPECTED_SEEDS = {1121, 1122, 1123}
EXPECTED_METHODS = {"ppo", "shared_ppo_lc"}
HARMFUL = (
    "traceback",
    "killed",
    "cuda out of memory",
    "outofmemory",
    "typeerror",
    "observation shape",
    "action space error",
    "reward shape",
    "behavior_data error",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(values: Iterable[float]) -> tuple[float, float]:
    data = list(values)
    return statistics.mean(data), statistics.stdev(data)


def lower_improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline * 100.0


def evaluate_confirmation(
    ppo: dict[str, float],
    shared: dict[str, float],
    paired_queue_wins: int,
    paired_delay_wins: int,
    shared_safety_count: int,
) -> dict[str, Any]:
    queue_improvement = lower_improvement(ppo["queue"], shared["queue"])
    delay_improvement = lower_improvement(ppo["delay"], shared["delay"])
    travel_time_degradation = (shared["travel_time"] - ppo["travel_time"]) / ppo["travel_time"] * 100.0
    throughput_loss = (ppo["throughput"] - shared["throughput"]) / ppo["throughput"] * 100.0
    gates = {
        "shared_zero_teleport_all_seeds": shared_safety_count == 3,
        "shared_mean_queue_lower": queue_improvement > 0.0,
        "shared_mean_delay_lower": delay_improvement > 0.0,
        "paired_queue_wins_at_least_two": paired_queue_wins >= 2,
        "paired_delay_wins_at_least_two": paired_delay_wins >= 2,
        "travel_time_degradation_at_most_one_percent": travel_time_degradation <= 1.0,
        "throughput_loss_at_most_one_percent": throughput_loss <= 1.0,
    }
    return {
        "queue_improvement_vs_ppo_percent": queue_improvement,
        "delay_improvement_vs_ppo_percent": delay_improvement,
        "travel_time_degradation_vs_ppo_percent": travel_time_degradation,
        "throughput_loss_vs_ppo_percent": throughput_loss,
        "paired_queue_wins": paired_queue_wins,
        "paired_delay_wins": paired_delay_wins,
        "shared_safety_eligible_seeds": shared_safety_count,
        "gates": gates,
        "strongest_baseline_confirmed": all(gates.values()),
        "meets_dual_ten_percent_efficacy_target": queue_improvement >= 10.0 and delay_improvement >= 10.0,
    }


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    registration = json.loads((SOURCE / "registration.json").read_text())
    runs = registration["runs"]
    checks = {
        "protocol_exists": PROTOCOL.exists(),
        "run_count_six": len(runs) == 6,
        "methods_exact": {run["method"] for run in runs} == EXPECTED_METHODS,
        "seeds_exact": {run["seed"] for run in runs} == EXPECTED_SEEDS,
        "three_runs_per_method": all(sum(run["method"] == method for run in runs) == 3 for method in EXPECTED_METHODS),
        "registered_hashes_match": all(
            (ROOT / path).exists() and digest(ROOT / path) == expected
            for path, expected in registration["hashes"].items()
        ),
    }
    rows: list[dict[str, Any]] = []
    harmful_hits: list[dict[str, str]] = []
    for spec in runs:
        directory = SOURCE / spec["run_name"]
        status = json.loads((directory / "status.json").read_text())
        if status.get("status") != "COMPLETED":
            checks["all_completed"] = False
            continue
        decision = json.loads((directory / "decision.json").read_text())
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
    checks.setdefault("all_completed", len(rows) == 6)
    checks.update({
        "all_engineering_passed": len(rows) == 6 and all(row["passed_engineering"] is True for row in rows),
        "all_metrics_finite": len(rows) == 6 and all(
            isinstance(row[key], (int, float)) and math.isfinite(float(row[key]))
            for row in rows for key in ("queue", "delay", "travel_time", "throughput")
        ),
        "no_harmful_log_pattern": not harmful_hits,
        "no_seed_removed": len(rows) == 6,
    })
    integrity = {
        "passed": all(checks.values()),
        "checks": checks,
        "harmful_hits": harmful_hits,
        "protocol_sha256": digest(PROTOCOL),
        "registration_sha256": digest(SOURCE / "registration.json"),
    }
    write_json(ANALYSIS / "integrity_audit.json", integrity)
    if not integrity["passed"]:
        raise RuntimeError("B22 confirmation integrity gate failed")
    write_csv(ANALYSIS / "metrics_by_seed.csv", rows)

    summaries: list[dict[str, Any]] = []
    for method in sorted(EXPECTED_METHODS):
        selected = [row for row in rows if row["method"] == method]
        summary: dict[str, Any] = {
            "method": method,
            "seeds": 3,
            "engineering_pass_count": sum(bool(row["passed_engineering"]) for row in selected),
            "safety_eligible_count": sum(bool(row["safety_eligible"]) for row in selected),
            "final_test_teleports_total": sum(int(row["final_test_teleports"]) for row in selected),
            "train_teleports_total": sum(int(row["train_teleports"]) for row in selected),
        }
        for metric in ("queue", "delay", "travel_time", "throughput"):
            mean, std = summarize(float(row[metric]) for row in selected)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        summaries.append(summary)
    write_csv(ANALYSIS / "method_mean_std.csv", summaries)

    indexed = {(row["method"], int(row["seed"])): row for row in rows}
    paired: list[dict[str, Any]] = []
    for seed in sorted(EXPECTED_SEEDS):
        ppo_row = indexed[("ppo", seed)]
        shared_row = indexed[("shared_ppo_lc", seed)]
        paired.append({
            "seed": seed,
            "queue_improvement_percent": lower_improvement(float(ppo_row["queue"]), float(shared_row["queue"])),
            "delay_improvement_percent": lower_improvement(float(ppo_row["delay"]), float(shared_row["delay"])),
            "travel_time_degradation_percent": (float(shared_row["travel_time"]) - float(ppo_row["travel_time"])) / float(ppo_row["travel_time"]) * 100.0,
            "throughput_loss_percent": (float(ppo_row["throughput"]) - float(shared_row["throughput"])) / float(ppo_row["throughput"]) * 100.0,
            "queue_win": float(shared_row["queue"]) < float(ppo_row["queue"]),
            "delay_win": float(shared_row["delay"]) < float(ppo_row["delay"]),
            "shared_final_test_teleports": int(shared_row["final_test_teleports"]),
        })
    write_csv(ANALYSIS / "paired_vs_ppo.csv", paired)

    summary_by_method = {row["method"]: row for row in summaries}
    ppo_summary = summary_by_method["ppo"]
    shared_summary = summary_by_method["shared_ppo_lc"]
    evaluation = evaluate_confirmation(
        {metric: float(ppo_summary[f"{metric}_mean"]) for metric in ("queue", "delay", "travel_time", "throughput")},
        {metric: float(shared_summary[f"{metric}_mean"]) for metric in ("queue", "delay", "travel_time", "throughput")},
        sum(bool(row["queue_win"]) for row in paired),
        sum(bool(row["delay_win"]) for row in paired),
        int(shared_summary["safety_eligible_count"]),
    )
    decision = {
        "status": "COMPLETED",
        "integrity_passed": True,
        **evaluation,
        "result": (
            "CONFIRM_SHARED_PPO_LC_AS_STRONGEST_ELIGIBLE_BASELINE"
            if evaluation["strongest_baseline_confirmed"]
            else "NO_SAFETY_CONFIRMED_STRONGEST_LEARNED_BASELINE"
        ),
        "next": (
            "freeze_behavior_module_design_on_confirmed_shared_ppo_lc"
            if evaluation["strongest_baseline_confirmed"]
            else "stop_shared_rescue_and_report_failed_confirmation"
        ),
    }
    write_json(ANALYSIS / "decision.json", decision)

    report = [
        "# B22 Shared-PPO-LC independent confirmation",
        "",
        "## Integrity",
        "",
        "PASS: all six registered 200-episode runs completed with unchanged inputs,",
        "retained seeds, finite common metrics and no harmful log pattern.",
        "",
        "## Results",
        "",
        f"- Mean queue improvement versus PPO: {evaluation['queue_improvement_vs_ppo_percent']:.6f}%.",
        f"- Mean dimensionless delay improvement versus PPO: {evaluation['delay_improvement_vs_ppo_percent']:.6f}%.",
        f"- Paired queue wins: {evaluation['paired_queue_wins']}/3.",
        f"- Paired delay wins: {evaluation['paired_delay_wins']}/3.",
        f"- Shared-PPO-LC zero-teleport safety seeds: {evaluation['shared_safety_eligible_seeds']}/3.",
        f"- Mean travel-time degradation: {evaluation['travel_time_degradation_vs_ppo_percent']:.6f}%.",
        f"- Mean throughput loss: {evaluation['throughput_loss_vs_ppo_percent']:.6f}%.",
        f"- Dual 10% efficacy target: {evaluation['meets_dual_ten_percent_efficacy_target']}.",
        "",
        "## Decision",
        "",
        f"`{decision['result']}`",
        "",
        "The 10% target was not used to select checkpoints or seeds. Delay is the",
        "registered dimensionless speed-loss proxy, not seconds per vehicle. With",
        "n=3, paired directions are descriptive and no significance claim is made.",
    ]
    (ANALYSIS / "summary_report.md").write_text("\n".join(report) + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
