"""Analyze the frozen B22 matched-budget baseline screen."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs/behavior_signal_summary/b22_baselines/screen_v1"
PROTOCOL = ROOT / "experiments/b22-baseline-selection/protocol_screen_analysis_v1.md"
ANALYSIS = SCREEN / "analysis_v1"
LEARNED = {"dqn", "presslight", "ppo", "ppo_lc", "shared_ppo_lc"}
HARMFUL = (
    "traceback",
    "killed",
    "cuda out of memory",
    "typeerror",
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


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(values: Iterable[float]) -> tuple[float, float]:
    data = list(values)
    return statistics.mean(data), statistics.stdev(data)


def pareto_set(rows: list[dict[str, Any]]) -> set[str]:
    result: set[str] = set()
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
            result.add(candidate["method"])
    return result


def main() -> None:
    registration = json.loads((SCREEN / "registration.json").read_text())
    registered_runs = registration["runs"]
    checks: dict[str, bool] = {
        "analysis_protocol_exists": PROTOCOL.exists(),
        "run_count_24": len(registered_runs) == 24,
        "three_runs_per_method": all(
            sum(run["method"] == method for run in registered_runs) == 3
            for method in {run["method"] for run in registered_runs}
        ),
        "seeds_exact": {run["seed"] for run in registered_runs} == {1111, 1112, 1113},
        "registered_hashes_match": all(
            (ROOT / path).exists() and digest(ROOT / path) == expected
            for path, expected in registration["hashes"].items()
        ),
    }
    rows: list[dict[str, Any]] = []
    harmful_hits: list[dict[str, str]] = []
    for spec in registered_runs:
        directory = SCREEN / spec["run_name"]
        status = json.loads((directory / "status.json").read_text())
        decision = json.loads((directory / "decision.json").read_text())
        log_path = ROOT / spec["log_path"]
        log_text = log_path.read_text(errors="replace").lower()
        for pattern in HARMFUL:
            if pattern in log_text:
                harmful_hits.append({"run_name": spec["run_name"], "pattern": pattern})
        metrics = decision.get("metrics", {})
        rows.append({
            "run_name": spec["run_name"],
            "method": spec["method"],
            "seed": spec["seed"],
            "learned": spec["learned"],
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
        "no_seed_removed": len(rows) == 24,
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
        raise RuntimeError("B22 screen integrity gate failed")

    by_seed_fields = list(rows[0])
    write_csv(ANALYSIS / "metrics_by_seed.csv", rows, by_seed_fields)
    methods = sorted({row["method"] for row in rows})
    summaries: list[dict[str, Any]] = []
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        summary: dict[str, Any] = {
            "method": method,
            "learned": method in LEARNED,
            "seeds": 3,
            "engineering_pass_count": sum(bool(row["passed_engineering"]) for row in method_rows),
            "safety_eligible_count": sum(bool(row["safety_eligible"]) for row in method_rows),
            "all_seeds_safety_eligible": all(bool(row["safety_eligible"]) for row in method_rows),
            "final_test_teleports_total": sum(int(row["final_test_teleports"]) for row in method_rows),
            "train_teleports_total": sum(int(row["train_teleports"]) for row in method_rows),
        }
        for metric in ("queue", "delay", "travel_time", "throughput"):
            mean, std = summarize(float(row[metric]) for row in method_rows)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        summaries.append(summary)

    ppo = next(row for row in summaries if row["method"] == "ppo")
    for summary in summaries:
        summary["queue_improvement_vs_ppo_pct"] = (
            (ppo["queue_mean"] - summary["queue_mean"]) / ppo["queue_mean"] * 100
        )
        summary["delay_improvement_vs_ppo_pct"] = (
            (ppo["delay_mean"] - summary["delay_mean"]) / ppo["delay_mean"] * 100
        )
        summary["travel_time_degradation_vs_ppo_pct"] = (
            (summary["travel_time_mean"] - ppo["travel_time_mean"])
            / ppo["travel_time_mean"] * 100
        )
        summary["throughput_loss_vs_ppo_pct"] = (
            (ppo["throughput_mean"] - summary["throughput_mean"])
            / ppo["throughput_mean"] * 100
        )
        summary["balanced_ratio_vs_ppo"] = 0.5 * (
            summary["queue_mean"] / ppo["queue_mean"]
            + summary["delay_mean"] / ppo["delay_mean"]
        )
        summary["guardrail_eligible"] = (
            summary["travel_time_degradation_vs_ppo_pct"] <= 1.0
            and summary["throughput_loss_vs_ppo_pct"] <= 1.0
        )
        summary["eligible_for_pareto"] = (
            summary["learned"]
            and summary["all_seeds_safety_eligible"]
            and summary["guardrail_eligible"]
        )
    eligible = [row for row in summaries if row["eligible_for_pareto"]]
    frontier = pareto_set(eligible)
    for summary in summaries:
        summary["pareto_non_dominated"] = summary["method"] in frontier
    candidates = sorted(
        (row for row in summaries if row["pareto_non_dominated"]),
        key=lambda row: (row["balanced_ratio_vs_ppo"], row["method"]),
    )[:2]

    summary_fields = list(summaries[0])
    write_csv(ANALYSIS / "method_mean_std.csv", summaries, summary_fields)

    ppo_by_seed = {int(row["seed"]): row for row in rows if row["method"] == "ppo"}
    paired: list[dict[str, Any]] = []
    for row in rows:
        base = ppo_by_seed[int(row["seed"])]
        paired.append({
            "method": row["method"],
            "seed": row["seed"],
            "queue_difference_method_minus_ppo": float(row["queue"]) - float(base["queue"]),
            "queue_improvement_vs_ppo_pct": (
                (float(base["queue"]) - float(row["queue"])) / float(base["queue"]) * 100
            ),
            "delay_difference_method_minus_ppo": float(row["delay"]) - float(base["delay"]),
            "delay_improvement_vs_ppo_pct": (
                (float(base["delay"]) - float(row["delay"])) / float(base["delay"]) * 100
            ),
            "travel_time_degradation_vs_ppo_pct": (
                (float(row["travel_time"]) - float(base["travel_time"]))
                / float(base["travel_time"]) * 100
            ),
            "throughput_loss_vs_ppo_pct": (
                (float(base["throughput"]) - float(row["throughput"]))
                / float(base["throughput"]) * 100
            ),
        })
    write_csv(ANALYSIS / "paired_vs_ppo.csv", paired, list(paired[0]))

    decision = {
        "status": "COMPLETED",
        "screen_is_independent_confirmation": False,
        "integrity_passed": True,
        "eligible_learned_methods": [row["method"] for row in eligible],
        "pareto_non_dominated_methods": sorted(frontier),
        "advanced_candidates": [row["method"] for row in candidates],
        "candidate_count": len(candidates),
        "strongest_baseline_confirmed": False,
        "next": (
            "freeze_and_run_independent_200ep_confirmation"
            if candidates else "audit_safety_and_congestion_before_new_candidates"
        ),
        "reason": (
            "At most two safety/guardrail-eligible Pareto candidates advance."
            if candidates
            else "No learned method satisfied all three-seed safety, guardrail and Pareto gates."
        ),
    }
    write_json(ANALYSIS / "decision.json", decision)

    report_lines = [
        "# B22 matched-budget baseline screen analysis",
        "",
        "## Integrity",
        "",
        "PASS: 24/24 registered runs completed; all engineering, hash, finite-metric,",
        "seed-retention and harmful-log checks passed.",
        "",
        "## Method summary",
        "",
        "| Method | Queue mean +/- std | Delay mean +/- std | Travel time mean +/- std | Throughput mean +/- std | Safety seeds | Guardrail | Pareto |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in sorted(summaries, key=lambda item: item["balanced_ratio_vs_ppo"]):
        report_lines.append(
            f"| {row['method']} | {row['queue_mean']:.6f} +/- {row['queue_std']:.6f} | "
            f"{row['delay_mean']:.6f} +/- {row['delay_std']:.6f} | "
            f"{row['travel_time_mean']:.3f} +/- {row['travel_time_std']:.3f} | "
            f"{row['throughput_mean']:.1f} +/- {row['throughput_std']:.1f} | "
            f"{row['safety_eligible_count']}/3 | {row['guardrail_eligible']} | "
            f"{row['pareto_non_dominated']} |"
        )
    report_lines.extend([
        "",
        "## Decision",
        "",
        f"Eligible learned methods: {', '.join(decision['eligible_learned_methods']) or 'none'}.",
        f"Pareto set: {', '.join(decision['pareto_non_dominated_methods']) or 'none'}.",
        f"Advanced candidates: {', '.join(decision['advanced_candidates']) or 'none'}.",
        "This screen does not confirm a strongest baseline. Fresh 200-episode seeds",
        "1121-1123 remain mandatory for any advanced candidate.",
        "",
        "Reward was not ranked. Delay is the common dimensionless speed-loss metric.",
        "With n=3, paired results are descriptive and no significance claim is made.",
    ])
    (ANALYSIS / "summary_report.md").write_text("\n".join(report_lines) + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
