from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_redesign_v2 import (
        METRICS,
        collect_by_seed,
        improvement_percent,
        read_csv,
        sample_std,
        summarize_methods,
        write_csv,
    )
except ImportError:
    from summarize_dbh_redesign_v2 import (
        METRICS,
        collect_by_seed,
        improvement_percent,
        read_csv,
        sample_std,
        summarize_methods,
        write_csv,
    )


BASELINE_METHOD = "Shared-PPO-LC"
CANDIDATE_METHOD = "Shared-PressureResidual-PPO"
HARMFUL_RE = re.compile(
    r"Traceback|Killed|CUDA.*out of memory|OutOfMemory|TypeError|"
    r"phase.*(?:index|error)|observation.*(?:shape|error)|"
    r"action.*(?:space|error)|reward.*(?:shape|error)|behavior_data.*error",
    re.IGNORECASE,
)
DIAGNOSTIC_RE = re.compile(
    r"SharedPressureResidualPPOH10Diagnostic.*?"
    r"alpha=(?P<alpha>[-+0-9.eE]+).*?"
    r"pressure_abs_mean=(?P<pressure_abs_mean>[-+0-9.eE]+).*?"
    r"pressure_std=(?P<pressure_std>[-+0-9.eE]+).*?"
    r"residual_abs_mean=(?P<residual_abs_mean>[-+0-9.eE]+).*?"
    r"residual_abs_max=(?P<residual_abs_max>[-+0-9.eE]+).*?"
    r"action_kl_from_base=(?P<action_kl>[-+0-9.eE]+).*?"
    r"observed_intersections=(?P<observed_intersections>\d+).*?"
    r"nonconstant_intersections=(?P<nonconstant_intersections>\d+).*?"
    r"preferred_phases=\[(?P<preferred_phases>[^\]]*)\]"
)


def paired_improvements(by_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline = {
        int(row["seed"]): row for row in by_seed if row["method"] == BASELINE_METHOD
    }
    candidate = {
        int(row["seed"]): row for row in by_seed if row["method"] == CANDIDATE_METHOD
    }
    rows: list[dict[str, Any]] = []
    for seed in sorted(set(baseline) & set(candidate)):
        item: dict[str, Any] = {"method": CANDIDATE_METHOD, "seed": seed}
        for metric in METRICS:
            item[f"{metric}_improvement_percent"] = improvement_percent(
                metric, float(baseline[seed][metric]), float(candidate[seed][metric])
            )
        item["queue_win"] = item["queue_improvement_percent"] > 0.0
        rows.append(item)
    return rows


def pressure_snapshots(text: str) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    for line in text.splitlines():
        if "[PhasePressureH10] " not in line:
            continue
        payload = line.split("[PhasePressureH10] ", 1)[1].strip()
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            snapshots.append(value)
    return snapshots


def summarize_pressure_snapshots(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    for snapshot in snapshots:
        intersection_id = str(snapshot.get("intersection_id", ""))
        if not intersection_id:
            continue
        previous = latest.get(intersection_id)
        if previous is None or int(snapshot.get("query_count", 0)) >= int(
            previous.get("query_count", 0)
        ):
            latest[intersection_id] = snapshot
    values = list(latest.values())
    preferred = sorted(
        {
            int(phase)
            for snapshot in values
            for phase in snapshot.get("preferred_phases", [])
        }
    )
    finite = all(
        int(snapshot.get("query_count", 0)) > 0
        and int(snapshot.get("finite_query_count", -1))
        == int(snapshot.get("query_count", 0))
        for snapshot in values
    )
    normalization = all(
        snapshot.get("normalization") == "per_intersection_max_abs_floor_1"
        for snapshot in values
    )
    read_only = all(snapshot.get("read_only") is True for snapshot in values)
    nonconstant = sum(
        int(int(snapshot.get("nonconstant_query_count", 0)) > 0)
        for snapshot in values
    )
    return {
        "snapshot_count": len(snapshots),
        "observed_intersections": len(values),
        "nonconstant_intersections": nonconstant,
        "preferred_phases": preferred,
        "finite": bool(values) and finite,
        "normalization_valid": bool(values) and normalization,
        "read_only": bool(values) and read_only,
    }


def parse_diagnostics(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in DIAGNOSTIC_RE.finditer(text):
        values = match.groupdict()
        phases = [
            int(item.strip())
            for item in values["preferred_phases"].split(",")
            if item.strip()
        ]
        rows.append(
            {
                "alpha": float(values["alpha"]),
                "pressure_abs_mean": float(values["pressure_abs_mean"]),
                "pressure_std": float(values["pressure_std"]),
                "residual_abs_mean": float(values["residual_abs_mean"]),
                "residual_abs_max": float(values["residual_abs_max"]),
                "action_kl": float(values["action_kl"]),
                "observed_intersections": int(values["observed_intersections"]),
                "nonconstant_intersections": int(values["nonconstant_intersections"]),
                "preferred_phases": phases,
            }
        )
    return rows


def audit_logs(
    root: Path, status_rows: list[dict[str, str]], expected_episodes: int
) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for status in status_rows:
        log_path = root / status["log_path"]
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        is_candidate = status["method"] == CANDIDATE_METHOD
        pressure = summarize_pressure_snapshots(pressure_snapshots(text))
        diagnostics = parse_diagnostics(text)
        alpha_max = max((abs(row["alpha"]) for row in diagnostics), default=0.0)
        residual_max = max(
            (abs(row["residual_abs_max"]) for row in diagnostics), default=0.0
        )
        pressure_pass = (
            pressure["observed_intersections"] >= 12
            and pressure["nonconstant_intersections"] >= 12
            and len(pressure["preferred_phases"]) >= 2
            and pressure["finite"]
            and pressure["normalization_valid"]
            and pressure["read_only"]
        )
        audits.append(
            {
                "run_name": status["run_name"],
                "method": status["method"],
                "seed": int(status["seed"]),
                "status": status["status"],
                "final_episode_present": f"episode:{expected_episodes}/{expected_episodes}" in text,
                "final_metrics_present": "Final Travel Time is" in text,
                "harmful_error_count": len(HARMFUL_RE.findall(text)),
                "fixed_route_marker_present": "fixed_route_path=True" in text,
                "signal_only_marker_present": "only_signal_control=True" in text,
                "h10_marker_present": "[SharedPressureResidualPPOH10]" in text if is_candidate else True,
                "baseline_pressure_isolated": (
                    "[PhasePressureH10]" not in text
                    and "[SharedPressureResidualPPOH10]" not in text
                    and "[SharedPressureResidualPPOH10Diagnostic]" not in text
                )
                if not is_candidate
                else True,
                "diagnostic_count": len(diagnostics) if is_candidate else 0,
                "alpha_abs_max": alpha_max if is_candidate else math.nan,
                "residual_abs_max": residual_max if is_candidate else math.nan,
                "pressure_observed_intersections": pressure["observed_intersections"] if is_candidate else 0,
                "pressure_nonconstant_intersections": pressure["nonconstant_intersections"] if is_candidate else 0,
                "pressure_preferred_phases": json.dumps(pressure["preferred_phases"]) if is_candidate else "[]",
                "pressure_finite": pressure["finite"] if is_candidate else True,
                "pressure_normalization_valid": pressure["normalization_valid"] if is_candidate else True,
                "pressure_read_only": pressure["read_only"] if is_candidate else True,
                "pressure_integrity_pass": pressure_pass if is_candidate else True,
                "learned_residual_nonzero": (
                    len(diagnostics) >= 1 and alpha_max > 0.0 and residual_max > 0.0
                )
                if is_candidate
                else True,
            }
        )
    return audits


def decision(
    paired: list[dict[str, Any]], audits: list[dict[str, Any]], mode: str
) -> dict[str, Any]:
    queue_wins = sum(bool(row["queue_win"]) for row in paired)
    item: dict[str, Any] = {
        "mode": mode,
        "method": CANDIDATE_METHOD,
        "paired_seeds": len(paired),
        "queue_seed_wins": queue_wins,
    }
    for metric in METRICS:
        values = [float(row[f"{metric}_improvement_percent"]) for row in paired]
        item[f"{metric}_improvement_mean_percent"] = (
            statistics.mean(values) if values else math.nan
        )
        item[f"{metric}_improvement_std_percent"] = (
            sample_std(values) if values else math.nan
        )
    candidate_audits = [row for row in audits if row["method"] == CANDIDATE_METHOD]
    baseline_audits = [row for row in audits if row["method"] == BASELINE_METHOD]
    item["complete_three_seed_evidence"] = len(paired) == 3
    item["guardrails_pass"] = all(
        item[f"{metric}_improvement_mean_percent"] >= -1.0
        for metric in ("travel_time", "delay", "throughput")
    )
    item["mechanism_diagnostics_pass"] = len(candidate_audits) == 3 and all(
        row["h10_marker_present"]
        and row["diagnostic_count"] >= 1
        and row["pressure_integrity_pass"]
        and row["learned_residual_nonzero"]
        for row in candidate_audits
    )
    item["baseline_isolation_pass"] = len(baseline_audits) == 3 and all(
        row["baseline_pressure_isolated"] for row in baseline_audits
    )
    item["runtime_boundary_pass"] = len(audits) == 6 and all(
        row["final_episode_present"]
        and row["final_metrics_present"]
        and row["fixed_route_marker_present"]
        and row["signal_only_marker_present"]
        for row in audits
    )
    item["harmful_error_count"] = sum(int(row["harmful_error_count"]) for row in audits)
    common_gate = (
        item["complete_three_seed_evidence"]
        and queue_wins >= 2
        and item["guardrails_pass"]
        and item["mechanism_diagnostics_pass"]
        and item["baseline_isolation_pass"]
        and item["runtime_boundary_pass"]
        and item["harmful_error_count"] == 0
    )
    item["screening_gate_pass"] = common_gate if mode == "screen" else False
    item["confirmation_gate_pass"] = (
        common_gate and item["queue_improvement_mean_percent"] >= 10.0
    ) if mode == "confirm" else False
    item["aspirational_10pct_queue_target_met"] = (
        len(paired) == 3 and item["queue_improvement_mean_percent"] >= 10.0
    )
    item["decision_pass"] = (
        item["screening_gate_pass"] if mode == "screen" else item["confirmation_gate_pass"]
    )
    return item


def render_report(status_rows, result, complete: bool, mode: str) -> str:
    counts: dict[str, int] = {}
    for row in status_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    title = "Screening" if mode == "screen" else "Independent Confirmation"
    lines = [
        f"# H10 Phase-Structured Pressure Residual {title} Decision",
        "",
        f"- Batch complete: `{complete}`",
        f"- Status counts: `{counts}`",
        f"- Baseline: `{BASELINE_METHOD}`.",
        f"- Candidate: `{CANDIDATE_METHOD}`.",
        "- Fixed OD, route paths, Scheme A reward, and signal-phase actions are unchanged.",
        "- Reward is not used for cross-method ranking.",
        "",
        "## Paired result",
        "",
        f"- Queue seed wins: {result['queue_seed_wins']}/3",
        f"- Mean queue improvement: {result['queue_improvement_mean_percent']:.3f}%",
        f"- Mean travel-time improvement: {result['travel_time_improvement_mean_percent']:.3f}%",
        f"- Mean delay improvement: {result['delay_improvement_mean_percent']:.3f}%",
        f"- Mean throughput improvement: {result['throughput_improvement_mean_percent']:.3f}%",
        f"- Guardrails pass: `{result['guardrails_pass']}`",
        f"- Pressure/residual diagnostics pass: `{result['mechanism_diagnostics_pass']}`",
        f"- Baseline pressure isolation pass: `{result['baseline_isolation_pass']}`",
        f"- Runtime boundaries pass: `{result['runtime_boundary_pass']}`",
        f"- Harmful error count: {result['harmful_error_count']}",
        f"- Frozen {mode} gate pass: `{result['decision_pass']}`",
        f"- Frozen 10% independent-confirmation target met: `{result['aspirational_10pct_queue_target_met']}`",
        "",
        "## Decision",
        "",
    ]
    if not complete:
        lines.append("Wait for all six frozen runs; partial effectiveness interpretation is prohibited.")
    elif result["decision_pass"] and mode == "screen":
        lines.append("Authorize the untouched H10 confirmation seeds 201/202/203.")
    elif result["decision_pass"]:
        lines.append("Retain H10 as independently confirmed structured-control evidence.")
    else:
        lines.append("Reject H10 under the frozen gate and select an orthogonal falsifiable hypothesis.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen H10 evidence.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--status", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    default_dir = (
        "outputs/behavior_signal_summary/dbh_redesign_h10_screening_50ep"
        if args.mode == "screen"
        else "outputs/behavior_signal_summary/dbh_redesign_h10_confirmation_200ep"
    )
    output_dir = root / (args.output_dir or default_dir)
    status_path = root / (args.status or f"{default_dir}/run_status.csv")
    expected_episodes = 50 if args.mode == "screen" else 200
    status_rows = read_csv(status_path)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError("H10 batch is incomplete; partial effectiveness analysis is prohibited")
    by_seed = collect_by_seed(root, status_rows)
    summary = summarize_methods(by_seed)
    paired = paired_improvements(by_seed)
    audits = audit_logs(root, status_rows, expected_episodes)
    result = decision(paired, audits, args.mode)

    write_csv(
        output_dir / "summary_by_seed.csv",
        by_seed,
        ["method", "config", "seed", "travel_time", "queue", "delay", "throughput", "reward", "status", "log_path"],
    )
    summary_fields = ["method", "n_seeds"] + [
        field
        for metric in (*METRICS, "reward")
        for field in (f"{metric}_mean", f"{metric}_std")
    ]
    write_csv(output_dir / "summary_mean_std.csv", summary, summary_fields)
    write_csv(
        output_dir / "paired_improvement.csv",
        paired,
        ["method", "seed", *[f"{metric}_improvement_percent" for metric in METRICS], "queue_win"],
    )
    write_csv(output_dir / "run_integrity_and_pressure_diagnostics.csv", audits, list(audits[0].keys()))
    write_csv(output_dir / "decision.csv", [result], list(result.keys()))
    (output_dir / "decision.md").write_text(
        render_report(status_rows, result, complete, args.mode), encoding="utf-8"
    )
    print(
        f"complete={complete} paired={len(paired)} mode={args.mode} "
        f"gate={result['decision_pass']} queue_wins={result['queue_seed_wins']}"
    )


if __name__ == "__main__":
    main()
