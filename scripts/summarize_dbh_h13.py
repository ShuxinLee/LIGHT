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
CANDIDATE_METHOD = "Shared-LocalNeighbor-PPO"
HARMFUL_RE = re.compile(
    r"Traceback|Killed|CUDA.*out of memory|OutOfMemory|TypeError|"
    r"phase.*(?:index|error)|observation.*(?:shape|error)|"
    r"action.*(?:space|error)|reward.*(?:shape|error)|behavior_data.*error",
    re.IGNORECASE,
)
DIAGNOSTIC_RE = re.compile(
    r"SharedLocalNeighborPPOH13Diagnostic.*?"
    r"neighbor_context_abs_mean=(?P<context_abs_mean>[-+0-9.eE]+).*?"
    r"neighbor_context_std=(?P<context_std>[-+0-9.eE]+).*?"
    r"action_rollout_context_max_abs_error=(?P<consistency>[-+0-9.eE]+).*?"
    r"actor_neighbor_column_norm=(?P<actor_norm>[-+0-9.eE]+).*?"
    r"actor_logit_shift_abs_mean=(?P<logit_shift>[-+0-9.eE]+).*?"
    r"critic_neighbor_column_norm=(?P<critic_norm>[-+0-9.eE]+).*?"
    r"critic_value_shift_abs_mean=(?P<value_shift>[-+0-9.eE]+).*?"
    r"synchronized_intersections=(?P<linked>\d+).*?"
    r"actor_neighbor_context=(?P<actor_context>True|False).*?"
    r"critic_neighbor_context=(?P<critic_context>True|False)"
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


def neighbor_context_snapshots(text: str) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    for line in text.splitlines():
        if "[LocalNeighborContextH13] " not in line:
            continue
        payload = line.split("[LocalNeighborContextH13] ", 1)[1].strip()
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            snapshots.append(value)
    return snapshots


def summarize_neighbor_snapshots(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    values = [item for item in snapshots if isinstance(item, dict)]
    return {
        "snapshot_count": len(values),
        "linked_intersections_min": min(
            (int(item.get("linked_intersections", 0)) for item in values), default=0
        ),
        "linked_intersections_max": max(
            (int(item.get("linked_intersections", 0)) for item in values), default=0
        ),
        "adjacency_edges_min": min(
            (int(item.get("adjacency_edges_undirected", 0)) for item in values),
            default=0,
        ),
        "adjacency_edges_max": max(
            (int(item.get("adjacency_edges_undirected", 0)) for item in values),
            default=0,
        ),
        "degree_min": min(
            (int(item.get("degree_min", 0)) for item in values), default=0
        ),
        "degree_max": max(
            (int(item.get("degree_max", 0)) for item in values), default=0
        ),
        "finite": bool(values) and all(item.get("finite") is True for item in values),
        "nonconstant_observed": any(
            item.get("nonconstant") is True for item in values
        ),
        "aggregation_valid": bool(values)
        and all(
            item.get("aggregation")
            == "synchronized_degree_normalized_one_hop_mean"
            for item in values
        ),
        "actor_context": bool(values)
        and all(item.get("actor_neighbor_context") is True for item in values),
        "critic_context": bool(values)
        and all(item.get("critic_neighbor_context") is True for item in values),
        "read_only": bool(values)
        and all(item.get("read_only") is True for item in values),
    }


def parse_diagnostics(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in DIAGNOSTIC_RE.finditer(text):
        value = match.groupdict()
        rows.append(
            {
                "context_abs_mean": float(value["context_abs_mean"]),
                "context_std": float(value["context_std"]),
                "consistency": float(value["consistency"]),
                "actor_norm": float(value["actor_norm"]),
                "logit_shift": float(value["logit_shift"]),
                "critic_norm": float(value["critic_norm"]),
                "value_shift": float(value["value_shift"]),
                "linked": int(value["linked"]),
                "actor_context": value["actor_context"] == "True",
                "critic_context": value["critic_context"] == "True",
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
        context = summarize_neighbor_snapshots(neighbor_context_snapshots(text))
        diagnostics = parse_diagnostics(text)
        actor_norm = max((row["actor_norm"] for row in diagnostics), default=0.0)
        critic_norm = max((row["critic_norm"] for row in diagnostics), default=0.0)
        logit_shift = max((row["logit_shift"] for row in diagnostics), default=0.0)
        value_shift = max((row["value_shift"] for row in diagnostics), default=0.0)
        consistency = max((row["consistency"] for row in diagnostics), default=math.inf)
        context_pass = (
            context["snapshot_count"] >= 1
            and context["linked_intersections_min"] == 16
            and context["linked_intersections_max"] == 16
            and context["adjacency_edges_min"] > 0
            and context["adjacency_edges_min"] == context["adjacency_edges_max"]
            and context["degree_min"] >= 1
            and context["degree_max"] <= 4
            and context["finite"]
            and context["nonconstant_observed"]
            and context["aggregation_valid"]
            and context["actor_context"]
            and context["critic_context"]
            and context["read_only"]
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
                "h13_marker_present": "[SharedLocalNeighborPPOH13]" in text if is_candidate else True,
                "baseline_neighbor_context_isolated": (
                    "[LocalNeighborContextH13]" not in text
                    and "[SharedLocalNeighborPPOH13]" not in text
                    and "[SharedLocalNeighborPPOH13Diagnostic]" not in text
                )
                if not is_candidate
                else True,
                "diagnostic_count": len(diagnostics) if is_candidate else 0,
                "actor_neighbor_column_norm_max": actor_norm if is_candidate else math.nan,
                "critic_neighbor_column_norm_max": critic_norm if is_candidate else math.nan,
                "actor_logit_shift_abs_mean_max": logit_shift if is_candidate else math.nan,
                "critic_value_shift_abs_mean_max": value_shift if is_candidate else math.nan,
                "action_rollout_context_max_abs_error": consistency if is_candidate else math.nan,
                "neighbor_context_snapshot_count": context["snapshot_count"] if is_candidate else 0,
                "neighbor_context_integrity_pass": context_pass if is_candidate else True,
                "learned_neighbor_columns_nonzero": (
                    bool(diagnostics)
                    and actor_norm > 0.0
                    and critic_norm > 0.0
                    and logit_shift > 0.0
                    and value_shift > 0.0
                    and consistency <= 1e-6
                    and all(row["linked"] == 16 for row in diagnostics)
                    and all(row["actor_context"] for row in diagnostics)
                    and all(row["critic_context"] for row in diagnostics)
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
        row["h13_marker_present"]
        and row["diagnostic_count"] >= 1
        and row["neighbor_context_integrity_pass"]
        and row["learned_neighbor_columns_nonzero"]
        for row in candidate_audits
    )
    item["baseline_isolation_pass"] = len(baseline_audits) == 3 and all(
        row["baseline_neighbor_context_isolated"] for row in baseline_audits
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
        f"# H13 Topology-Local Neighborhood Context {title} Decision",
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
        f"- Local-neighbor diagnostics pass: `{result['mechanism_diagnostics_pass']}`",
        f"- Baseline isolation pass: `{result['baseline_isolation_pass']}`",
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
        lines.append("Authorize the untouched H13 confirmation seeds 261/262/263.")
    elif result["decision_pass"]:
        lines.append("Retain H13 as independently confirmed local-coordination evidence.")
    else:
        lines.append("Reject H13 under the frozen gate and select an orthogonal falsifiable hypothesis.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen H13 evidence.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--status", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    default_dir = (
        "outputs/behavior_signal_summary/dbh_redesign_h13_screening_50ep"
        if args.mode == "screen"
        else "outputs/behavior_signal_summary/dbh_redesign_h13_confirmation_200ep"
    )
    output_dir = root / (args.output_dir or default_dir)
    status_path = root / (args.status or f"{default_dir}/run_status.csv")
    expected_episodes = 50 if args.mode == "screen" else 200
    status_rows = read_csv(status_path)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError("H13 batch is incomplete; partial effectiveness analysis is prohibited")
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
    write_csv(
        output_dir / "run_integrity_and_neighbor_diagnostics.csv",
        audits,
        list(audits[0].keys()),
    )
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
