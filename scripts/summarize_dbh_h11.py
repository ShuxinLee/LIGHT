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
CANDIDATE_METHOD = "Shared-TemporalDelta-PPO"
HARMFUL_RE = re.compile(
    r"Traceback|Killed|CUDA.*out of memory|OutOfMemory|TypeError|"
    r"phase.*(?:index|error)|observation.*(?:shape|error)|"
    r"action.*(?:space|error)|reward.*(?:shape|error)|behavior_data.*error",
    re.IGNORECASE,
)
DIAGNOSTIC_RE = re.compile(
    r"SharedTemporalDeltaPPOH11Diagnostic.*?"
    r"actor_temporal_column_norm=(?P<actor_norm>[-+0-9.eE]+).*?"
    r"critic_temporal_column_norm=(?P<critic_norm>[-+0-9.eE]+).*?"
    r"actor_temporal_shift_abs_mean=(?P<actor_shift>[-+0-9.eE]+).*?"
    r"critic_temporal_shift_abs_mean=(?P<critic_shift>[-+0-9.eE]+).*?"
    r"action_kl_from_control_only=(?P<action_kl>[-+0-9.eE]+).*?"
    r"observed_intersections=(?P<observed>\d+).*?"
    r"nonconstant_intersections=(?P<nonconstant>\d+).*?"
    r"positive_intersections=(?P<positive>\d+).*?"
    r"negative_intersections=(?P<negative>\d+)"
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


def temporal_snapshots(text: str) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    for line in text.splitlines():
        if "[TemporalDeltaH11] " not in line:
            continue
        payload = line.split("[TemporalDeltaH11] ", 1)[1].strip()
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            snapshots.append(value)
    return snapshots


def summarize_temporal_snapshots(
    snapshots: list[dict[str, Any]],
) -> dict[str, Any]:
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
    return {
        "snapshot_count": len(snapshots),
        "observed_intersections": len(values),
        "nonconstant_intersections": sum(
            int(int(item.get("nonconstant_query_count", 0)) > 0) for item in values
        ),
        "positive_intersections": sum(
            int(int(item.get("positive_query_count", 0)) > 0) for item in values
        ),
        "negative_intersections": sum(
            int(int(item.get("negative_query_count", 0)) > 0) for item in values
        ),
        "finite": bool(values)
        and all(
            int(item.get("query_count", 0)) > 0
            and int(item.get("finite_query_count", -1))
            == int(item.get("query_count", 0))
            for item in values
        ),
        "scale_valid": bool(values)
        and all(float(item.get("delta_scale", math.nan)) == 20.0 for item in values),
        "clip_valid": bool(values)
        and all(item.get("delta_clip") == [-1.0, 1.0] for item in values),
        "source_valid": bool(values)
        and all(
            item.get("source") == "causal_action_time_lane_count_observation"
            for item in values
        ),
        "read_only": bool(values)
        and all(item.get("read_only") is True for item in values),
    }


def parse_diagnostics(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in DIAGNOSTIC_RE.finditer(text):
        values = match.groupdict()
        rows.append(
            {
                "actor_norm": float(values["actor_norm"]),
                "critic_norm": float(values["critic_norm"]),
                "actor_shift": float(values["actor_shift"]),
                "critic_shift": float(values["critic_shift"]),
                "action_kl": float(values["action_kl"]),
                "observed": int(values["observed"]),
                "nonconstant": int(values["nonconstant"]),
                "positive": int(values["positive"]),
                "negative": int(values["negative"]),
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
        temporal = summarize_temporal_snapshots(temporal_snapshots(text))
        diagnostics = parse_diagnostics(text)
        actor_norm = max((row["actor_norm"] for row in diagnostics), default=0.0)
        critic_norm = max((row["critic_norm"] for row in diagnostics), default=0.0)
        actor_shift = max((row["actor_shift"] for row in diagnostics), default=0.0)
        critic_shift = max((row["critic_shift"] for row in diagnostics), default=0.0)
        temporal_pass = (
            temporal["observed_intersections"] >= 12
            and temporal["nonconstant_intersections"] >= 12
            and temporal["positive_intersections"] >= 1
            and temporal["negative_intersections"] >= 1
            and temporal["finite"]
            and temporal["scale_valid"]
            and temporal["clip_valid"]
            and temporal["source_valid"]
            and temporal["read_only"]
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
                "h11_marker_present": "[SharedTemporalDeltaPPOH11]" in text if is_candidate else True,
                "baseline_temporal_isolated": (
                    "[TemporalDeltaH11]" not in text
                    and "[SharedTemporalDeltaPPOH11]" not in text
                    and "[SharedTemporalDeltaPPOH11Diagnostic]" not in text
                )
                if not is_candidate
                else True,
                "diagnostic_count": len(diagnostics) if is_candidate else 0,
                "actor_temporal_column_norm_max": actor_norm if is_candidate else math.nan,
                "critic_temporal_column_norm_max": critic_norm if is_candidate else math.nan,
                "actor_temporal_shift_abs_mean_max": actor_shift if is_candidate else math.nan,
                "critic_temporal_shift_abs_mean_max": critic_shift if is_candidate else math.nan,
                "temporal_observed_intersections": temporal["observed_intersections"] if is_candidate else 0,
                "temporal_nonconstant_intersections": temporal["nonconstant_intersections"] if is_candidate else 0,
                "temporal_positive_intersections": temporal["positive_intersections"] if is_candidate else 0,
                "temporal_negative_intersections": temporal["negative_intersections"] if is_candidate else 0,
                "temporal_integrity_pass": temporal_pass if is_candidate else True,
                "learned_temporal_columns_nonzero": (
                    len(diagnostics) >= 1
                    and actor_norm > 0.0
                    and critic_norm > 0.0
                    and actor_shift > 0.0
                    and critic_shift > 0.0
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
        row["h11_marker_present"]
        and row["diagnostic_count"] >= 1
        and row["temporal_integrity_pass"]
        and row["learned_temporal_columns_nonzero"]
        for row in candidate_audits
    )
    item["baseline_isolation_pass"] = len(baseline_audits) == 3 and all(
        row["baseline_temporal_isolated"] for row in baseline_audits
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
        f"# H11 Causal Temporal-Delta State {title} Decision",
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
        f"- Temporal diagnostics pass: `{result['mechanism_diagnostics_pass']}`",
        f"- Baseline temporal isolation pass: `{result['baseline_isolation_pass']}`",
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
        lines.append("Authorize the untouched H11 confirmation seeds 221/222/223.")
    elif result["decision_pass"]:
        lines.append("Retain H11 as independently confirmed temporal-state evidence.")
    else:
        lines.append("Reject H11 under the frozen gate and select an orthogonal falsifiable hypothesis.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen H11 evidence.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--status", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    default_dir = (
        "outputs/behavior_signal_summary/dbh_redesign_h11_screening_50ep"
        if args.mode == "screen"
        else "outputs/behavior_signal_summary/dbh_redesign_h11_confirmation_200ep"
    )
    output_dir = root / (args.output_dir or default_dir)
    status_path = root / (args.status or f"{default_dir}/run_status.csv")
    expected_episodes = 50 if args.mode == "screen" else 200
    status_rows = read_csv(status_path)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError("H11 batch is incomplete; partial effectiveness analysis is prohibited")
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
        output_dir / "run_integrity_and_temporal_diagnostics.csv",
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

