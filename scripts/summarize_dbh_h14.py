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
        METRICS, collect_by_seed, improvement_percent, read_csv,
        sample_std, summarize_methods, write_csv,
    )
except ImportError:
    from summarize_dbh_redesign_v2 import (
        METRICS, collect_by_seed, improvement_percent, read_csv,
        sample_std, summarize_methods, write_csv,
    )


BASELINE_METHOD = "Shared-PPO-LC"
CANDIDATE_METHOD = "Shared-Recurrent-PPO"
HARMFUL_RE = re.compile(
    r"Traceback \(most recent call last\)|\bKilled\b|"
    r"CUDA[^\n]*(?:out of memory|OutOfMemory)|\bOutOfMemoryError\b|\bTypeError\b|"
    r"phase index|observation shape|action space error|reward shape|behavior_data error",
    re.IGNORECASE,
)
DIAGNOSTIC_RE = re.compile(
    r"SharedRecurrentPPOH14Diagnostic.*?"
    r"actor_residual_norm=(?P<actor_norm>[-+0-9.eE]+).*?"
    r"critic_residual_norm=(?P<critic_norm>[-+0-9.eE]+).*?"
    r"actor_logit_shift_abs_mean=(?P<logit_shift>[-+0-9.eE]+).*?"
    r"critic_value_shift_abs_mean=(?P<value_shift>[-+0-9.eE]+).*?"
    r"rollout_hidden_consistency_max_abs=(?P<consistency>[-+0-9.eE]+).*?"
    r"sequence_max_observed=(?P<sequence_max>\d+).*?"
    r"sequence_limit=(?P<sequence_limit>\d+).*?"
    r"no_cross_episode=(?P<no_cross_episode>True|False).*?"
    r"no_cross_intersection=(?P<no_cross_intersection>True|False).*?"
    r"observed_intersections=(?P<observed>\d+).*?"
    r"nonconstant_intersections=(?P<nonconstant>\d+).*?"
    r"finite_intersections=(?P<finite>\d+)"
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


def memory_snapshots(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if "[RecurrentMemoryH14] " not in line:
            continue
        payload = line.split("[RecurrentMemoryH14] ", 1)[1].strip()
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def summarize_memory(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ids = {str(row.get("intersection_id", "")) for row in rows if row.get("intersection_id")}
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get("intersection_id", ""))
        if key and int(row.get("query_count", 0)) >= int(latest.get(key, {}).get("query_count", -1)):
            latest[key] = row
    values = list(latest.values())
    return {
        "snapshot_count": len(rows),
        "unique_intersections": len(ids),
        "finite_all": bool(values) and all(
            int(row.get("query_count", 0)) > 0
            and int(row.get("finite_query_count", -1)) == int(row.get("query_count", 0))
            for row in values
        ),
        "nonconstant_all": bool(values) and all(
            int(row.get("nonconstant_query_count", 0)) > 0 for row in values
        ),
        "reset_all": bool(values) and all(int(row.get("reset_count", 0)) >= 1 for row in values),
        "width_valid": bool(values) and all(int(row.get("hidden_width", 0)) == 32 for row in values),
        "sequence_valid": bool(values) and all(int(row.get("sequence_length", 0)) == 16 for row in values),
        "causal_all": bool(values) and all(row.get("causal_local_history_only") is True for row in values),
        "per_intersection_all": bool(values) and all(row.get("per_intersection_hidden") is True for row in values),
        "no_cross_all": bool(values) and all(
            row.get("cross_intersection_carryover") is False
            and row.get("cross_episode_carryover") is False
            for row in values
        ),
        "read_only_all": bool(values) and all(row.get("read_only_observation") is True for row in values),
    }


def parse_diagnostics(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in DIAGNOSTIC_RE.finditer(text):
        value = match.groupdict()
        rows.append({
            "actor_norm": float(value["actor_norm"]),
            "critic_norm": float(value["critic_norm"]),
            "logit_shift": float(value["logit_shift"]),
            "value_shift": float(value["value_shift"]),
            "consistency": float(value["consistency"]),
            "sequence_max": int(value["sequence_max"]),
            "sequence_limit": int(value["sequence_limit"]),
            "no_cross_episode": value["no_cross_episode"] == "True",
            "no_cross_intersection": value["no_cross_intersection"] == "True",
            "observed": int(value["observed"]),
            "nonconstant": int(value["nonconstant"]),
            "finite": int(value["finite"]),
        })
    return rows


def audit_logs(
    root: Path, status_rows: list[dict[str, str]], expected_episodes: int
) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for status in status_rows:
        text = (root / status["log_path"]).read_text(encoding="utf-8", errors="ignore")
        is_candidate = status["method"] == CANDIDATE_METHOD
        memory = summarize_memory(memory_snapshots(text))
        diagnostics = parse_diagnostics(text)
        actor_norm = max((row["actor_norm"] for row in diagnostics), default=0.0)
        critic_norm = max((row["critic_norm"] for row in diagnostics), default=0.0)
        logit_shift = max((row["logit_shift"] for row in diagnostics), default=0.0)
        value_shift = max((row["value_shift"] for row in diagnostics), default=0.0)
        consistency = max((row["consistency"] for row in diagnostics), default=math.inf)
        memory_pass = (
            memory["snapshot_count"] >= 16 and memory["unique_intersections"] == 16
            and memory["finite_all"] and memory["nonconstant_all"] and memory["reset_all"]
            and memory["width_valid"] and memory["sequence_valid"] and memory["causal_all"]
            and memory["per_intersection_all"] and memory["no_cross_all"]
            and memory["read_only_all"]
        )
        learned_pass = bool(diagnostics) and actor_norm > 0.0 and critic_norm > 0.0
        learned_pass = learned_pass and logit_shift > 0.0 and value_shift > 0.0
        learned_pass = learned_pass and consistency <= 1e-6 and all(
            row["sequence_max"] <= 16 and row["sequence_limit"] == 16
            and row["no_cross_episode"] and row["no_cross_intersection"]
            and row["observed"] == 16 and row["nonconstant"] == 16
            and row["finite"] == 16 for row in diagnostics
        )
        audits.append({
            "run_name": status["run_name"], "method": status["method"],
            "seed": int(status["seed"]), "status": status["status"],
            "final_episode_present": f"episode:{expected_episodes}/{expected_episodes}" in text,
            "final_metrics_present": "Final Travel Time is" in text,
            "harmful_error_count": len(HARMFUL_RE.findall(text)),
            "fixed_route_marker_present": "fixed_route_path=True" in text,
            "signal_only_marker_present": "only_signal_control=True" in text,
            "h14_marker_present": "[SharedRecurrentPPOH14]" in text if is_candidate else True,
            "baseline_recurrent_isolated": (
                "[RecurrentMemoryH14]" not in text
                and "[SharedRecurrentPPOH14]" not in text
                and "[SharedRecurrentPPOH14Diagnostic]" not in text
            ) if not is_candidate else True,
            "diagnostic_count": len(diagnostics) if is_candidate else 0,
            "actor_recurrent_residual_norm_max": actor_norm if is_candidate else math.nan,
            "critic_recurrent_residual_norm_max": critic_norm if is_candidate else math.nan,
            "actor_logit_shift_abs_mean_max": logit_shift if is_candidate else math.nan,
            "critic_value_shift_abs_mean_max": value_shift if is_candidate else math.nan,
            "rollout_hidden_consistency_max_abs": consistency if is_candidate else math.nan,
            "memory_snapshot_count": memory["snapshot_count"] if is_candidate else 0,
            "memory_integrity_pass": memory_pass if is_candidate else True,
            "learned_recurrent_path_nonzero": learned_pass if is_candidate else True,
        })
    return audits


def decision(
    paired: list[dict[str, Any]], audits: list[dict[str, Any]], mode: str
) -> dict[str, Any]:
    queue_wins = sum(bool(row["queue_win"]) for row in paired)
    item: dict[str, Any] = {
        "mode": mode, "method": CANDIDATE_METHOD,
        "paired_seeds": len(paired), "queue_seed_wins": queue_wins,
    }
    for metric in METRICS:
        values = [float(row[f"{metric}_improvement_percent"]) for row in paired]
        item[f"{metric}_improvement_mean_percent"] = statistics.mean(values) if values else math.nan
        item[f"{metric}_improvement_std_percent"] = sample_std(values) if values else math.nan
    candidate_audits = [row for row in audits if row["method"] == CANDIDATE_METHOD]
    baseline_audits = [row for row in audits if row["method"] == BASELINE_METHOD]
    item["complete_three_seed_evidence"] = len(paired) == 3
    item["guardrails_pass"] = all(
        item[f"{metric}_improvement_mean_percent"] >= -1.0
        for metric in ("travel_time", "delay", "throughput")
    )
    item["mechanism_diagnostics_pass"] = len(candidate_audits) == 3 and all(
        row["h14_marker_present"] and row["diagnostic_count"] >= 1
        and row["memory_integrity_pass"] and row["learned_recurrent_path_nonzero"]
        for row in candidate_audits
    )
    item["baseline_isolation_pass"] = len(baseline_audits) == 3 and all(
        row["baseline_recurrent_isolated"] for row in baseline_audits
    )
    item["runtime_boundary_pass"] = len(audits) == 6 and all(
        row["final_episode_present"] and row["final_metrics_present"]
        and row["fixed_route_marker_present"] and row["signal_only_marker_present"]
        for row in audits
    )
    item["harmful_error_count"] = sum(int(row["harmful_error_count"]) for row in audits)
    common_gate = (
        item["complete_three_seed_evidence"] and queue_wins >= 2
        and item["guardrails_pass"] and item["mechanism_diagnostics_pass"]
        and item["baseline_isolation_pass"] and item["runtime_boundary_pass"]
        and item["harmful_error_count"] == 0
    )
    item["screening_gate_pass"] = common_gate if mode == "screen" else False
    item["confirmation_gate_pass"] = (
        common_gate and item["queue_improvement_mean_percent"] >= 10.0
    ) if mode == "confirm" else False
    item["aspirational_10pct_queue_target_met"] = (
        len(paired) == 3 and item["queue_improvement_mean_percent"] >= 10.0
    )
    item["decision_pass"] = item["screening_gate_pass"] if mode == "screen" else item["confirmation_gate_pass"]
    return item


def render_report(status_rows, result: dict[str, Any], mode: str) -> str:
    counts: dict[str, int] = {}
    for row in status_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    title = "Screening" if mode == "screen" else "Independent Confirmation"
    lines = [
        f"# H14 Causal Recurrent Memory {title} Decision", "",
        f"- Batch complete: `{len(status_rows) == 6 and counts.get('COMPLETED', 0) == 6}`",
        f"- Status counts: `{counts}`", f"- Baseline: `{BASELINE_METHOD}`.",
        f"- Candidate: `{CANDIDATE_METHOD}`.",
        "- Fixed OD, route paths, Scheme A reward, and signal-phase actions are unchanged.",
        "- Reward is not used for cross-method ranking.", "", "## Paired result", "",
        f"- Queue seed wins: {result['queue_seed_wins']}/3",
        f"- Mean queue improvement: {result['queue_improvement_mean_percent']:.3f}%",
        f"- Mean travel-time improvement: {result['travel_time_improvement_mean_percent']:.3f}%",
        f"- Mean delay improvement: {result['delay_improvement_mean_percent']:.3f}%",
        f"- Mean throughput improvement: {result['throughput_improvement_mean_percent']:.3f}%",
        f"- Guardrails pass: `{result['guardrails_pass']}`",
        f"- Recurrent diagnostics pass: `{result['mechanism_diagnostics_pass']}`",
        f"- Baseline isolation pass: `{result['baseline_isolation_pass']}`",
        f"- Runtime boundaries pass: `{result['runtime_boundary_pass']}`",
        f"- Harmful error count: {result['harmful_error_count']}",
        f"- Frozen {mode} gate pass: `{result['decision_pass']}`",
        f"- Frozen 10% confirmation target met: `{result['aspirational_10pct_queue_target_met']}`",
        "", "## Decision", "",
    ]
    if result["decision_pass"] and mode == "screen":
        lines.append("Authorize only the untouched H14 confirmation seeds 281/282/283.")
    elif result["decision_pass"]:
        lines.append("Retain H14 as independently confirmed causal-memory evidence.")
    else:
        lines.append("Reject H14 under the frozen gate and retain all negative runs.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen H14 evidence.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--status", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    default_dir = (
        "outputs/behavior_signal_summary/dbh_redesign_h14_screening_50ep"
        if args.mode == "screen"
        else "outputs/behavior_signal_summary/dbh_redesign_h14_confirmation_200ep"
    )
    output_dir = root / (args.output_dir or default_dir)
    status_path = root / (args.status or f"{default_dir}/run_status.csv")
    expected_episodes = 50 if args.mode == "screen" else 200
    status_rows = read_csv(status_path)
    complete = len(status_rows) == 6 and all(row.get("status") == "COMPLETED" for row in status_rows)
    if not complete:
        raise RuntimeError("H14 batch is incomplete; partial effectiveness analysis is prohibited")
    by_seed = collect_by_seed(root, status_rows)
    summary = summarize_methods(by_seed)
    paired = paired_improvements(by_seed)
    audits = audit_logs(root, status_rows, expected_episodes)
    result = decision(paired, audits, args.mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "summary_by_seed.csv", by_seed,
              ["method", "config", "seed", "travel_time", "queue", "delay", "throughput", "reward", "status", "log_path"])
    summary_fields = ["method", "n_seeds"] + [
        field for metric in (*METRICS, "reward") for field in (f"{metric}_mean", f"{metric}_std")
    ]
    write_csv(output_dir / "summary_mean_std.csv", summary, summary_fields)
    write_csv(output_dir / "paired_improvement.csv", paired,
              ["method", "seed", *[f"{metric}_improvement_percent" for metric in METRICS], "queue_win"])
    write_csv(output_dir / "run_integrity_and_recurrent_diagnostics.csv", audits, list(audits[0].keys()))
    write_csv(output_dir / "decision.csv", [result], list(result.keys()))
    (output_dir / "decision.md").write_text(render_report(status_rows, result, args.mode), encoding="utf-8")
    print(f"complete={complete} paired={len(paired)} mode={args.mode} gate={result['decision_pass']} queue_wins={result['queue_seed_wins']}")


if __name__ == "__main__":
    main()
