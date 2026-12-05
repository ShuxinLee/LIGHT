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
CANDIDATE_METHOD = "Shared-PPO-LocalCriticHeads"
HARMFUL_RE = re.compile(
    r"Traceback \(most recent call last\)|\bKilled\b|"
    r"CUDA[^\n]*(?:out of memory|OutOfMemory)|\bOutOfMemoryError\b|\bTypeError\b|"
    r"phase index|observation shape|action space error|reward shape|behavior_data error",
    re.IGNORECASE,
)
DIAGNOSTIC_RE = re.compile(
    r"SharedLocalCriticHeadsPPOH16Diagnostic.*?"
    r"update=(?P<update>\d+).*?"
    r"head_parameter_delta_min=(?P<delta_min>[-+0-9.eE]+).*?"
    r"head_parameter_delta_mean=(?P<delta_mean>[-+0-9.eE]+).*?"
    r"head_divergence_mean=(?P<divergence>[-+0-9.eE]+).*?"
    r"value_across_intersection_std=(?P<value_std>[-+0-9.eE]+).*?"
    r"routing_consistency_max_abs=(?P<routing>\d+).*?"
    r"linked_intersections=(?P<linked>\d+).*?"
    r"distinct_critic_heads=(?P<distinct>\d+).*?"
    r"finite_intersections=(?P<finite>\d+).*?"
    r"shared_actor=(?P<shared_actor>True|False).*?"
    r"shared_critic_trunk=(?P<shared_trunk>True|False).*?"
    r"behavior_input=(?P<behavior>True|False)"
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
                metric,
                float(baseline[seed][metric]),
                float(candidate[seed][metric]),
            )
        item["queue_win"] = item["queue_improvement_percent"] > 0.0
        rows.append(item)
    return rows


def head_snapshots(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if "[LocalCriticHeadH16] " not in line:
            continue
        payload = line.split("[LocalCriticHeadH16] ", 1)[1].strip()
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def summarize_heads(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get("intersection_id", ""))
        if key and int(row.get("update", 0)) >= int(
            latest.get(key, {}).get("update", -1)
        ):
            latest[key] = row
    values = list(latest.values())
    return {
        "snapshot_count": len(rows),
        "unique_intersections": len(latest),
        "finite_all": bool(values) and all(row.get("finite") is True for row in values),
        "routing_consistent_all": bool(values)
        and all(int(row.get("routing_consistency_error", -1)) == 0 for row in values),
        "shared_actor_all": bool(values)
        and all(row.get("shared_actor") is True for row in values),
        "shared_critic_trunk_all": bool(values)
        and all(row.get("shared_critic_trunk") is True for row in values),
        "local_scalar_head_all": bool(values)
        and all(row.get("local_scalar_critic_head") is True for row in values),
        "read_only_all": bool(values)
        and all(row.get("read_only_observation") is True for row in values),
        "behavior_off_all": bool(values)
        and all(row.get("behavior_input") is False for row in values),
        "heads_learned_all": bool(values)
        and all(float(row.get("head_parameter_delta_norm", 0.0)) > 0.0 for row in values),
        "value_finite_all": bool(values)
        and all(math.isfinite(float(row.get("value_mean", math.nan))) for row in values),
    }


def parse_diagnostics(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in DIAGNOSTIC_RE.finditer(text):
        value = match.groupdict()
        rows.append(
            {
                "update": int(value["update"]),
                "delta_min": float(value["delta_min"]),
                "delta_mean": float(value["delta_mean"]),
                "divergence": float(value["divergence"]),
                "value_std": float(value["value_std"]),
                "routing": int(value["routing"]),
                "linked": int(value["linked"]),
                "distinct": int(value["distinct"]),
                "finite": int(value["finite"]),
                "shared_actor": value["shared_actor"] == "True",
                "shared_trunk": value["shared_trunk"] == "True",
                "behavior": value["behavior"] == "True",
            }
        )
    return rows


def audit_logs(
    root: Path, status_rows: list[dict[str, str]], expected_episodes: int
) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for status in status_rows:
        text = (root / status["log_path"]).read_text(
            encoding="utf-8", errors="ignore"
        )
        is_candidate = status["method"] == CANDIDATE_METHOD
        heads = summarize_heads(head_snapshots(text))
        diagnostics = parse_diagnostics(text)
        mechanism_pass = (
            heads["snapshot_count"] >= 16
            and heads["unique_intersections"] == 16
            and heads["finite_all"]
            and heads["routing_consistent_all"]
            and heads["shared_actor_all"]
            and heads["shared_critic_trunk_all"]
            and heads["local_scalar_head_all"]
            and heads["read_only_all"]
            and heads["behavior_off_all"]
            and heads["heads_learned_all"]
            and heads["value_finite_all"]
            and bool(diagnostics)
            and all(
                row["delta_min"] > 0.0
                and row["delta_mean"] > 0.0
                and row["divergence"] > 0.0
                and row["value_std"] >= 0.0
                and row["routing"] == 0
                and row["linked"] == 16
                and row["distinct"] == 16
                and row["finite"] == 16
                and row["shared_actor"]
                and row["shared_trunk"]
                and not row["behavior"]
                for row in diagnostics
            )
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
                "h16_marker_present": "[SharedLocalCriticHeadsPPOH16]" in text
                if is_candidate
                else True,
                "baseline_head_isolated": (
                    "[LocalCriticHeadH16]" not in text
                    and "[SharedLocalCriticHeadsPPOH16]" not in text
                    and "[SharedLocalCriticHeadsPPOH16Diagnostic]" not in text
                )
                if not is_candidate
                else True,
                "diagnostic_count": len(diagnostics) if is_candidate else 0,
                "head_snapshot_count": heads["snapshot_count"] if is_candidate else 0,
                "head_integrity_pass": mechanism_pass if is_candidate else True,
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
        row["h16_marker_present"]
        and row["diagnostic_count"] >= 1
        and row["head_integrity_pass"]
        for row in candidate_audits
    )
    item["baseline_isolation_pass"] = len(baseline_audits) == 3 and all(
        row["baseline_head_isolated"] for row in baseline_audits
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


def render_report(status_rows, result: dict[str, Any], mode: str) -> str:
    counts: dict[str, int] = {}
    for row in status_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    title = "Screening" if mode == "screen" else "Independent Confirmation"
    lines = [
        f"# H16 Intersection-Specific Critic Heads {title} Decision",
        "",
        f"- Batch complete: `{len(status_rows) == 6 and counts.get('COMPLETED', 0) == 6}`",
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
        f"- Local-critic-head diagnostics pass: `{result['mechanism_diagnostics_pass']}`",
        f"- Baseline isolation pass: `{result['baseline_isolation_pass']}`",
        f"- Runtime boundaries pass: `{result['runtime_boundary_pass']}`",
        f"- Harmful error count: {result['harmful_error_count']}",
        f"- Frozen {mode} gate pass: `{result['decision_pass']}`",
        f"- Frozen 10% confirmation target met: `{result['aspirational_10pct_queue_target_met']}`",
        "",
        "## Decision",
        "",
    ]
    if result["decision_pass"] and mode == "screen":
        lines.append("Authorize only untouched H16 confirmation seeds 321/322/323.")
    elif result["decision_pass"]:
        lines.append("Retain H16 as independently confirmed local-value-head evidence.")
    else:
        lines.append("Reject H16 under the frozen gate and retain all negative runs.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen H16 evidence.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--status", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    default_dir = (
        "outputs/behavior_signal_summary/dbh_redesign_h16_screening_50ep"
        if args.mode == "screen"
        else "outputs/behavior_signal_summary/dbh_redesign_h16_confirmation_200ep"
    )
    output_dir = root / (args.output_dir or default_dir)
    status_path = root / (args.status or f"{default_dir}/run_status.csv")
    expected_episodes = 50 if args.mode == "screen" else 200
    status_rows = read_csv(status_path)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError(
            "H16 batch is incomplete; partial effectiveness analysis is prohibited"
        )
    by_seed = collect_by_seed(root, status_rows)
    summary = summarize_methods(by_seed)
    paired = paired_improvements(by_seed)
    audits = audit_logs(root, status_rows, expected_episodes)
    result = decision(paired, audits, args.mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "summary_by_seed.csv",
        by_seed,
        [
            "method",
            "config",
            "seed",
            "travel_time",
            "queue",
            "delay",
            "throughput",
            "reward",
            "status",
            "log_path",
        ],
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
        [
            "method",
            "seed",
            *[f"{metric}_improvement_percent" for metric in METRICS],
            "queue_win",
        ],
    )
    write_csv(
        output_dir / "run_integrity_and_head_diagnostics.csv",
        audits,
        list(audits[0].keys()),
    )
    write_csv(output_dir / "decision.csv", [result], list(result.keys()))
    (output_dir / "decision.md").write_text(
        render_report(status_rows, result, args.mode), encoding="utf-8"
    )
    print(
        f"complete={complete} paired={len(paired)} mode={args.mode} "
        f"gate={result['decision_pass']} queue_wins={result['queue_seed_wins']}"
    )


if __name__ == "__main__":
    main()
