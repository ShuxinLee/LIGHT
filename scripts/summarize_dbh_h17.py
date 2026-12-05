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
CANDIDATE_METHOD = "Shared-PhaseBehaviorResidual-PPO"
HARMFUL_RE = re.compile(
    r"Traceback \(most recent call last\)|\bKilled\b|"
    r"CUDA[^\n]*(?:out of memory|OutOfMemory)|\bOutOfMemoryError\b|\bTypeError\b|"
    r"phase index (?:error|out of range|invalid)|observation shape (?:error|mismatch)|"
    r"action space error|reward shape (?:error|mismatch)|behavior_data error",
    re.IGNORECASE,
)
PROVIDER_PREFIX = "[PhaseVTypeBehaviorH17] "
DIAGNOSTIC_PREFIX = "[SharedPhaseBehaviorResidualPPOH17Diagnostic] "


def _json_rows(text: str, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if prefix not in line:
            continue
        payload = line.split(prefix, 1)[1].strip()
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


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


def _latest_provider_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        intersection_id = str(row.get("intersection_id", ""))
        if not intersection_id:
            continue
        if int(row.get("query_count", 0)) >= int(
            latest.get(intersection_id, {}).get("query_count", -1)
        ):
            latest[intersection_id] = row
    return list(latest.values())


def summarize_provider(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latest = _latest_provider_rows(rows)
    labels = ("calm", "neutral", "aggressive")
    totals = {
        label: sum(int(row.get("type_counts", {}).get(label, 0)) for row in latest)
        for label in labels
    }
    mixtures: set[tuple[float, float, float]] = set()
    for row in latest:
        counts = row.get("type_counts", {})
        total = sum(int(counts.get(label, 0)) for label in labels)
        if total > 0:
            mixtures.add(
                tuple(round(int(counts.get(label, 0)) / total, 4) for label in labels)
            )
    observed = sum(int(int(row.get("observed_query_count", 0)) > 0) for row in latest)
    nonconstant = sum(
        int(int(row.get("nonconstant_action_query_count", 0)) > 0) for row in latest
    )
    temporal = sum(int(bool(row.get("temporal_variation"))) for row in latest)
    reconciliation_failures = sum(
        int(row.get("reconciliation_failures", 0)) for row in latest
    )
    unknown = sum(
        sum(int(value) for value in row.get("unknown_type_counts", {}).values())
        for row in latest
    )
    return {
        "snapshot_count": len(rows),
        "unique_intersections": len(latest),
        "observed_intersections": observed,
        "nonconstant_action_intersections": nonconstant,
        "temporal_variation_intersections": temporal,
        "spatial_mixture_count": len(mixtures),
        "spatial_variation": len(mixtures) > 1,
        "all_three_labels_observed": all(totals[label] > 0 for label in labels),
        "calm_count": totals["calm"],
        "neutral_count": totals["neutral"],
        "aggressive_count": totals["aggressive"],
        "reconciliation_failures": reconciliation_failures,
        "unknown_type_count": unknown,
        "read_only_all": bool(latest) and all(row.get("read_only") is True for row in latest),
        "current_step_only_all": bool(latest)
        and all(row.get("current_step_only") is True for row in latest),
    }


def provider_pass(summary: dict[str, Any]) -> bool:
    return bool(
        summary["unique_intersections"] == 16
        and summary["observed_intersections"] >= 12
        and summary["nonconstant_action_intersections"] >= 12
        and summary["temporal_variation_intersections"] >= 1
        and summary["spatial_variation"]
        and summary["all_three_labels_observed"]
        and summary["reconciliation_failures"] == 0
        and summary["unknown_type_count"] == 0
        and summary["read_only_all"]
        and summary["current_step_only_all"]
    )


def diagnostic_pass(rows: list[dict[str, Any]], provider: dict[str, Any]) -> bool:
    if not rows:
        return False
    return bool(
        provider_pass(provider)
        and all(
            int(row.get("provider_count", 0)) == 16
            and int(row.get("observed_intersections", 0)) >= 12
            and int(row.get("nonconstant_action_intersections", 0)) >= 12
            and int(row.get("reconciliation_failures", -1)) == 0
            and row.get("topology_valid") is True
            and math.isfinite(float(row.get("residual_abs_mean", math.nan)))
            and math.isfinite(float(row.get("action_kl_from_base", math.nan)))
            and float(row.get("phase_out_weight_norm", 0.0)) > 0.0
            for row in rows
        )
        and max(float(row.get("residual_abs_mean", 0.0)) for row in rows) > 0.0
    )


def aggregate_provider_pass(rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    return all(
        int(row.get("provider_count", 0)) == 16
        and int(row.get("observed_intersections", 0)) >= 12
        and int(row.get("nonconstant_action_intersections", 0)) >= 12
        and int(row.get("temporal_variation_intersections", 0)) >= 1
        and row.get("spatial_variation") is True
        and row.get("all_three_labels_observed") is True
        and int(row.get("reconciliation_failures", -1)) == 0
        and int(row.get("unknown_type_count", -1)) == 0
        and row.get("read_only_all") is True
        and row.get("current_step_only_all") is True
        and int(row.get("query_count_min", 0)) > 1
        and int(row.get("query_count_max", 0)) >= int(row.get("query_count_min", 0))
        and row.get("topology_valid") is True
        for row in rows
    )


def audit_logs(
    root: Path, status_rows: list[dict[str, str]], expected_episodes: int
) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for status in status_rows:
        text = (root / status["log_path"]).read_text(encoding="utf-8", errors="ignore")
        is_candidate = status["method"] == CANDIDATE_METHOD
        providers = summarize_provider(_json_rows(text, PROVIDER_PREFIX))
        diagnostics = _json_rows(text, DIAGNOSTIC_PREFIX)
        aggregate_integrity = aggregate_provider_pass(diagnostics)
        provider_integrity = provider_pass(providers) or aggregate_integrity
        residual_integrity = bool(
            diagnostics
            and provider_integrity
            and all(
                math.isfinite(float(row.get("residual_abs_mean", math.nan)))
                and math.isfinite(float(row.get("action_kl_from_base", math.nan)))
                and float(row.get("phase_out_weight_norm", 0.0)) > 0.0
                for row in diagnostics
            )
            and max(float(row.get("residual_abs_mean", 0.0)) for row in diagnostics) > 0.0
        )
        latest_diagnostic = diagnostics[-1] if diagnostics else {}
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
                "no_guidance_marker_present": "disable_route_guidance=True" in text,
                "no_reroute_marker_present": "disable_reroute=True" in text,
                "no_dynamic_assignment_marker_present": "disable_dynamic_assignment=True" in text,
                "h17_marker_present": "[SharedPhaseBehaviorResidualPPOH17]" in text
                if is_candidate
                else True,
                "baseline_provider_isolated": (
                    PROVIDER_PREFIX not in text
                    and "[SharedPhaseBehaviorResidualPPOH17]" not in text
                    and DIAGNOSTIC_PREFIX not in text
                )
                if not is_candidate
                else True,
                "diagnostic_count": len(diagnostics) if is_candidate else 0,
                "provider_snapshot_count": providers["snapshot_count"] if is_candidate else 0,
                "provider_unique_intersections": providers["unique_intersections"] if is_candidate else 0,
                "provider_observed_intersections": max(providers["observed_intersections"], int(latest_diagnostic.get("observed_intersections", 0))) if is_candidate else 0,
                "provider_nonconstant_action_intersections": max(providers["nonconstant_action_intersections"], int(latest_diagnostic.get("nonconstant_action_intersections", 0))) if is_candidate else 0,
                "provider_temporal_variation_intersections": max(providers["temporal_variation_intersections"], int(latest_diagnostic.get("temporal_variation_intersections", 0))) if is_candidate else 0,
                "provider_spatial_variation": (providers["spatial_variation"] or latest_diagnostic.get("spatial_variation") is True) if is_candidate else True,
                "provider_all_three_labels": (providers["all_three_labels_observed"] or latest_diagnostic.get("all_three_labels_observed") is True) if is_candidate else True,
                "provider_reconciliation_failures": max(providers["reconciliation_failures"], int(latest_diagnostic.get("reconciliation_failures", providers["reconciliation_failures"]))) if is_candidate else 0,
                "provider_unknown_type_count": max(providers["unknown_type_count"], int(latest_diagnostic.get("unknown_type_count", providers["unknown_type_count"]))) if is_candidate else 0,
                "provider_aggregate_integrity_pass": aggregate_integrity if is_candidate else True,
                "provider_integrity_pass": provider_integrity if is_candidate else True,
                "residual_activity_pass": residual_integrity if is_candidate else True,
                "residual_abs_mean_max": max(
                    (float(row.get("residual_abs_mean", 0.0)) for row in diagnostics),
                    default=0.0,
                )
                if is_candidate
                else math.nan,
                "action_kl_from_base_max": max(
                    (float(row.get("action_kl_from_base", 0.0)) for row in diagnostics),
                    default=0.0,
                )
                if is_candidate
                else math.nan,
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
        row["h17_marker_present"]
        and row["diagnostic_count"] >= 1
        and row["provider_integrity_pass"]
        and row["residual_activity_pass"]
        for row in candidate_audits
    )
    item["baseline_isolation_pass"] = len(baseline_audits) == 3 and all(
        row["baseline_provider_isolated"] for row in baseline_audits
    )
    item["runtime_boundary_pass"] = len(audits) == 6 and all(
        row["final_episode_present"]
        and row["final_metrics_present"]
        and row["fixed_route_marker_present"]
        and row["signal_only_marker_present"]
        and row["no_guidance_marker_present"]
        and row["no_reroute_marker_present"]
        and row["no_dynamic_assignment_marker_present"]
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
    item["aspirational_10pct_queue_target_met"] = bool(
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
        f"# H17 Phase-Conditioned Behavior Service {title} Decision",
        "",
        "- Batch complete: `True`",
        f"- Status counts: `{counts}`",
        f"- Baseline: `{BASELINE_METHOD}`.",
        f"- Candidate: `{CANDIDATE_METHOD}`.",
        "- H17 is a controlled synthetic information upper-bound test.",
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
        f"- Provider/residual diagnostics pass: `{result['mechanism_diagnostics_pass']}`",
        f"- Baseline isolation pass: `{result['baseline_isolation_pass']}`",
        f"- Runtime boundaries pass: `{result['runtime_boundary_pass']}`",
        f"- Harmful error count: {result['harmful_error_count']}",
        f"- Frozen {mode} gate pass: `{result['decision_pass']}`",
        f"- Frozen 10% queue target met: `{result['aspirational_10pct_queue_target_met']}`",
        "",
        "## Decision",
        "",
    ]
    if result["decision_pass"] and mode == "screen":
        lines.append("Authorize only untouched H17 confirmation seeds 341/342/343.")
    elif result["decision_pass"]:
        lines.append("Retain H17 as confirmed controlled upper-bound evidence.")
    else:
        lines.append("Reject H17 under the frozen gate and retain every negative run.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen complete H17 evidence.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--status", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    default_dir = (
        "outputs/behavior_signal_summary/dbh_redesign_h17_screening_50ep"
        if args.mode == "screen"
        else "outputs/behavior_signal_summary/dbh_redesign_h17_confirmation_200ep"
    )
    output_dir = root / (args.output_dir or default_dir)
    status_path = root / (args.status or f"{default_dir}/run_status.csv")
    expected_episodes = 50 if args.mode == "screen" else 200
    status_rows = read_csv(status_path)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError("H17 batch is incomplete; partial effectiveness analysis is prohibited")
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
        output_dir / "run_integrity_and_mechanism_diagnostics.csv",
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
