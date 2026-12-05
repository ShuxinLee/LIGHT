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
CANDIDATE_METHOD = "Shared-DBH-OnlineVType-FiLM-PPO"
HARMFUL_RE = re.compile(
    r"Traceback|Killed|CUDA.*out of memory|OutOfMemory|TypeError|"
    r"phase.*(?:index|error)|observation.*(?:shape|error)|"
    r"action.*(?:space|error)|reward.*(?:shape|error)|behavior_data.*error",
    re.IGNORECASE,
)
DIAGNOSTIC_RE = re.compile(
    r"SharedDBHOnlineVTypeFiLMPPOH9Diagnostic.*?"
    r"reliability_mean=(?P<reliability>[-+0-9.eE]+).*?"
    r"gamma_abs_mean=(?P<gamma>[-+0-9.eE]+).*?"
    r"beta_abs_mean=(?P<beta>[-+0-9.eE]+).*?"
    r"observed_actor_shift_abs_mean=(?P<actor_shift>[-+0-9.eE]+).*?"
    r"observed_critic_shift_abs_mean=(?P<critic_shift>[-+0-9.eE]+).*?"
    r"fallback_actor_shift_abs_max=(?P<fallback_actor>[-+0-9.eE]+).*?"
    r"fallback_critic_shift_abs_max=(?P<fallback_critic>[-+0-9.eE]+).*?"
    r"provider=(?P<provider>\{.*\})"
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


def _provider_pass(provider: dict[str, Any]) -> bool:
    variation = bool(provider.get("temporal_variation")) or bool(
        provider.get("spatial_variation")
    )
    return bool(
        provider.get("all_three_labels_observed")
        and int(provider.get("observed_intersection_count", 0)) >= 12
        and float(provider.get("nonfallback_fraction", 0.0)) >= 0.50
        and variation
        and provider.get("all_queries_reconciled") is True
        and int(provider.get("reconciliation_failures", 0)) == 0
        and not provider.get("unknown_type_counts", {})
    )


def audit_logs(
    root: Path, status_rows: list[dict[str, str]], expected_episodes: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for status in status_rows:
        log_path = root / status["log_path"]
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        diagnostics = list(DIAGNOSTIC_RE.finditer(text))
        parsed = []
        for match in diagnostics:
            values = match.groupdict()
            try:
                provider = json.loads(values["provider"])
            except json.JSONDecodeError:
                provider = {}
            parsed.append((values, provider))
        latest_values, latest_provider = parsed[-1] if parsed else ({}, {})
        is_candidate = status["method"] == CANDIDATE_METHOD
        actor_shifts = [float(values["actor_shift"]) for values, _ in parsed]
        critic_shifts = [float(values["critic_shift"]) for values, _ in parsed]
        fallback_actor = [abs(float(values["fallback_actor"])) for values, _ in parsed]
        fallback_critic = [abs(float(values["fallback_critic"])) for values, _ in parsed]
        providers = [provider for _, provider in parsed]
        provider = max(
            providers,
            key=lambda item: int(item.get("query_count", 0)),
            default=latest_provider,
        )
        rows.append(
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
                "h9_marker_present": "[SharedDBHOnlineVTypeFiLMPPOH9]" in text if is_candidate else True,
                "baseline_provider_isolated": (
                    "[H9OnlineVTypeCoverage]" not in text
                    and "[SharedDBHOnlineVTypeFiLMPPOH9]" not in text
                )
                if not is_candidate
                else True,
                "diagnostic_count": len(parsed) if is_candidate else 0,
                "reliability_mean": float(latest_values.get("reliability", 0.0)) if is_candidate else math.nan,
                "gamma_abs_mean": float(latest_values.get("gamma", 0.0)) if is_candidate else math.nan,
                "beta_abs_mean": float(latest_values.get("beta", 0.0)) if is_candidate else math.nan,
                "observed_actor_shift_abs_mean_max": max(actor_shifts, default=0.0) if is_candidate else math.nan,
                "observed_critic_shift_abs_mean_max": max(critic_shifts, default=0.0) if is_candidate else math.nan,
                "fallback_actor_shift_abs_max": max(fallback_actor, default=0.0) if is_candidate else math.nan,
                "fallback_critic_shift_abs_max": max(fallback_critic, default=0.0) if is_candidate else math.nan,
                "provider_query_count": int(provider.get("query_count", 0)) if is_candidate else 0,
                "provider_nonfallback_fraction": float(provider.get("nonfallback_fraction", 0.0)) if is_candidate else math.nan,
                "provider_observed_intersections": int(provider.get("observed_intersection_count", 0)) if is_candidate else 0,
                "provider_all_three_labels": bool(provider.get("all_three_labels_observed")) if is_candidate else True,
                "provider_temporal_variation": bool(provider.get("temporal_variation")) if is_candidate else True,
                "provider_spatial_variation": bool(provider.get("spatial_variation")) if is_candidate else True,
                "provider_reconciliation_failures": int(provider.get("reconciliation_failures", 0)) if is_candidate else 0,
                "provider_unknown_type_count": sum(int(value) for value in provider.get("unknown_type_counts", {}).values()) if is_candidate else 0,
                "provider_integrity_pass": _provider_pass(provider) if is_candidate else True,
                "conditioning_nonzero": (
                    max(actor_shifts, default=0.0) > 0.0
                    and max(critic_shifts, default=0.0) > 0.0
                    and float(latest_values.get("reliability", 0.0)) > 0.0
                    and (
                        float(latest_values.get("gamma", 0.0)) > 0.0
                        or float(latest_values.get("beta", 0.0)) > 0.0
                    )
                )
                if is_candidate
                else True,
                "fallback_exact": (
                    max(fallback_actor, default=math.inf) <= 1e-9
                    and max(fallback_critic, default=math.inf) <= 1e-9
                )
                if is_candidate
                else True,
            }
        )
    return rows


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
        item[f"{metric}_improvement_mean_percent"] = statistics.mean(values) if values else math.nan
        item[f"{metric}_improvement_std_percent"] = sample_std(values) if values else math.nan
    candidate_audits = [row for row in audits if row["method"] == CANDIDATE_METHOD]
    baseline_audits = [row for row in audits if row["method"] == BASELINE_METHOD]
    item["complete_three_seed_evidence"] = len(paired) == 3
    item["guardrails_pass"] = all(
        item[f"{metric}_improvement_mean_percent"] >= -1.0
        for metric in ("travel_time", "delay", "throughput")
    )
    item["provider_diagnostics_pass"] = len(candidate_audits) == 3 and all(
        row["h9_marker_present"]
        and row["diagnostic_count"] >= 1
        and row["provider_integrity_pass"]
        and row["conditioning_nonzero"]
        and row["fallback_exact"]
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
        for row in audits
    )
    item["harmful_error_count"] = sum(int(row["harmful_error_count"]) for row in audits)
    common_gate = (
        item["complete_three_seed_evidence"]
        and queue_wins >= 2
        and item["guardrails_pass"]
        and item["provider_diagnostics_pass"]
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
        f"# H9 Synchronized Online Behavior Support {title} Decision",
        "",
        f"- Batch complete: `{complete}`",
        f"- Status counts: `{counts}`",
        f"- Baseline: `{BASELINE_METHOD}`.",
        f"- Candidate: `{CANDIDATE_METHOD}`.",
        "- H9 is a controlled information-support upper bound, not a deployable method claim.",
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
        f"- Provider/FiLM diagnostics pass: `{result['provider_diagnostics_pass']}`",
        f"- Baseline provider isolation pass: `{result['baseline_isolation_pass']}`",
        f"- Runtime boundaries pass: `{result['runtime_boundary_pass']}`",
        f"- Harmful error count: {result['harmful_error_count']}",
        f"- Frozen {mode} gate pass: `{result['decision_pass']}`",
        f"- Frozen 10% queue target met: `{result['aspirational_10pct_queue_target_met']}`",
        "",
        "## Decision",
        "",
    ]
    if not complete:
        lines.append("Wait for all six frozen runs; no partial effectiveness interpretation is allowed.")
    elif result["decision_pass"] and mode == "screen":
        lines.append("Authorize the untouched H9 confirmation seeds 181/182/183.")
    elif result["decision_pass"]:
        lines.append("Retain H9 as confirmed controlled upper-bound evidence and design a deployable causal estimator.")
    else:
        lines.append("Reject H9 under the frozen gate and select a new falsifiable mechanism before any new run.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen H9 evidence.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--status", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    default_dir = (
        "outputs/behavior_signal_summary/dbh_redesign_h9_screening_50ep"
        if args.mode == "screen"
        else "outputs/behavior_signal_summary/dbh_redesign_h9_confirmation_200ep"
    )
    output_dir = root / (args.output_dir or default_dir)
    status_path = root / (args.status or f"{default_dir}/run_status.csv")
    expected_episodes = 50 if args.mode == "screen" else 200
    status_rows = read_csv(status_path)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError("H9 batch is incomplete; partial effectiveness analysis is prohibited")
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
    write_csv(output_dir / "run_integrity_and_provider_diagnostics.csv", audits, list(audits[0].keys()))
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

