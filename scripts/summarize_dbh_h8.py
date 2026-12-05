from __future__ import annotations

import argparse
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
CANDIDATE_METHOD = "Shared-DBH-Critic-FiLM-PPO"
HARMFUL_RE = re.compile(
    r"Traceback|Killed|CUDA.*out of memory|OutOfMemory|TypeError|"
    r"phase.*(?:index|error)|observation.*(?:shape|error)|"
    r"action.*(?:space|error)|reward.*(?:shape|error)|behavior_data.*error",
    re.IGNORECASE,
)
DIAGNOSTIC_RE = re.compile(
    r"SharedDBHCriticFiLMPPOH8Diagnostic.*?"
    r"reliability_mean=(?P<reliability>[-+0-9.eE]+).*?"
    r"observed_fraction=(?P<observed_fraction>[-+0-9.eE]+).*?"
    r"gamma_abs_mean=(?P<gamma>[-+0-9.eE]+).*?"
    r"beta_abs_mean=(?P<beta>[-+0-9.eE]+).*?"
    r"value_shift_abs_mean=(?P<value_shift>[-+0-9.eE]+).*?"
    r"observed_value_shift_abs_mean=(?P<observed_shift>[-+0-9.eE]+).*?"
    r"fallback_value_shift_abs_max=(?P<fallback_max>[-+0-9.eE]+).*?"
    r"value_mse=(?P<value_mse>[-+0-9.eE]+).*?"
    r"explained_variance=(?P<explained_variance>[-+0-9.eE]+)"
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


def audit_logs(root: Path, status_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for status in status_rows:
        log_path = root / status["log_path"]
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        diagnostics = [match.groupdict() for match in DIAGNOSTIC_RE.finditer(text)]
        is_candidate = status["method"] == CANDIDATE_METHOD

        def maximum(field: str) -> float:
            values = [float(item[field]) for item in diagnostics]
            return max(values) if values else 0.0

        reliability_max = maximum("reliability")
        observed_fraction_max = maximum("observed_fraction")
        gamma_max = maximum("gamma")
        beta_max = maximum("beta")
        value_shift_max = maximum("value_shift")
        observed_shift_max = maximum("observed_shift")
        fallback_max = maximum("fallback_max")
        value_mse_max = maximum("value_mse")
        explained_values = [float(item["explained_variance"]) for item in diagnostics]
        rows.append(
            {
                "run_name": status["run_name"],
                "method": status["method"],
                "seed": int(status["seed"]),
                "status": status["status"],
                "episode_50_present": "episode:50/50" in text,
                "final_metrics_present": "Final Travel Time is" in text,
                "harmful_error_count": len(HARMFUL_RE.findall(text)),
                "h8_marker_present": (
                    "[SharedDBHCriticFiLMPPOH8]" in text if is_candidate else True
                ),
                "diagnostic_count": len(diagnostics) if is_candidate else 0,
                "reliability_max": reliability_max if is_candidate else math.nan,
                "observed_fraction_max": observed_fraction_max if is_candidate else math.nan,
                "gamma_abs_max": gamma_max if is_candidate else math.nan,
                "beta_abs_max": beta_max if is_candidate else math.nan,
                "value_shift_abs_max": value_shift_max if is_candidate else math.nan,
                "observed_value_shift_abs_max": observed_shift_max if is_candidate else math.nan,
                "fallback_value_shift_abs_max": fallback_max if is_candidate else math.nan,
                "value_mse_max": value_mse_max if is_candidate else math.nan,
                "explained_variance_finite": (
                    bool(explained_values)
                    and all(math.isfinite(value) for value in explained_values)
                )
                if is_candidate
                else True,
                "candidate_conditioning_nonzero": (
                    reliability_max > 0.0
                    and observed_fraction_max > 0.0
                    and max(gamma_max, beta_max) > 0.0
                    and value_shift_max > 0.0
                    and observed_shift_max > 0.0
                )
                if is_candidate
                else True,
                "fallback_exact": fallback_max <= 1e-8 if is_candidate else True,
            }
        )
    return rows


def screening_decision(
    paired: list[dict[str, Any]], audits: list[dict[str, Any]]
) -> dict[str, Any]:
    queue_wins = sum(bool(row["queue_win"]) for row in paired)
    item: dict[str, Any] = {
        "method": CANDIDATE_METHOD,
        "paired_seeds": len(paired),
        "queue_seed_wins": queue_wins,
    }
    for metric in METRICS:
        values = [float(row[f"{metric}_improvement_percent"]) for row in paired]
        item[f"{metric}_improvement_mean_percent"] = statistics.mean(values) if values else math.nan
        item[f"{metric}_improvement_std_percent"] = sample_std(values) if values else math.nan
    candidate_audits = [row for row in audits if row["method"] == CANDIDATE_METHOD]
    item["complete_three_seed_evidence"] = len(paired) == 3
    item["guardrails_pass"] = all(
        item[f"{metric}_improvement_mean_percent"] >= -1.0
        for metric in ("travel_time", "delay", "throughput")
    )
    item["critic_diagnostics_pass"] = len(candidate_audits) == 3 and all(
        row["h8_marker_present"]
        and row["diagnostic_count"] >= 1
        and row["candidate_conditioning_nonzero"]
        and row["fallback_exact"]
        and row["explained_variance_finite"]
        for row in candidate_audits
    )
    item["harmful_error_count"] = sum(int(row["harmful_error_count"]) for row in audits)
    item["screening_gate_pass"] = (
        item["complete_three_seed_evidence"]
        and queue_wins >= 2
        and item["guardrails_pass"]
        and item["critic_diagnostics_pass"]
        and item["harmful_error_count"] == 0
    )
    item["aspirational_10pct_queue_target_met"] = (
        len(paired) == 3 and item["queue_improvement_mean_percent"] >= 10.0
    )
    return item


def render_report(
    status_rows: list[dict[str, str]], decision: dict[str, Any], complete: bool
) -> str:
    counts: dict[str, int] = {}
    for row in status_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    lines = [
        "# H8 Critic-Only Conditioning Screening Decision",
        "",
        f"- Batch complete: `{complete}`",
        f"- Status counts: `{counts}`",
        f"- Baseline: `{BASELINE_METHOD}`.",
        f"- Candidate: `{CANDIDATE_METHOD}`.",
        "- Frozen gate: at least 2/3 paired queue wins, no worse than 1% mean degradation in travel time, delay, or throughput, nonzero critic-conditioning diagnostics with exact fallback, and no harmful runtime error.",
        "- The 10% queue target remains a frozen confirmation criterion, not a screening-tuning objective.",
        "",
        "## Paired result",
        "",
        f"- Queue seed wins: {decision['queue_seed_wins']}/3",
        f"- Mean queue improvement: {decision['queue_improvement_mean_percent']:.3f}%",
        f"- Mean travel-time improvement: {decision['travel_time_improvement_mean_percent']:.3f}%",
        f"- Mean delay improvement: {decision['delay_improvement_mean_percent']:.3f}%",
        f"- Mean throughput improvement: {decision['throughput_improvement_mean_percent']:.3f}%",
        f"- Guardrails pass: `{decision['guardrails_pass']}`",
        f"- Critic diagnostics pass: `{decision['critic_diagnostics_pass']}`",
        f"- Harmful error count: {decision['harmful_error_count']}",
        f"- Screening gate pass: `{decision['screening_gate_pass']}`",
        f"- Aspirational 10% queue target met at screening: `{decision['aspirational_10pct_queue_target_met']}`",
        "",
        "## Decision",
        "",
    ]
    if not complete:
        lines.append("Wait for all six frozen runs.")
    elif decision["screening_gate_pass"]:
        lines.append(
            "Advance H8 without tuning to the frozen independent 200-episode confirmation seeds 161/162/163."
        )
    else:
        lines.append(
            "Reject H8 under the frozen screen and pivot the next protocol toward behavior-information support rather than another sparse-context fusion retune."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen H8 screening.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--status",
        default="outputs/behavior_signal_summary/dbh_redesign_h8_screening_50ep/run_status.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h8_screening_50ep",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    status_rows = read_csv(root / args.status)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError("H8 screening is incomplete")
    by_seed = collect_by_seed(root, status_rows)
    summary = summarize_methods(by_seed)
    paired = paired_improvements(by_seed)
    audits = audit_logs(root, status_rows)
    decision = screening_decision(paired, audits)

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
        output_dir / "run_integrity_and_critic_diagnostics.csv",
        audits,
        list(audits[0].keys()),
    )
    write_csv(output_dir / "screening_decision.csv", [decision], list(decision.keys()))
    (output_dir / "screening_decision.md").write_text(
        render_report(status_rows, decision, complete), encoding="utf-8"
    )
    print(
        f"complete={complete} paired={len(paired)} gate={decision['screening_gate_pass']} "
        f"queue_wins={decision['queue_seed_wins']}"
    )


if __name__ == "__main__":
    main()

