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
CANDIDATE_METHOD = "Shared-DBH-FiLM-PPO"
HARMFUL_RE = re.compile(
    r"Traceback|Killed|CUDA.*out of memory|OutOfMemory|TypeError|"
    r"phase.*(?:index|error)|observation.*(?:shape|error)|"
    r"action.*(?:space|error)|reward.*(?:shape|error)|behavior_data.*error",
    re.IGNORECASE,
)
DIAGNOSTIC_RE = re.compile(
    r"SharedDBHFiLMPPOH6Diagnostic.*?reliability_mean=(?P<reliability>[-+0-9.eE]+)"
    r".*?gamma_abs_mean=(?P<gamma>[-+0-9.eE]+)"
    r".*?beta_abs_mean=(?P<beta>[-+0-9.eE]+)"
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
        diagnostics = list(DIAGNOSTIC_RE.finditer(text))
        latest = diagnostics[-1].groupdict() if diagnostics else {}
        reliability = float(latest.get("reliability", 0.0))
        gamma = float(latest.get("gamma", 0.0))
        beta = float(latest.get("beta", 0.0))
        is_candidate = status["method"] == CANDIDATE_METHOD
        rows.append(
            {
                "run_name": status["run_name"],
                "method": status["method"],
                "seed": int(status["seed"]),
                "status": status["status"],
                "episode_50_present": "episode:50/50" in text,
                "final_metrics_present": "Final Travel Time is" in text,
                "harmful_error_count": len(HARMFUL_RE.findall(text)),
                "h6_marker_present": "[SharedDBHFiLMPPOH6]" in text if is_candidate else True,
                "diagnostic_count": len(diagnostics) if is_candidate else 0,
                "reliability_mean": reliability if is_candidate else math.nan,
                "gamma_abs_mean": gamma if is_candidate else math.nan,
                "beta_abs_mean": beta if is_candidate else math.nan,
                "candidate_conditioning_nonzero": (
                    reliability > 0.0 and (gamma > 0.0 or beta > 0.0)
                )
                if is_candidate
                else True,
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
        item[f"{metric}_improvement_mean_percent"] = (
            statistics.mean(values) if values else math.nan
        )
        item[f"{metric}_improvement_std_percent"] = (
            sample_std(values) if values else math.nan
        )
    candidate_audits = [row for row in audits if row["method"] == CANDIDATE_METHOD]
    item["complete_three_seed_evidence"] = len(paired) == 3
    item["guardrails_pass"] = all(
        item[f"{metric}_improvement_mean_percent"] >= -1.0
        for metric in ("travel_time", "delay", "throughput")
    )
    item["behavior_diagnostics_pass"] = len(candidate_audits) == 3 and all(
        row["h6_marker_present"]
        and row["diagnostic_count"] >= 1
        and row["candidate_conditioning_nonzero"]
        for row in candidate_audits
    )
    item["harmful_error_count"] = sum(int(row["harmful_error_count"]) for row in audits)
    item["screening_gate_pass"] = (
        item["complete_three_seed_evidence"]
        and queue_wins >= 2
        and item["guardrails_pass"]
        and item["behavior_diagnostics_pass"]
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
        "# H6 Behavior-Conditioned Parameter-Sharing Screening Decision",
        "",
        f"- Batch complete: `{complete}`",
        f"- Status counts: `{counts}`",
        f"- Baseline: `{BASELINE_METHOD}`.",
        f"- Candidate: `{CANDIDATE_METHOD}`.",
        "- Frozen gate: at least 2/3 paired queue wins, no worse than 1% mean degradation in travel time, delay, or throughput, nonzero behavior-conditioning diagnostics, and no harmful runtime error.",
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
        f"- Behavior diagnostics pass: `{decision['behavior_diagnostics_pass']}`",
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
            "Advance H6 to the frozen independent 200-episode confirmation seeds 121/122/123."
        )
    else:
        lines.append(
            "Reject H6 under the frozen screen and pre-register the next orthogonal hypothesis before any new run."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize H6 screening.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--status",
        default="outputs/behavior_signal_summary/dbh_redesign_h6_screening_50ep/run_status.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h6_screening_50ep",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    status_rows = read_csv(root / args.status)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError("H6 screening is incomplete")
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
        output_dir / "run_integrity_and_behavior_diagnostics.csv",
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
