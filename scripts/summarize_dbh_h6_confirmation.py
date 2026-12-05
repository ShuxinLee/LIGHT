from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_h6 import (
        CANDIDATE_METHOD,
        audit_logs,
        paired_improvements,
    )
    from .summarize_dbh_redesign_v2 import (
        METRICS,
        collect_by_seed,
        read_csv,
        summarize_methods,
        write_csv,
    )
except ImportError:
    from summarize_dbh_h6 import (
        CANDIDATE_METHOD,
        audit_logs,
        paired_improvements,
    )
    from summarize_dbh_redesign_v2 import (
        METRICS,
        collect_by_seed,
        read_csv,
        summarize_methods,
        write_csv,
    )


def confirmation_decision(
    paired: list[dict[str, Any]], audits: list[dict[str, Any]]
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "method": CANDIDATE_METHOD,
        "paired_seeds": len(paired),
        "queue_seed_wins": sum(bool(row["queue_win"]) for row in paired),
    }
    for metric in METRICS:
        values = [float(row[f"{metric}_improvement_percent"]) for row in paired]
        item[f"{metric}_improvement_mean_percent"] = (
            sum(values) / len(values) if values else math.nan
        )
    candidate_audits = [row for row in audits if row["method"] == CANDIDATE_METHOD]
    item["complete_three_seed_evidence"] = len(paired) == 3
    item["queue_target_pass"] = (
        item["complete_three_seed_evidence"]
        and item["queue_improvement_mean_percent"] >= 10.0
    )
    item["paired_win_rule_pass"] = (
        item["complete_three_seed_evidence"] and item["queue_seed_wins"] >= 2
    )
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
    item["confirmation_success"] = (
        item["complete_three_seed_evidence"]
        and item["queue_target_pass"]
        and item["paired_win_rule_pass"]
        and item["guardrails_pass"]
        and item["behavior_diagnostics_pass"]
        and item["harmful_error_count"] == 0
    )
    return item


def augment_confirmation_integrity(
    root: Path,
    status_rows: list[dict[str, str]],
    audits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace the screening episode marker with 200-episode completion evidence.

    This is a reporting-only integrity check. It does not alter any frozen metric,
    threshold, paired comparison, or confirmation decision field.
    """
    status_by_run = {row["run_name"]: row for row in status_rows}
    for audit in audits:
        status = status_by_run[audit["run_name"]]
        log_text = (root / status["log_path"]).read_text(
            encoding="utf-8", errors="ignore"
        )
        audit.pop("episode_50_present", None)
        audit["episode_200_present"] = "episode:200/200" in log_text
        audit["status_last_episode_200"] = status.get("last_episode") == "200"
        audit["exit_code_zero"] = status.get("exit_code") == "0"
        audit["completion_integrity_pass"] = (
            status.get("status") == "COMPLETED"
            and audit["episode_200_present"]
            and audit["status_last_episode_200"]
            and audit["exit_code_zero"]
            and audit["final_metrics_present"]
        )
    return audits


def render_report(
    status_rows: list[dict[str, str]], decision: dict[str, Any], complete: bool
) -> str:
    counts: dict[str, int] = {}
    for row in status_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    lines = [
        "# H6 Independent 200-Episode Confirmation Decision",
        "",
        f"- Batch complete: `{complete}`",
        f"- Status counts: `{counts}`",
        "- Frozen independent seeds: 121/122/123.",
        "- Baseline: `Shared-PPO-LC`.",
        "- Candidate: `Shared-DBH-FiLM-PPO`.",
        "- Frozen success rule: at least 10% mean queue reduction, at least 2/3 paired queue wins, no worse than 1% mean degradation in travel time, delay, or throughput, valid behavior-conditioning diagnostics, and no harmful runtime error.",
        "",
        "## Paired confirmation result",
        "",
        f"- Queue seed wins: {decision['queue_seed_wins']}/3",
        f"- Mean queue improvement: {decision['queue_improvement_mean_percent']:.3f}%",
        f"- Mean travel-time improvement: {decision['travel_time_improvement_mean_percent']:.3f}%",
        f"- Mean delay improvement: {decision['delay_improvement_mean_percent']:.3f}%",
        f"- Mean throughput improvement: {decision['throughput_improvement_mean_percent']:.3f}%",
        f"- 10% queue target pass: `{decision['queue_target_pass']}`",
        f"- Paired-win rule pass: `{decision['paired_win_rule_pass']}`",
        f"- Guardrails pass: `{decision['guardrails_pass']}`",
        f"- Behavior diagnostics pass: `{decision['behavior_diagnostics_pass']}`",
        f"- Harmful error count: {decision['harmful_error_count']}",
        f"- Confirmation success: `{decision['confirmation_success']}`",
        "",
        "## Decision",
        "",
    ]
    if not complete:
        lines.append("Wait for all six frozen confirmation runs; do not analyze partial pairs.")
    elif decision["confirmation_success"]:
        lines.append(
            "H6 is confirmed under the preregistered rule and becomes the leading validated candidate for the fixed-route, signal-only setting."
        )
    else:
        lines.append(
            "H6 is rejected under the preregistered confirmation rule. Preserve the result and move to a pre-registered orthogonal hypothesis rather than tuning around these seeds."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize H6 independent confirmation.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--status",
        default="outputs/behavior_signal_summary/dbh_redesign_h6_confirmation_200ep/run_status.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h6_confirmation_200ep",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    status_rows = read_csv(root / args.status)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete:
        raise RuntimeError("H6 confirmation is incomplete")

    by_seed = collect_by_seed(root, status_rows)
    summary = summarize_methods(by_seed)
    paired = paired_improvements(by_seed)
    audits = augment_confirmation_integrity(
        root, status_rows, audit_logs(root, status_rows)
    )
    decision = confirmation_decision(paired, audits)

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
    write_csv(output_dir / "confirmation_decision.csv", [decision], list(decision.keys()))
    (output_dir / "confirmation_decision.md").write_text(
        render_report(status_rows, decision, complete), encoding="utf-8"
    )
    print(
        f"complete={complete} paired={len(paired)} "
        f"success={decision['confirmation_success']}"
    )


if __name__ == "__main__":
    main()
