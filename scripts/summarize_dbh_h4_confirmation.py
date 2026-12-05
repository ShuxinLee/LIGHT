from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_redesign_v2 import (
        METRICS,
        collect_by_seed,
        paired_improvements,
        read_csv,
        screening_decisions,
        summarize_methods,
        write_csv,
    )
except ImportError:
    from summarize_dbh_redesign_v2 import (
        METRICS,
        collect_by_seed,
        paired_improvements,
        read_csv,
        screening_decisions,
        summarize_methods,
        write_csv,
    )


def confirmation_decisions(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decisions = screening_decisions(paired)
    for item in decisions:
        item["mean_queue_target_pass"] = item["queue_improvement_mean_percent"] >= 10.0
        item["confirmation_success"] = bool(
            item["complete_three_seed_evidence"]
            and item["queue_seed_wins"] >= 2
            and item["mean_queue_target_pass"]
            and item["guardrails_pass"]
        )
    return decisions


def render_report(
    status_rows: list[dict[str, str]],
    decisions: list[dict[str, Any]],
    complete: bool,
) -> str:
    counts: dict[str, int] = {}
    for row in status_rows:
        status = row.get("status", "")
        counts[status] = counts.get(status, 0) + 1
    lines = [
        "# H4 Independent 200-Episode Confirmation Decision",
        "",
        f"- Batch complete: `{complete}`",
        f"- Status counts: `{counts}`",
        "- Frozen confirmation seeds: 101/102/103.",
        "- Baseline: `PPO-LC`.",
        "- Candidate: `Shared-PPO-LC` with one shared actor/critic and per-intersection GAE boundaries before pooled PPO updates.",
        "- Success requires at least 10% mean queue reduction, at least 2/3 paired queue wins, and no worse than 1% mean degradation in travel time, delay, or throughput.",
        "- OD, route paths, action space, reward, evaluation metrics, and signal-only control remain frozen.",
        "",
    ]
    for item in decisions:
        lines.extend(
            [
                f"## {item['method']}",
                "",
                f"- Queue seed wins: {item['queue_seed_wins']}/3",
                f"- Mean queue improvement: {item['queue_improvement_mean_percent']:.3f}%",
                f"- Mean travel-time improvement: {item['travel_time_improvement_mean_percent']:.3f}%",
                f"- Mean delay improvement: {item['delay_improvement_mean_percent']:.3f}%",
                f"- Mean throughput improvement: {item['throughput_improvement_mean_percent']:.3f}%",
                f"- Mean queue target pass: `{item['mean_queue_target_pass']}`",
                f"- Guardrails pass: `{item['guardrails_pass']}`",
                f"- Confirmation success: `{item['confirmation_success']}`",
                "",
            ]
        )
    if not complete:
        lines.extend(["## Decision", "", "Wait for all six independent confirmation runs."])
    elif decisions and decisions[0]["confirmation_success"]:
        lines.extend(
            [
                "## Decision",
                "",
                "H4 is confirmed under the frozen success rule.",
            ]
        )
    else:
        lines.extend(
            [
                "## Decision",
                "",
                "H4 is not confirmed under the frozen 10% success rule. Preserve the reproducible paired improvement as a modest structural result and do not relabel it as target attainment.",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize H4 independent confirmation.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--status",
        default="outputs/behavior_signal_summary/dbh_redesign_h4_confirmation_200ep/run_status.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h4_confirmation_200ep",
    )
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    status_rows = read_csv(root / args.status)
    complete = len(status_rows) == 6 and all(
        row.get("status") == "COMPLETED" for row in status_rows
    )
    if not complete and not args.allow_partial:
        raise RuntimeError("H4 confirmation is incomplete; partial analysis is audit-only")

    by_seed = collect_by_seed(root, status_rows)
    summary = summarize_methods(by_seed)
    paired = paired_improvements(by_seed)
    decisions = confirmation_decisions(paired)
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
    decision_fields = [
        "method",
        "paired_seeds",
        "queue_seed_wins",
        *[
            field
            for metric in METRICS
            for field in (
                f"{metric}_improvement_mean_percent",
                f"{metric}_improvement_std_percent",
            )
        ],
        "complete_three_seed_evidence",
        "guardrails_pass",
        "mean_queue_target_pass",
        "confirmation_success",
    ]
    write_csv(output_dir / "confirmation_decision.csv", decisions, decision_fields)
    (output_dir / "confirmation_decision.md").write_text(
        render_report(status_rows, decisions, complete), encoding="utf-8"
    )
    print(
        f"complete={complete} by_seed={len(by_seed)} decisions={len(decisions)} "
        f"output={output_dir}"
    )


if __name__ == "__main__":
    main()
