from __future__ import annotations

import argparse
from pathlib import Path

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


def render_report(status_rows, decisions, complete: bool) -> str:
    counts: dict[str, int] = {}
    for row in status_rows:
        status = row.get("status", "")
        counts[status] = counts.get(status, 0) + 1
    lines = [
        "# H5 Frozen-State FiLM 50-Episode Screening Decision",
        "",
        f"- Batch complete: `{complete}`",
        f"- Status counts: `{counts}`",
        "- Baseline: `PPO-LC` on unseen seeds 71/72/73.",
        "- Candidate: `DBH-LC-FiLM-PPO` with the original lane-count state.",
        "- Frozen gate: at least 2/3 queue wins and no worse than 1% mean degradation in travel time, delay, or throughput.",
        "- The 10% queue target remains aspirational and does not alter selection.",
        "",
    ]
    for item in decisions:
        lines.extend(
            [
                f"## {item['method']}",
                "",
                f"- Paired seeds: {item['paired_seeds']}",
                f"- Queue seed wins: {item['queue_seed_wins']}/3",
                f"- Mean queue improvement: {item['queue_improvement_mean_percent']:.3f}%",
                f"- Mean travel-time improvement: {item['travel_time_improvement_mean_percent']:.3f}%",
                f"- Mean delay improvement: {item['delay_improvement_mean_percent']:.3f}%",
                f"- Mean throughput improvement: {item['throughput_improvement_mean_percent']:.3f}%",
                f"- Guardrails pass: `{item['guardrails_pass']}`",
                f"- Screening gate pass: `{item['screening_gate_pass']}`",
                f"- Aspirational 10% queue target met: `{item['aspirational_10pct_queue_target_met']}`",
                "",
            ]
        )
    if not complete:
        lines.extend(["## Next action", "", "Wait for all six frozen runs; do not decide from partial seeds."])
    elif decisions and decisions[0]["screening_gate_pass"]:
        lines.extend(
            [
                "## Next action",
                "",
                "Advance H5 to the preregistered 200-episode confirmation seeds 81/82/83.",
            ]
        )
    else:
        lines.extend(
            [
                "## Next action",
                "",
                "Reject H5 and proceed to the orthogonal preregistered H4 parameter-sharing screen.",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the frozen H5 screening.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--status",
        default="outputs/behavior_signal_summary/dbh_redesign_h5_screening_50ep/run_status.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h5_screening_50ep",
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
        raise RuntimeError("H5 screening is incomplete; use --allow-partial only for audit")
    by_seed = collect_by_seed(root, status_rows)
    summary = summarize_methods(by_seed)
    paired = paired_improvements(by_seed)
    decisions = screening_decisions(paired)
    write_csv(
        output_dir / "summary_by_seed.csv",
        by_seed,
        ["method", "config", "seed", "travel_time", "queue", "delay", "throughput", "reward", "status", "log_path"],
    )
    summary_fields = ["method", "n_seeds"] + [
        field for metric in (*METRICS, "reward") for field in (f"{metric}_mean", f"{metric}_std")
    ]
    write_csv(output_dir / "summary_mean_std.csv", summary, summary_fields)
    paired_fields = ["method", "seed"] + [
        f"{metric}_improvement_percent" for metric in METRICS
    ] + ["queue_win"]
    write_csv(output_dir / "paired_improvement.csv", paired, paired_fields)
    decision_fields = [
        "method",
        "paired_seeds",
        "queue_seed_wins",
        *[
            field
            for metric in METRICS
            for field in (f"{metric}_improvement_mean_percent", f"{metric}_improvement_std_percent")
        ],
        "complete_three_seed_evidence",
        "guardrails_pass",
        "screening_gate_pass",
        "aspirational_10pct_queue_target_met",
    ]
    write_csv(output_dir / "screening_decision.csv", decisions, decision_fields)
    (output_dir / "screening_decision.md").write_text(
        render_report(status_rows, decisions, complete), encoding="utf-8"
    )
    print(f"complete={complete} by_seed={len(by_seed)} decisions={len(decisions)} output={output_dir}")


if __name__ == "__main__":
    main()

