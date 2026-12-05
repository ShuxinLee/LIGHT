from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path
from typing import Any, Iterable


BASELINE_METHOD = "PPO-LC"
LOWER_IS_BETTER = ("queue", "travel_time", "delay")
METRICS = (*LOWER_IS_BETTER, "throughput")
FINAL_RE = re.compile(
    r"Final Travel Time is\s+(?P<travel_time>[-+0-9.eE]+),\s*"
    r"mean rewards:\s*(?P<reward>[-+0-9.eE]+),\s*"
    r"queue:\s*(?P<queue>[-+0-9.eE]+),\s*"
    r"delay:\s*(?P<delay>[-+0-9.eE]+),\s*"
    r"throughput:\s*(?P<throughput>[-+0-9.eE]+)",
    re.IGNORECASE,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_final_metrics(text: str) -> dict[str, float]:
    matches = list(FINAL_RE.finditer(text))
    if not matches:
        raise ValueError("final test metrics not found")
    values = matches[-1].groupdict()
    return {name: float(value) for name, value in values.items()}


def collect_by_seed(root: Path, status_rows: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for status_row in status_rows:
        if status_row.get("status") != "COMPLETED":
            continue
        log_path = root / status_row["log_path"]
        if not log_path.exists():
            raise FileNotFoundError(log_path)
        metrics = parse_final_metrics(log_path.read_text(encoding="utf-8", errors="ignore"))
        collected.append(
            {
                "method": status_row["method"],
                "config": status_row["config"],
                "seed": int(status_row["seed"]),
                **metrics,
                "status": status_row["status"],
                "log_path": status_row["log_path"],
            }
        )
    return sorted(collected, key=lambda row: (str(row["method"]), int(row["seed"])))


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize_methods(by_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = sorted({str(row["method"]) for row in by_seed})
    summary: list[dict[str, Any]] = []
    for method in methods:
        rows = [row for row in by_seed if row["method"] == method]
        item: dict[str, Any] = {"method": method, "n_seeds": len(rows)}
        for metric in (*METRICS, "reward"):
            values = [float(row[metric]) for row in rows]
            item[f"{metric}_mean"] = statistics.mean(values)
            item[f"{metric}_std"] = sample_std(values)
        summary.append(item)
    return summary


def improvement_percent(metric: str, baseline: float, candidate: float) -> float:
    if math.isclose(baseline, 0.0):
        raise ZeroDivisionError(f"baseline {metric} is zero")
    if metric in LOWER_IS_BETTER:
        return (baseline - candidate) / baseline * 100.0
    if metric == "throughput":
        return (candidate - baseline) / baseline * 100.0
    raise KeyError(metric)


def paired_improvements(by_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline = {
        int(row["seed"]): row for row in by_seed if row["method"] == BASELINE_METHOD
    }
    candidates = sorted({str(row["method"]) for row in by_seed if row["method"] != BASELINE_METHOD})
    paired: list[dict[str, Any]] = []
    for method in candidates:
        candidate_by_seed = {
            int(row["seed"]): row for row in by_seed if row["method"] == method
        }
        for seed in sorted(set(baseline) & set(candidate_by_seed)):
            base = baseline[seed]
            candidate = candidate_by_seed[seed]
            row: dict[str, Any] = {"method": method, "seed": seed}
            for metric in METRICS:
                row[f"{metric}_improvement_percent"] = improvement_percent(
                    metric, float(base[metric]), float(candidate[metric])
                )
            row["queue_win"] = row["queue_improvement_percent"] > 0.0
            paired.append(row)
    return paired


def screening_decisions(
    paired: list[dict[str, Any]],
    expected_seeds: int = 3,
    queue_target_percent: float = 10.0,
    guardrail_percent: float = -1.0,
) -> list[dict[str, Any]]:
    methods = sorted({str(row["method"]) for row in paired})
    decisions: list[dict[str, Any]] = []
    for method in methods:
        rows = [row for row in paired if row["method"] == method]
        item: dict[str, Any] = {
            "method": method,
            "paired_seeds": len(rows),
            "queue_seed_wins": sum(bool(row["queue_win"]) for row in rows),
        }
        for metric in METRICS:
            values = [float(row[f"{metric}_improvement_percent"]) for row in rows]
            item[f"{metric}_improvement_mean_percent"] = statistics.mean(values) if values else math.nan
            item[f"{metric}_improvement_std_percent"] = sample_std(values) if values else math.nan
        complete = len(rows) == expected_seeds
        paired_gate = item["queue_seed_wins"] >= 2
        guardrails = all(
            item[f"{metric}_improvement_mean_percent"] >= guardrail_percent
            for metric in ("travel_time", "delay", "throughput")
        )
        item["complete_three_seed_evidence"] = complete
        item["guardrails_pass"] = guardrails
        item["screening_gate_pass"] = complete and paired_gate and guardrails
        item["aspirational_10pct_queue_target_met"] = (
            complete and item["queue_improvement_mean_percent"] >= queue_target_percent
        )
        decisions.append(item)
    return decisions


def render_decision_report(
    status_rows: list[dict[str, str]], decisions: list[dict[str, Any]], complete: bool
) -> str:
    counts: dict[str, int] = {}
    for row in status_rows:
        status = row.get("status", "")
        counts[status] = counts.get(status, 0) + 1
    lines = [
        "# DBH-DRL v2 50-Episode Screening Decision",
        "",
        f"- Batch complete: `{complete}`",
        f"- Status counts: `{counts}`",
        "- Baseline: `PPO-LC`",
        "- Frozen gate: queue improves in at least 2/3 paired seeds, mean travel time/delay/throughput degradation is no worse than 1%, and no harmful run error is present.",
        "- The 10% queue reduction is an aspirational target, not a selection constraint to tune after seeing results.",
        "",
        "## Candidate decisions",
        "",
    ]
    for item in decisions:
        lines.extend(
            [
                f"### {item['method']}",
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
    eligible = [item for item in decisions if item["screening_gate_pass"]]
    if complete and eligible:
        best = max(eligible, key=lambda item: item["queue_improvement_mean_percent"])
        lines.extend(
            [
                "## Next action",
                "",
                f"Advance `{best['method']}` to the frozen independent-seed 200-episode confirmation.",
            ]
        )
    elif complete:
        lines.extend(
            [
                "## Next action",
                "",
                "No candidate passes the frozen gate. Preserve the negative batch and test the next orthogonal, predeclared hypothesis rather than tuning seeds or metric definitions.",
            ]
        )
    else:
        lines.extend(["## Next action", "", "Wait for the complete frozen batch; do not rank partial results."])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize DBH-DRL v2 screening results.")
    parser.add_argument(
        "--status",
        default="outputs/behavior_signal_summary/dbh_redesign_v2_screening_50ep/run_status.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_v2_screening_50ep",
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    status_path = root / args.status
    output_dir = root / args.output_dir
    status_rows = read_csv(status_path)
    complete = len(status_rows) == 12 and all(row.get("status") == "COMPLETED" for row in status_rows)
    if not complete and not args.allow_partial:
        raise RuntimeError("screening batch is incomplete; use --allow-partial only for an audit preview")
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
    paired_fields = ["method", "seed"] + [f"{metric}_improvement_percent" for metric in METRICS] + ["queue_win"]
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
        render_decision_report(status_rows, decisions, complete), encoding="utf-8"
    )
    print(f"complete={complete} by_seed={len(by_seed)} decisions={len(decisions)} output={output_dir}")


if __name__ == "__main__":
    main()

