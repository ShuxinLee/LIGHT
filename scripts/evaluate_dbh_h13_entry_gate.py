from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_h13 import (
        neighbor_context_snapshots,
        parse_diagnostics,
        summarize_neighbor_snapshots,
    )
except ImportError:
    from summarize_dbh_h13 import (
        neighbor_context_snapshots,
        parse_diagnostics,
        summarize_neighbor_snapshots,
    )


ERROR_TOKENS = (
    "Traceback (most recent call last)",
    "Killed",
    "TypeError",
    "CUDA out of memory",
    "OutOfMemoryError",
    "phase index",
    "observation shape",
    "action space",
    "reward shape",
    "behavior_data error",
)


def load_status(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def add(checks, name: str, passed: bool, detail: Any) -> None:
    checks.append((name, bool(passed), str(detail)))


def evaluate(root: Path):
    smoke_dir = root / "outputs/behavior_signal_summary/dbh_redesign_h13_smoke"
    rows = load_status(smoke_dir / "run_status.csv")
    checks = []
    add(checks, "status_rows", len(rows) == 2, len(rows))
    counts: dict[str, int] = {}
    for row in rows:
        status = row.get("status", "")
        counts[status] = counts.get(status, 0) + 1
    add(checks, "completed_2", counts.get("COMPLETED", 0) == 2, counts)
    add(checks, "failed_0", counts.get("FAILED", 0) == 0, counts)

    candidate_text = ""
    for row in rows:
        method = row.get("method", "")
        log_path = root / row.get("log_path", "")
        exists = log_path.is_file()
        add(checks, f"log_exists:{method}", exists, log_path)
        text = log_path.read_text(encoding="utf-8", errors="ignore") if exists else ""
        hits = [token for token in ERROR_TOKENS if token.lower() in text.lower()]
        add(checks, f"no_errors:{method}", not hits, hits)
        add(checks, f"episode_complete:{method}", "episode:1/1" in text, "one-episode smoke")
        add(checks, f"final_metrics:{method}", "Final Travel Time is" in text, "final test metrics")
        add(checks, f"fixed_route_marker:{method}", "fixed_route_path=True" in text, "runner marker")
        add(checks, f"signal_only_marker:{method}", "only_signal_control=True" in text, "runner marker")
        if method == "Shared-LocalNeighbor-PPO":
            candidate_text = text
            add(
                checks,
                "candidate_h13_marker",
                "[SharedLocalNeighborPPOH13]" in text,
                "runtime marker",
            )
        elif method == "Shared-PPO-LC":
            isolated = (
                "[LocalNeighborContextH13]" not in text
                and "[SharedLocalNeighborPPOH13]" not in text
                and "[SharedLocalNeighborPPOH13Diagnostic]" not in text
            )
            add(checks, "baseline_neighbor_context_isolated", isolated, "H13 isolation")

    context = summarize_neighbor_snapshots(neighbor_context_snapshots(candidate_text))
    diagnostics = parse_diagnostics(candidate_text)
    actor_norm = max((row["actor_norm"] for row in diagnostics), default=0.0)
    critic_norm = max((row["critic_norm"] for row in diagnostics), default=0.0)
    logit_shift = max((row["logit_shift"] for row in diagnostics), default=0.0)
    value_shift = max((row["value_shift"] for row in diagnostics), default=0.0)
    consistency = max((row["consistency"] for row in diagnostics), default=float("inf"))
    add(checks, "neighbor_snapshot_present", context["snapshot_count"] > 0, context["snapshot_count"])
    add(
        checks,
        "linked_intersections_16",
        context["linked_intersections_min"] == 16
        and context["linked_intersections_max"] == 16,
        (context["linked_intersections_min"], context["linked_intersections_max"]),
    )
    add(
        checks,
        "adjacency_edges_stable_nonzero",
        context["adjacency_edges_min"] > 0
        and context["adjacency_edges_min"] == context["adjacency_edges_max"],
        (context["adjacency_edges_min"], context["adjacency_edges_max"]),
    )
    add(
        checks,
        "degree_range_valid",
        context["degree_min"] >= 1 and context["degree_max"] <= 4,
        (context["degree_min"], context["degree_max"]),
    )
    add(checks, "neighbor_context_nonconstant", context["nonconstant_observed"], context["nonconstant_observed"])
    add(checks, "neighbor_context_finite", context["finite"], context["finite"])
    add(checks, "aggregation_frozen", context["aggregation_valid"], "synchronized_degree_normalized_one_hop_mean")
    add(checks, "actor_neighbor_context", context["actor_context"], context["actor_context"])
    add(checks, "critic_neighbor_context", context["critic_context"], context["critic_context"])
    add(checks, "read_only", context["read_only"], context["read_only"])
    add(checks, "diagnostic_present", bool(diagnostics), len(diagnostics))
    add(checks, "action_rollout_context_consistent", consistency <= 1e-6, consistency)
    add(checks, "actor_neighbor_columns_learned", actor_norm > 0.0, actor_norm)
    add(checks, "critic_neighbor_columns_learned", critic_norm > 0.0, critic_norm)
    add(checks, "actor_logit_shift_nonzero", logit_shift > 0.0, logit_shift)
    add(checks, "critic_value_shift_nonzero", value_shift > 0.0, value_shift)
    add(
        checks,
        "diagnostic_context_flags",
        bool(diagnostics)
        and all(row["actor_context"] and row["critic_context"] for row in diagnostics),
        diagnostics,
    )
    passed = all(value for _, value, _ in checks)
    return passed, checks, counts, context, diagnostics


def write_outputs(output_dir: Path, passed, checks, counts, context, diagnostics):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed,
        "screening_authorized": passed,
        "status_counts": counts,
        "neighbor_context_probe": context,
        "diagnostics": diagnostics,
        "checks": [
            {"check": name, "status": "PASS" if ok else "FAIL", "detail": detail}
            for name, ok, detail in checks
        ],
        "effectiveness_compared": False,
    }
    (output_dir / "entry_gate.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# H13 Local-Neighbor Probe and Paired Smoke Entry Gate",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**",
        "",
        "This gate checks frozen one-hop adjacency, synchronized action/rollout context,",
        "learned context columns, baseline isolation, and signal-only boundaries. It does",
        "not compare smoke effectiveness.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend(
        [
            "",
            "## Neighbor-context probe",
            "",
            "```json",
            json.dumps(context, indent=2, sort_keys=True),
            "```",
            "",
            "## Decision boundary",
            "",
            "- PASS authorizes only H13 50ep screening on frozen seeds 251/252/253.",
            "- Screening remains capped at max_parallel=2.",
            "- Confirmation seeds 261/262/263 remain unauthorized until screening passes.",
            "- Smoke metrics cannot adapt adjacency, seeds, architecture, or thresholds.",
        ]
    )
    (output_dir / "entry_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the frozen H13 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h13_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, context, diagnostics = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(output_dir, passed, checks, counts, context, diagnostics)
    print(f"H13 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
