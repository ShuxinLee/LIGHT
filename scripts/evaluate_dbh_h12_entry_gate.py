from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_h12 import (
        global_context_snapshots,
        parse_diagnostics,
        summarize_global_context_snapshots,
    )
except ImportError:
    from summarize_dbh_h12 import (
        global_context_snapshots,
        parse_diagnostics,
        summarize_global_context_snapshots,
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
    smoke_dir = root / "outputs/behavior_signal_summary/dbh_redesign_h12_smoke"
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
        if method == "Shared-CentralizedCritic-PPO":
            candidate_text = text
            add(
                checks,
                "candidate_h12_marker",
                "[SharedCentralizedCriticPPOH12]" in text,
                "runtime marker",
            )
        elif method == "Shared-PPO-LC":
            isolated = (
                "[GlobalContextH12]" not in text
                and "[SharedCentralizedCriticPPOH12]" not in text
                and "[SharedCentralizedCriticPPOH12Diagnostic]" not in text
            )
            add(
                checks,
                "baseline_global_context_isolated",
                isolated,
                "global-context isolation",
            )

    global_context = summarize_global_context_snapshots(
        global_context_snapshots(candidate_text)
    )
    diagnostics = parse_diagnostics(candidate_text)
    global_norm = max((row["global_norm"] for row in diagnostics), default=0.0)
    value_shift = max((row["value_shift"] for row in diagnostics), default=0.0)
    add(
        checks,
        "global_context_snapshot_present",
        global_context["snapshot_count"] > 0,
        global_context["snapshot_count"],
    )
    add(
        checks,
        "linked_intersections_16",
        global_context["linked_intersections_min"] == 16
        and global_context["linked_intersections_max"] == 16,
        (
            global_context["linked_intersections_min"],
            global_context["linked_intersections_max"],
        ),
    )
    add(
        checks,
        "global_context_nonconstant",
        global_context["nonconstant"],
        global_context["nonconstant"],
    )
    add(checks, "global_context_finite", global_context["finite"], global_context["finite"])
    add(
        checks,
        "aggregation_frozen",
        global_context["aggregation_valid"],
        "synchronized_elementwise_mean",
    )
    add(
        checks,
        "actor_local_only",
        global_context["actor_local_only"],
        global_context["actor_local_only"],
    )
    add(
        checks,
        "critic_global_context",
        global_context["critic_global_context"],
        global_context["critic_global_context"],
    )
    add(checks, "read_only", global_context["read_only"], global_context["read_only"])
    add(checks, "diagnostic_present", bool(diagnostics), len(diagnostics))
    add(
        checks,
        "critic_global_columns_learned",
        global_norm > 0.0,
        global_norm,
    )
    add(checks, "critic_value_shift_nonzero", value_shift > 0.0, value_shift)
    add(
        checks,
        "diagnostic_actor_local_only",
        bool(diagnostics) and all(not row["actor_global"] for row in diagnostics),
        diagnostics,
    )
    passed = all(value for _, value, _ in checks)
    return passed, checks, counts, global_context, diagnostics


def write_outputs(
    output_dir: Path, passed: bool, checks, counts, global_context, diagnostics
):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed,
        "screening_authorized": passed,
        "status_counts": counts,
        "global_context_probe": global_context,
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
        "# H12 Centralized-Critic Probe and Paired Smoke Entry Gate",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**",
        "",
        "This gate checks synchronized global context, critic-column activity, actor",
        "isolation, runtime integrity, and frozen signal-only boundaries. It does not",
        "compare smoke effectiveness.",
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
            "## Global-context probe",
            "",
            "```json",
            json.dumps(global_context, indent=2, sort_keys=True),
            "```",
            "",
            "## Decision boundary",
            "",
            "- PASS authorizes only H12 50ep screening on frozen seeds 231/232/233.",
            "- Screening remains capped at max_parallel=2.",
            "- Confirmation seeds 241/242/243 remain unauthorized until screening passes.",
            "- No smoke metric may adapt aggregation, seeds, architecture, or thresholds.",
        ]
    )
    (output_dir / "entry_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the frozen H12 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h12_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, global_context, diagnostics = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(
        output_dir, passed, checks, counts, global_context, diagnostics
    )
    print(f"H12 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()


