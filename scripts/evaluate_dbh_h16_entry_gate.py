from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_h16 import (
        head_snapshots,
        parse_diagnostics,
        summarize_heads,
    )
except ImportError:
    from summarize_dbh_h16 import (
        head_snapshots,
        parse_diagnostics,
        summarize_heads,
    )


ERROR_TOKENS = (
    "Traceback (most recent call last)",
    "Killed",
    "TypeError",
    "CUDA out of memory",
    "OutOfMemoryError",
    "phase index",
    "observation shape",
    "action space error",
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
    smoke_dir = root / "outputs/behavior_signal_summary/dbh_redesign_h16_smoke"
    rows = load_status(smoke_dir / "run_status.csv")
    checks = []
    pre_run = root / "outputs/behavior_signal_summary/dbh_redesign_h16_pre_run/pre_run_audit.md"
    pre_run_text = (
        pre_run.read_text(encoding="utf-8", errors="ignore") if pre_run.exists() else ""
    )
    add(checks, "pre_run_audit_passed", "Overall: **PASS**" in pre_run_text, pre_run)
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
        if method == "Shared-PPO-LocalCriticHeads":
            candidate_text = text
            add(
                checks,
                "candidate_h16_marker",
                "[SharedLocalCriticHeadsPPOH16]" in text,
                "runtime marker",
            )
        elif method == "Shared-PPO-LC":
            isolated = (
                "[LocalCriticHeadH16]" not in text
                and "[SharedLocalCriticHeadsPPOH16]" not in text
                and "[SharedLocalCriticHeadsPPOH16Diagnostic]" not in text
            )
            add(checks, "baseline_head_isolated", isolated, "H16 isolation")

    heads = summarize_heads(head_snapshots(candidate_text))
    diagnostics = parse_diagnostics(candidate_text)
    add(checks, "head_snapshots_present", heads["snapshot_count"] >= 16, heads["snapshot_count"])
    add(checks, "linked_intersections_16", heads["unique_intersections"] == 16, heads["unique_intersections"])
    for key in (
        "finite_all",
        "routing_consistent_all",
        "shared_actor_all",
        "shared_critic_trunk_all",
        "local_scalar_head_all",
        "read_only_all",
        "behavior_off_all",
        "heads_learned_all",
        "value_finite_all",
    ):
        add(checks, key, heads[key], heads[key])
    add(checks, "diagnostic_present", bool(diagnostics), len(diagnostics))
    diagnostic_valid = bool(diagnostics) and all(
        row["delta_min"] > 0.0
        and row["delta_mean"] > 0.0
        and row["divergence"] > 0.0
        and row["value_std"] >= 0.0
        and row["routing"] == 0
        and row["linked"] == 16
        and row["distinct"] == 16
        and row["finite"] == 16
        and row["shared_actor"]
        and row["shared_trunk"]
        and not row["behavior"]
        for row in diagnostics
    )
    add(checks, "aggregate_head_diagnostics", diagnostic_valid, diagnostics)
    return all(value for _, value, _ in checks), checks, counts, heads, diagnostics


def write_outputs(output_dir: Path, passed, checks, counts, heads, diagnostics) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed,
        "screening_authorized": passed,
        "status_counts": counts,
        "local_critic_head_probe": heads,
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
        "# H16 Local Critic Head Probe and Paired Smoke Entry Gate",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**",
        "",
        "This gate checks exact actor sharing, shared-critic-trunk/local-head",
        "structure, learned head paths, routing, baseline isolation, and frozen",
        "signal-only boundaries. Smoke effectiveness is deliberately not compared.",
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
            "## Local critic head probe",
            "",
            "```json",
            json.dumps(heads, indent=2, sort_keys=True),
            "```",
            "",
            "## Decision boundary",
            "",
            "- PASS authorizes only H16 50ep screening on frozen seeds 311/312/313.",
            "- Screening remains capped at max_parallel=2.",
            "- Confirmation seeds 321/322/323 remain unauthorized until screening passes.",
            "- Smoke metrics cannot adapt heads, seeds, architecture, or thresholds.",
        ]
    )
    (output_dir / "entry_gate_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen H16 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h16_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, heads, diagnostics = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(output_dir, passed, checks, counts, heads, diagnostics)
    print(f"H16 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
