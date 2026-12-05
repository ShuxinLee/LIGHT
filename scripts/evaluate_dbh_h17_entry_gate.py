from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.audit_dbh_h17_pre_run import run_audit
from scripts.summarize_dbh_h17 import (
    BASELINE_METHOD,
    CANDIDATE_METHOD,
    audit_logs,
)
from scripts.summarize_dbh_redesign_v2 import read_csv


def add(checks, name: str, passed: bool, detail: Any) -> None:
    checks.append((name, bool(passed), str(detail)))


def evaluate(root: Path):
    checks = []
    static_pass, static_checks = run_audit(root)
    add(checks, "post_smoke_static_audit", static_pass, f"{sum(ok for _, ok, _ in static_checks)}/{len(static_checks)}")
    status_path = root / "outputs/behavior_signal_summary/dbh_redesign_h17_smoke/run_status.csv"
    add(checks, "smoke_status_exists", status_path.exists(), status_path)
    if not status_path.exists():
        return False, checks, {}, []
    status_rows = read_csv(status_path)
    counts: dict[str, int] = {}
    for row in status_rows:
        counts[row.get("status", "")] = counts.get(row.get("status", ""), 0) + 1
    add(checks, "paired_smoke_rows", len(status_rows) == 2, len(status_rows))
    add(checks, "paired_methods", {row.get("method") for row in status_rows} == {BASELINE_METHOD, CANDIDATE_METHOD}, sorted({row.get("method") for row in status_rows}))
    add(checks, "seed_331_only", {int(row.get("seed", 0)) for row in status_rows} == {331}, sorted({row.get("seed") for row in status_rows}))
    add(checks, "completed_2", counts.get("COMPLETED", 0) == 2, counts)
    add(checks, "failed_0", counts.get("FAILED", 0) == 0, counts)
    add(checks, "running_0", counts.get("RUNNING", 0) == 0, counts)
    add(checks, "pending_0", counts.get("PENDING", 0) == 0, counts)
    if len(status_rows) != 2:
        return False, checks, counts, []

    audits = audit_logs(root, status_rows, expected_episodes=1)
    candidate = [row for row in audits if row["method"] == CANDIDATE_METHOD]
    baseline = [row for row in audits if row["method"] == BASELINE_METHOD]
    add(checks, "final_episode_and_metrics", all(row["final_episode_present"] and row["final_metrics_present"] for row in audits), audits)
    add(checks, "harmful_errors_zero", sum(int(row["harmful_error_count"]) for row in audits) == 0, audits)
    add(checks, "fixed_route_signal_only_boundaries", all(
        row["fixed_route_marker_present"]
        and row["signal_only_marker_present"]
        and row["no_guidance_marker_present"]
        and row["no_reroute_marker_present"]
        and row["no_dynamic_assignment_marker_present"]
        for row in audits
    ), audits)
    add(checks, "baseline_provider_isolated", len(baseline) == 1 and baseline[0]["baseline_provider_isolated"], baseline)
    add(checks, "candidate_marker_present", len(candidate) == 1 and candidate[0]["h17_marker_present"], candidate)
    add(checks, "candidate_diagnostic_present", len(candidate) == 1 and candidate[0]["diagnostic_count"] >= 1, candidate)
    add(checks, "sixteen_provider_intersections", len(candidate) == 1 and candidate[0]["provider_unique_intersections"] == 16, candidate)
    add(checks, "observed_at_least_twelve", len(candidate) == 1 and candidate[0]["provider_observed_intersections"] >= 12, candidate)
    add(checks, "nonconstant_actions_at_least_twelve", len(candidate) == 1 and candidate[0]["provider_nonconstant_action_intersections"] >= 12, candidate)
    add(checks, "temporal_variation", len(candidate) == 1 and candidate[0]["provider_temporal_variation_intersections"] >= 1, candidate)
    add(checks, "spatial_variation", len(candidate) == 1 and candidate[0]["provider_spatial_variation"], candidate)
    add(checks, "all_three_labels_observed", len(candidate) == 1 and candidate[0]["provider_all_three_labels"], candidate)
    add(checks, "reconciliation_exact", len(candidate) == 1 and candidate[0]["provider_reconciliation_failures"] == 0, candidate)
    add(checks, "unknown_types_zero", len(candidate) == 1 and candidate[0]["provider_unknown_type_count"] == 0, candidate)
    add(checks, "provider_integrity", len(candidate) == 1 and candidate[0]["provider_integrity_pass"], candidate)
    add(checks, "residual_became_active", len(candidate) == 1 and candidate[0]["residual_activity_pass"], candidate)
    add(checks, "residual_nonzero_finite", len(candidate) == 1 and candidate[0]["residual_abs_mean_max"] > 0.0, candidate)
    return all(ok for _, ok, _ in checks), checks, counts, audits


def write_outputs(output_dir: Path, passed, checks, counts, audits) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed,
        "screening_authorized": passed,
        "status_counts": counts,
        "audits": audits,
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
        "# H17 Mechanism Probe and Paired Smoke Entry Gate",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**",
        "",
        "This gate checks provider observability, topology-aligned variation, residual",
        "activity, baseline isolation, and frozen runtime boundaries. Smoke",
        "effectiveness is deliberately not compared.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = str(detail).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend(
        [
            "",
            "## Decision boundary",
            "",
            "- PASS authorizes only H17 50ep screening on frozen seeds 331/332/333.",
            "- Screening remains capped at max_parallel=2.",
            "- Confirmation seeds 341/342/343 remain unauthorized until screening passes.",
            "- Smoke metrics cannot adapt seeds, architecture, scale, or thresholds.",
        ]
    )
    (output_dir / "entry_gate_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen H17 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h17_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, audits = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(output_dir, passed, checks, counts, audits)
    print(f"H17 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
