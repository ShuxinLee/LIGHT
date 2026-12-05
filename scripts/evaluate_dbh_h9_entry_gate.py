from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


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


def coverage_snapshots(text: str) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    for line in text.splitlines():
        if "[H9OnlineVTypeCoverage] " in line:
            payload = line.split("[H9OnlineVTypeCoverage] ", 1)[1].strip()
        elif "[SharedDBHOnlineVTypeFiLMPPOH9Diagnostic]" in line and " provider=" in line:
            payload = line.split(" provider=", 1)[1].strip()
        else:
            continue
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            snapshots.append(value)
    return snapshots


def add(checks, name: str, passed: bool, detail: Any) -> None:
    checks.append((name, bool(passed), str(detail)))


def evaluate(root: Path):
    smoke_dir = root / "outputs/behavior_signal_summary/dbh_redesign_h9_smoke"
    status_path = smoke_dir / "run_status.csv"
    rows = load_status(status_path)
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
        log_path = root / row.get("log_path", "")
        exists = log_path.is_file()
        add(checks, f"log_exists:{row.get('method', '')}", exists, log_path)
        text = log_path.read_text(encoding="utf-8", errors="ignore") if exists else ""
        hits = [token for token in ERROR_TOKENS if token.lower() in text.lower()]
        add(checks, f"no_errors:{row.get('method', '')}", not hits, hits)
        add(checks, f"fixed_route_marker:{row.get('method', '')}", "fixed_route_path=True" in text, "runner boundary marker")
        add(checks, f"signal_only_marker:{row.get('method', '')}", "only_signal_control=True" in text, "runner boundary marker")
        if row.get("method") == "Shared-DBH-OnlineVType-FiLM-PPO":
            candidate_text = text
            add(checks, "candidate_h9_marker", "[SharedDBHOnlineVTypeFiLMPPOH9]" in text, "runtime marker")
        elif row.get("method") == "Shared-PPO-LC":
            add(checks, "baseline_does_not_read_h9_provider", "[H9OnlineVTypeCoverage]" not in text and "[SharedDBHOnlineVTypeFiLMPPOH9]" not in text, "provider isolation")

    snapshots = coverage_snapshots(candidate_text)
    snapshot = max(snapshots, key=lambda item: int(item.get("query_count", 0)), default={})
    add(checks, "coverage_snapshot_present", bool(snapshot), len(snapshots))
    add(checks, "all_three_labels", snapshot.get("all_three_labels_observed") is True, snapshot.get("type_counts", {}))
    add(checks, "observed_intersections_ge_12", int(snapshot.get("observed_intersection_count", 0)) >= 12, snapshot.get("observed_intersection_count", 0))
    add(checks, "nonfallback_fraction_ge_0p50", float(snapshot.get("nonfallback_fraction", 0.0)) >= 0.50, snapshot.get("nonfallback_fraction", 0.0))
    add(checks, "temporal_variation", snapshot.get("temporal_variation") is True, snapshot.get("temporal_variation"))
    add(checks, "spatial_variation", snapshot.get("spatial_variation") is True, snapshot.get("spatial_variation"))
    add(checks, "no_unknown_vtypes", not snapshot.get("unknown_type_counts", {}), snapshot.get("unknown_type_counts", {}))
    add(checks, "all_queries_reconciled", snapshot.get("all_queries_reconciled") is True, {
        "checks": snapshot.get("reconciliation_checks", 0),
        "failures": snapshot.get("reconciliation_failures", 0),
        "queries": snapshot.get("query_count", 0),
    })
    add(checks, "strict_unknown_types", snapshot.get("strict_unknown_types") is True, snapshot.get("strict_unknown_types"))
    passed = all(value for _, value, _ in checks)
    return passed, checks, counts, snapshot


def write_outputs(output_dir: Path, passed: bool, checks, counts, snapshot):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed,
        "screening_authorized": passed,
        "status_counts": counts,
        "coverage_snapshot": snapshot,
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
        "# H9 Coverage Probe and Paired Smoke Entry Gate",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**",
        "",
        "This gate checks source coverage, temporal/spatial variation, runtime integrity,",
        "and frozen signal-only boundaries. It does not compare smoke effectiveness.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend([
        "",
        "## Coverage snapshot",
        "",
        "```json",
        json.dumps(snapshot, indent=2, sort_keys=True),
        "```",
        "",
        "## Decision boundary",
        "",
        "- PASS authorizes only H9 50ep screening on frozen seeds 171/172/173.",
        "- Screening remains capped at max_parallel=2.",
        "- Confirmation seeds 181/182/183 remain unauthorized until the frozen screening gate passes.",
        "- No smoke metric was used to adapt the hypothesis, model, seeds, or thresholds.",
    ])
    (output_dir / "entry_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the frozen H9 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h9_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, snapshot = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(output_dir, passed, checks, counts, snapshot)
    print(f"H9 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
