from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_h10 import pressure_snapshots, summarize_pressure_snapshots
except ImportError:
    from summarize_dbh_h10 import pressure_snapshots, summarize_pressure_snapshots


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
    smoke_dir = root / "outputs/behavior_signal_summary/dbh_redesign_h10_smoke"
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
        add(checks, f"fixed_route_marker:{method}", "fixed_route_path=True" in text, "runner boundary marker")
        add(checks, f"signal_only_marker:{method}", "only_signal_control=True" in text, "runner boundary marker")
        if method == "Shared-PressureResidual-PPO":
            candidate_text = text
            add(checks, "candidate_h10_marker", "[SharedPressureResidualPPOH10]" in text, "runtime marker")
        elif method == "Shared-PPO-LC":
            isolated = (
                "[PhasePressureH10]" not in text
                and "[SharedPressureResidualPPOH10]" not in text
                and "[SharedPressureResidualPPOH10Diagnostic]" not in text
            )
            add(checks, "baseline_pressure_isolated", isolated, "pressure-provider isolation")

    pressure = summarize_pressure_snapshots(pressure_snapshots(candidate_text))
    add(checks, "pressure_snapshot_present", pressure["snapshot_count"] > 0, pressure["snapshot_count"])
    add(checks, "observed_intersections_ge_12", pressure["observed_intersections"] >= 12, pressure["observed_intersections"])
    add(checks, "nonconstant_intersections_ge_12", pressure["nonconstant_intersections"] >= 12, pressure["nonconstant_intersections"])
    add(checks, "distinct_preferred_phases_ge_2", len(pressure["preferred_phases"]) >= 2, pressure["preferred_phases"])
    add(checks, "pressure_finite", pressure["finite"], pressure["finite"])
    add(checks, "normalization_frozen", pressure["normalization_valid"], "per_intersection_max_abs_floor_1")
    add(checks, "provider_read_only", pressure["read_only"], pressure["read_only"])
    passed = all(value for _, value, _ in checks)
    return passed, checks, counts, pressure


def write_outputs(output_dir: Path, passed: bool, checks, counts, pressure):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed,
        "screening_authorized": passed,
        "status_counts": counts,
        "pressure_probe": pressure,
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
        "# H10 Pressure Probe and Paired Smoke Entry Gate",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**",
        "",
        "This gate checks action-specific pressure observability, runtime integrity, baseline",
        "isolation, and frozen signal-only boundaries. It does not compare smoke effectiveness.",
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
            "## Pressure probe",
            "",
            "```json",
            json.dumps(pressure, indent=2, sort_keys=True),
            "```",
            "",
            "## Decision boundary",
            "",
            "- PASS authorizes only H10 50ep screening on frozen seeds 191/192/193.",
            "- Screening remains capped at max_parallel=2.",
            "- Confirmation seeds 201/202/203 remain unauthorized until the frozen screening gate passes.",
            "- No smoke metric was used to adapt the hypothesis, residual, seeds, or thresholds.",
        ]
    )
    (output_dir / "entry_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the frozen H10 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h10_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, pressure = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(output_dir, passed, checks, counts, pressure)
    print(f"H10 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
