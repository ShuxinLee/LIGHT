from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_h11 import (
        parse_diagnostics,
        summarize_temporal_snapshots,
        temporal_snapshots,
    )
except ImportError:
    from summarize_dbh_h11 import (
        parse_diagnostics,
        summarize_temporal_snapshots,
        temporal_snapshots,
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
    smoke_dir = root / "outputs/behavior_signal_summary/dbh_redesign_h11_smoke"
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
        if method == "Shared-TemporalDelta-PPO":
            candidate_text = text
            add(checks, "candidate_h11_marker", "[SharedTemporalDeltaPPOH11]" in text, "runtime marker")
        elif method == "Shared-PPO-LC":
            isolated = (
                "[TemporalDeltaH11]" not in text
                and "[SharedTemporalDeltaPPOH11]" not in text
                and "[SharedTemporalDeltaPPOH11Diagnostic]" not in text
            )
            add(checks, "baseline_temporal_isolated", isolated, "temporal isolation")

    temporal = summarize_temporal_snapshots(temporal_snapshots(candidate_text))
    diagnostics = parse_diagnostics(candidate_text)
    actor_norm = max((row["actor_norm"] for row in diagnostics), default=0.0)
    critic_norm = max((row["critic_norm"] for row in diagnostics), default=0.0)
    add(checks, "temporal_snapshot_present", temporal["snapshot_count"] > 0, temporal["snapshot_count"])
    add(checks, "observed_intersections_ge_12", temporal["observed_intersections"] >= 12, temporal["observed_intersections"])
    add(checks, "nonconstant_intersections_ge_12", temporal["nonconstant_intersections"] >= 12, temporal["nonconstant_intersections"])
    add(checks, "positive_change_present", temporal["positive_intersections"] >= 1, temporal["positive_intersections"])
    add(checks, "negative_change_present", temporal["negative_intersections"] >= 1, temporal["negative_intersections"])
    add(checks, "temporal_finite", temporal["finite"], temporal["finite"])
    add(checks, "scale_frozen", temporal["scale_valid"], "20.0")
    add(checks, "clip_frozen", temporal["clip_valid"], "[-1.0, 1.0]")
    add(checks, "source_causal", temporal["source_valid"], temporal["source_valid"])
    add(checks, "read_only", temporal["read_only"], temporal["read_only"])
    add(checks, "diagnostic_present", bool(diagnostics), len(diagnostics))
    add(checks, "actor_temporal_columns_learned", actor_norm > 0.0, actor_norm)
    add(checks, "critic_temporal_columns_learned", critic_norm > 0.0, critic_norm)
    passed = all(value for _, value, _ in checks)
    return passed, checks, counts, temporal, diagnostics


def write_outputs(output_dir: Path, passed: bool, checks, counts, temporal, diagnostics):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed,
        "screening_authorized": passed,
        "status_counts": counts,
        "temporal_probe": temporal,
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
        "# H11 Temporal Probe and Paired Smoke Entry Gate",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**",
        "",
        "This gate checks causal temporal observability, learned-column activity, runtime",
        "integrity, baseline isolation, and frozen signal-only boundaries. It does not",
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
            "## Temporal probe",
            "",
            "```json",
            json.dumps(temporal, indent=2, sort_keys=True),
            "```",
            "",
            "## Decision boundary",
            "",
            "- PASS authorizes only H11 50ep screening on frozen seeds 211/212/213.",
            "- Screening remains capped at max_parallel=2.",
            "- Confirmation seeds 221/222/223 remain unauthorized until screening passes.",
            "- No smoke metric may adapt the delta, seeds, architecture, or thresholds.",
        ]
    )
    (output_dir / "entry_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the frozen H11 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h11_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, temporal, diagnostics = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(output_dir, passed, checks, counts, temporal, diagnostics)
    print(f"H11 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

