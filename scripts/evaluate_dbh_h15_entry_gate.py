from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_h15 import (
        adapter_snapshots, parse_diagnostics, summarize_adapters,
    )
except ImportError:
    from summarize_dbh_h15 import (
        adapter_snapshots, parse_diagnostics, summarize_adapters,
    )


ERROR_TOKENS = (
    "Traceback (most recent call last)", "Killed", "TypeError",
    "CUDA out of memory", "OutOfMemoryError", "phase index",
    "observation shape", "action space error", "reward shape", "behavior_data error",
)


def load_status(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def add(checks, name: str, passed: bool, detail: Any) -> None:
    checks.append((name, bool(passed), str(detail)))


def evaluate(root: Path):
    smoke_dir = root / "outputs/behavior_signal_summary/dbh_redesign_h15_smoke"
    rows = load_status(smoke_dir / "run_status.csv")
    checks = []
    pre_run = root / "outputs/behavior_signal_summary/dbh_redesign_h15_pre_run/pre_run_audit.md"
    pre_run_text = pre_run.read_text(encoding="utf-8", errors="ignore") if pre_run.exists() else ""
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
        if method == "Shared-PPO-LocalAdapters":
            candidate_text = text
            add(checks, "candidate_h15_marker", "[SharedLocalAdapterPPOH15]" in text, "runtime marker")
        elif method == "Shared-PPO-LC":
            isolated = (
                "[LocalAdapterH15]" not in text
                and "[SharedLocalAdapterPPOH15]" not in text
                and "[SharedLocalAdapterPPOH15Diagnostic]" not in text
            )
            add(checks, "baseline_adapter_isolated", isolated, "H15 isolation")

    adapters = summarize_adapters(adapter_snapshots(candidate_text))
    diagnostics = parse_diagnostics(candidate_text)
    add(checks, "adapter_snapshots_present", adapters["snapshot_count"] >= 16, adapters["snapshot_count"])
    add(checks, "linked_intersections_16", adapters["unique_intersections"] == 16, adapters["unique_intersections"])
    add(checks, "finite_all", adapters["finite_all"], adapters["finite_all"])
    add(checks, "rank4_all", adapters["rank4_all"], adapters["rank4_all"])
    add(checks, "routing_consistent_all", adapters["routing_consistent_all"], adapters["routing_consistent_all"])
    add(checks, "shared_trunks_all", adapters["shared_trunks_all"], adapters["shared_trunks_all"])
    add(checks, "local_adapters_all", adapters["local_adapter_all"], adapters["local_adapter_all"])
    add(checks, "observation_read_only", adapters["read_only_all"], adapters["read_only_all"])
    add(checks, "behavior_input_off", adapters["behavior_off_all"], adapters["behavior_off_all"])
    add(checks, "actor_adapters_learned", adapters["actor_up_nonzero_all"], adapters["actor_up_nonzero_all"])
    add(checks, "critic_adapters_learned", adapters["critic_up_nonzero_all"], adapters["critic_up_nonzero_all"])
    add(checks, "actor_shift_nonzero", adapters["actor_shift_nonzero_any"], adapters["actor_shift_nonzero_any"])
    add(checks, "critic_shift_nonzero", adapters["critic_shift_nonzero_any"], adapters["critic_shift_nonzero_any"])
    add(checks, "diagnostic_present", bool(diagnostics), len(diagnostics))
    diagnostic_valid = bool(diagnostics) and all(
        row["rank"] == 4 and row["actor_min"] > 0.0 and row["critic_min"] > 0.0
        and row["logit_shift"] > 0.0 and row["value_shift"] > 0.0
        and row["routing"] == 0 and row["linked"] == 16
        and row["actor_distinct"] == 16 and row["critic_distinct"] == 16
        and row["finite"] == 16 and not row["behavior"]
        for row in diagnostics
    )
    add(checks, "aggregate_adapter_diagnostics", diagnostic_valid, diagnostics)
    return all(value for _, value, _ in checks), checks, counts, adapters, diagnostics


def write_outputs(output_dir: Path, passed, checks, counts, adapters, diagnostics) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed,
        "screening_authorized": passed,
        "status_counts": counts,
        "local_adapter_probe": adapters,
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
        "# H15 Local-Adapter Probe and Paired Smoke Entry Gate", "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**", "",
        "This gate checks shared-trunk/local-adapter structure, learned adapter",
        "paths, sample routing, baseline isolation, and fixed-route signal-only",
        "boundaries. Smoke effectiveness is deliberately not compared.", "",
        "| Check | Status | Detail |", "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend([
        "", "## Local-adapter probe", "", "```json",
        json.dumps(adapters, indent=2, sort_keys=True), "```", "",
        "## Decision boundary", "",
        "- PASS authorizes only H15 50ep screening on frozen seeds 291/292/293.",
        "- Screening remains capped at max_parallel=2.",
        "- Confirmation seeds 301/302/303 remain unauthorized until screening passes.",
        "- Smoke metrics cannot adapt architecture, rank, seeds, or thresholds.",
    ])
    (output_dir / "entry_gate_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen H15 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h15_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, adapters, diagnostics = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(output_dir, passed, checks, counts, adapters, diagnostics)
    print(f"H15 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
