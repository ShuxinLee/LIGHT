from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .summarize_dbh_h14 import memory_snapshots, parse_diagnostics, summarize_memory
except ImportError:
    from summarize_dbh_h14 import memory_snapshots, parse_diagnostics, summarize_memory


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
    smoke_dir = root / "outputs/behavior_signal_summary/dbh_redesign_h14_smoke"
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
        if method == "Shared-Recurrent-PPO":
            candidate_text = text
            add(checks, "candidate_h14_marker", "[SharedRecurrentPPOH14]" in text, "runtime marker")
        elif method == "Shared-PPO-LC":
            isolated = (
                "[RecurrentMemoryH14]" not in text
                and "[SharedRecurrentPPOH14]" not in text
                and "[SharedRecurrentPPOH14Diagnostic]" not in text
            )
            add(checks, "baseline_recurrent_isolated", isolated, "H14 isolation")

    memory = summarize_memory(memory_snapshots(candidate_text))
    diagnostics = parse_diagnostics(candidate_text)
    actor_norm = max((row["actor_norm"] for row in diagnostics), default=0.0)
    critic_norm = max((row["critic_norm"] for row in diagnostics), default=0.0)
    logit_shift = max((row["logit_shift"] for row in diagnostics), default=0.0)
    value_shift = max((row["value_shift"] for row in diagnostics), default=0.0)
    consistency = max((row["consistency"] for row in diagnostics), default=float("inf"))
    add(checks, "memory_snapshots_present", memory["snapshot_count"] >= 16, memory["snapshot_count"])
    add(checks, "linked_intersections_16", memory["unique_intersections"] == 16, memory["unique_intersections"])
    add(checks, "hidden_finite_all", memory["finite_all"], memory["finite_all"])
    add(checks, "hidden_nonconstant_all", memory["nonconstant_all"], memory["nonconstant_all"])
    add(checks, "hidden_reset_all", memory["reset_all"], memory["reset_all"])
    add(checks, "hidden_width_32", memory["width_valid"], memory["width_valid"])
    add(checks, "sequence_length_16", memory["sequence_valid"], memory["sequence_valid"])
    add(checks, "causal_local_history", memory["causal_all"], memory["causal_all"])
    add(checks, "per_intersection_hidden", memory["per_intersection_all"], memory["per_intersection_all"])
    add(checks, "no_hidden_carryover", memory["no_cross_all"], memory["no_cross_all"])
    add(checks, "observation_read_only", memory["read_only_all"], memory["read_only_all"])
    add(checks, "diagnostic_present", bool(diagnostics), len(diagnostics))
    add(checks, "rollout_hidden_consistent", consistency <= 1e-6, consistency)
    add(checks, "actor_recurrent_residual_learned", actor_norm > 0.0, actor_norm)
    add(checks, "critic_recurrent_residual_learned", critic_norm > 0.0, critic_norm)
    add(checks, "actor_logit_shift_nonzero", logit_shift > 0.0, logit_shift)
    add(checks, "critic_value_shift_nonzero", value_shift > 0.0, value_shift)
    add(
        checks, "sequence_and_isolation_diagnostics",
        bool(diagnostics) and all(
            row["sequence_max"] <= 16 and row["sequence_limit"] == 16
            and row["no_cross_episode"] and row["no_cross_intersection"]
            and row["observed"] == 16 and row["nonconstant"] == 16
            and row["finite"] == 16 for row in diagnostics
        ), diagnostics,
    )
    return all(value for _, value, _ in checks), checks, counts, memory, diagnostics


def write_outputs(output_dir: Path, passed, checks, counts, memory, diagnostics) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entry_gate_pass": passed, "screening_authorized": passed,
        "status_counts": counts, "recurrent_memory_probe": memory,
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
        "# H14 Causal Recurrent Probe and Paired Smoke Entry Gate", "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        f"Screening authorization: **{'AUTHORIZED' if passed else 'NOT_AUTHORIZED'}**", "",
        "This gate checks causal recurrent state, sequence isolation, learned residual",
        "paths, baseline isolation, and fixed-route signal-only boundaries. Smoke",
        "effectiveness is deliberately not compared.", "",
        "| Check | Status | Detail |", "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend([
        "", "## Recurrent-memory probe", "", "```json",
        json.dumps(memory, indent=2, sort_keys=True), "```", "",
        "## Decision boundary", "",
        "- PASS authorizes only H14 50ep screening on frozen seeds 271/272/273.",
        "- Screening remains capped at max_parallel=2.",
        "- Confirmation seeds 281/282/283 remain unauthorized until screening passes.",
        "- Smoke metrics cannot adapt architecture, seeds, sequence length, or thresholds.",
    ])
    (output_dir / "entry_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the frozen H14 entry gate.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir", default="outputs/behavior_signal_summary/dbh_redesign_h14_pre_run")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks, counts, memory, diagnostics = evaluate(root)
    output_dir = root / args.output_dir
    write_outputs(output_dir, passed, checks, counts, memory, diagnostics)
    print(f"H14 entry gate: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output_dir}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
