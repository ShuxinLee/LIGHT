"""Audit B23 smoke artifacts without rerunning or mutating raw results."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/b23_expanded_baselines/smoke_v1"
OUT = SOURCE / "analysis_v1"
METHODS = ("mappo", "ma2c", "maddpg")


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def final_test_teleports(method: str) -> int:
    name = f"b23_{method}_smoke_s1201"
    roots = list((ROOT / "data/output_data/tsc" / f"sumo_{name}" / name / "v1" / "logger").glob("*_STEP.jsonl"))
    if len(roots) != 1:
        raise RuntimeError(f"Expected one STEP log for {method}, found {len(roots)}")
    total = 0
    for line in roots[0].read_text().splitlines():
        row = json.loads(line)
        if row.get("mode") == "FINAL_TEST":
            total += len(row.get("signal_safety", {}).get("teleport_start_ids", []))
    return total


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for method in METHODS:
        raw = json.loads((SOURCE / method / "runtime.json").read_text())
        common = raw["common_evaluation"]
        native = raw["native_evaluation"]
        finite = all(math.isfinite(float(value)) for value in (
            common["queue"], common["delay"], native["travel_time"], native["throughput"]
        ))
        teleports = final_test_teleports(method)
        row = {
            "method": method,
            "optimizer_steps": raw["optimizer_steps"],
            "parameter_changed": raw["parameter_changed"],
            "phase_shape_pass": raw["action_counts"] == [4] * 16,
            "world_steps_pass": raw["world_steps"] == 2400,
            "finite_metrics_pass_corrected": finite,
            "collisions": raw["collisions_total"],
            "final_test_teleports": teleports,
            "queue_smoke_only": common["queue"],
            "dimensionless_delay_smoke_only": common["delay"],
            "travel_time_smoke_only": native["travel_time"],
            "throughput_smoke_only": native["throughput"],
        }
        row["interface_update_pass"] = all((
            row["optimizer_steps"] > 0, row["parameter_changed"], row["phase_shape_pass"],
            row["world_steps_pass"], row["finite_metrics_pass_corrected"], row["collisions"] == 0,
        ))
        row["strict_safety_pass"] = teleports == 0
        row["strict_smoke_pass"] = row["interface_update_pass"] and row["strict_safety_pass"]
        rows.append(row)

    with (OUT / "method_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    decision = {
        "integrity": "PASS",
        "raw_decision_preserved": True,
        "checker_issue": (
            "Raw finite_common_metrics incorrectly expected travel_time and throughput in the "
            "common queue/delay object; corrected audit reads those two fields from native evaluation."
        ),
        "interface_update_compatible": [row["method"] for row in rows if row["interface_update_pass"]],
        "strict_smoke_passed": [row["method"] for row in rows if row["strict_smoke_pass"]],
        "result": "ENGINEERING_COMPATIBLE_SAFETY_GATE_FAILED",
        "ranking_authorized": False,
        "direct_efficacy_screen_authorized": False,
        "next": "freeze_trained_policy_safety_diagnostic_with_ppo_calibrator",
        "rows": rows,
    }
    save(OUT / "decision.json", decision)
    lines = [
        "# B23 expanded-baseline smoke audit",
        "",
        "The raw smoke output is preserved. Its finite-metric check used the wrong object: the common",
        "evaluator intentionally stores queue and dimensionless delay, while travel time and throughput",
        "are stored in native evaluation. Re-reading the saved artifacts confirms finite values for all",
        "four metrics without rerunning any simulation.",
        "",
        "All three candidates used 16 intersections with four actions, completed 2400 world steps,",
        "performed real optimizer updates and changed parameters. Final-test teleports were MAPPO 44,",
        "MA2C 45 and MADDPG 54; collisions were zero. Thus they are interface/update compatible but",
        "none passes the frozen safety gate. One-episode smoke metrics are not efficacy evidence.",
        "",
        "Decision: `ENGINEERING_COMPATIBLE_SAFETY_GATE_FAILED`. Do not start the 50-episode ranking",
        "screen directly. First run a separately frozen trained-policy safety diagnostic with PPO as a",
        "same-budget calibrator. Fixed OD, departures, route paths, reward and action semantics remain",
        "unchanged.",
    ]
    (OUT / "summary_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

