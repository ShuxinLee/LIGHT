"""Verify H18 smoke artifacts without evaluating comparative effectiveness."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_dbh_h18_smoke import METHODS, audit, resolve_output_dir
from scripts.summarize_dbh_h17 import HARMFUL_RE

FINAL = re.compile(r"Final Travel Time is ([\d.eE+-]+), mean rewards: ([\d.eE+-]+), "
                   r"queue: ([\d.eE+-]+), delay: ([\d.eE+-]+), throughput: ([\d.eE+-]+)")
PREFIX = "[H18QueueDynamicsDiagnostic] "


def final_test_metrics(body: str) -> dict[str, float]:
    matches = list(FINAL.finditer(body))
    if len(matches) != 1:
        raise ValueError("exactly one final test endpoint is required")
    values = [float(v) for v in matches[0].groups()]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite final test result")
    return dict(zip(("travel_time", "reward_internal_only", "queue", "delay", "throughput"), values))


def inspect_status(path: Path, repair: bool = False) -> dict:
    status = json.loads(path.read_text(encoding="utf-8"))
    method, prefix = status["method"], status["prefix"]
    audit(method)
    output = resolve_output_dir(method, prefix)
    actual = output.relative_to(ROOT).as_posix()
    if actual != status["output_dir"]:
        if not repair or not output.is_dir():
            raise ValueError("output metadata mismatch; verify before explicit metadata repair")
        backup = path.parent / "metadata_backup_20260905"
        backup.mkdir(exist_ok=True)
        destination = backup / path.name
        if destination.exists():
            raise FileExistsError("metadata backup already exists; refusing overwrite")
        shutil.copy2(path, destination)
        status["previous_output_dir"] = status["output_dir"]
        status["output_dir"] = actual
        status["metadata_correction"] = "Use existing utils.logger.get_output_file_path; no rerun or metric change"
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    body = (ROOT / status["log_path"]).read_text(encoding="utf-8", errors="strict")
    metrics = final_test_metrics(body)
    diagnostics = [json.loads(line.split(PREFIX, 1)[1]) for line in body.splitlines() if PREFIX in line]
    runtime_ok = (status["status"] == "COMPLETED" and status["exit_code"] == 0
                  and "episode:1/1" in body and output.is_dir() and not HARMFUL_RE.search(body))
    boundary_ok = ("only_signal_control=True, disable_route_guidance=True" in body
                   and "[BehaviorReward] enabled=False" in body and "[BehaviorState] enabled=False" in body)
    provider_rows = [row for d in diagnostics for row in d["provider_snapshots"]]
    mode_ok = (not diagnostics and "[H18QueueDynamics]" not in body) if method == "base" else bool(diagnostics)
    if method != "base":
        mode_ok = mode_ok and all(
            d["mode"] == method and d["chosen_action_labels_only"] and d["transitions"] > 0
            and 0 <= d["bias_abs_max"] <= 0.25 and math.isfinite(d["prequential_mse"])
            and (not d["update_accepted"] or d["forecast_update_kl"] <= 0.01)
            for d in diagnostics
        )
        mode_ok = mode_ok and len({r["intersection"] for r in provider_rows}) == 16
        mode_ok = mode_ok and all(r["read_only"] and r["current_step_only"] for r in provider_rows)
        if method == "count":
            mode_ok = mode_ok and all(r["type_reads"] == 0 and not r["label_counts"] for r in provider_rows)
        else:
            mode_ok = mode_ok and all(r["type_reads"] == r["total_count"] for r in provider_rows)
            mode_ok = mode_ok and sum(r["type_reads"] for r in provider_rows) > 0
            if method == "shuffled":
                mode_ok = mode_ok and sum(r["changed_labels"] for r in provider_rows) > 0
            else:
                mode_ok = mode_ok and all(r["changed_labels"] == 0 for r in provider_rows)
    return {
        "method": method, "status": status["status"], "seed": status["seed"],
        "episodes": status["episodes"], "steps": status["steps"], "test_steps": status["test_steps"],
        "passed": bool(runtime_ok and boundary_ok and mode_ok),
        "runtime_ok": bool(runtime_ok), "boundary_ok": boundary_ok, "mechanism_wiring_ok": bool(mode_ok),
        "harmful_error_count": len(HARMFUL_RE.findall(body)), "updates": len(diagnostics),
        "accepted_updates": sum(bool(d["update_accepted"]) for d in diagnostics),
        "diagnostic_intersections": len({r["intersection"] for r in provider_rows}),
        "snapshot_type_reads": sum(r["type_reads"] for r in provider_rows),
        "snapshot_changed_labels": sum(r["changed_labels"] for r in provider_rows),
        "max_bias_abs": max((d["bias_abs_max"] for d in diagnostics), default=0),
        "prequential_mse": [d["prequential_mse"] for d in diagnostics],
        "persistence_mse": [d["persistence_mse"] for d in diagnostics],
        "log_path": status["log_path"], "output_dir": actual,
        "metadata_correction": status.get("metadata_correction", "NONE"),
        "final_test_metrics_for_integrity_only": metrics,
        "effectiveness_evaluated": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-output-metadata", action="store_true")
    parser.add_argument("--write-snapshot", action="store_true", help="Save a versioned implementation snapshot, not formal authorization")
    args = parser.parse_args()
    summary = ROOT / "outputs/behavior_signal_summary/dbh_redesign_h18_smoke"
    paths = sorted(summary.glob("h18_smoke_*.json"))
    rows = [inspect_status(p, args.repair_output_metadata) for p in paths]
    complete = len(rows) == 4 and {r["method"] for r in rows} == set(METHODS)
    passed = complete and all(r["passed"] for r in rows)
    old_manifest = ROOT / "experiments/h17-phase-conditioned-behavior-service/frozen_implementation_hashes.json"
    hashes = json.loads(old_manifest.read_text(encoding="utf-8"))
    modified = [p for p, h in hashes.items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest().upper() != h.upper()]
    passed = passed and not modified
    report = {"timestamp": datetime.now().astimezone().isoformat(), "passed": passed,
              "scope": "implementation_smoke_not_effectiveness", "runs": rows,
              "h17_frozen_files_checked": len(hashes), "h17_modified_frozen_files": modified,
              "formal_training_authorized": False, "screening_analyzer_frozen": False,
              "common_heldout_predictive_gate_implemented": False}
    if args.write_snapshot:
        if not passed:
            raise ValueError("do not snapshot an unsuccessful implementation audit")
        files = ["agent/behavior_queue_dynamics_ppo.py", "utils/behavior/action_queue_provider.py",
                 "scripts/run_dbh_h18_smoke.py", "scripts/audit_dbh_h18_smoke.py", "tests/test_dbh_h18.py",
                 "experiments/h18-behavior-queue-dynamics/protocol.md", "literature/h18_behavior_queue_dynamics.md"]
        files += [(p.relative_to(ROOT)).as_posix() for p in (ROOT / "configs/experiments_dbh_redesign_h18").glob("*.yml")]
        files += [f"configs/tsc/smoke_redesign_h18_{m}.yml" for m in METHODS]
        snapshot = {"scope": "post_smoke_implementation_not_formal_protocol_freeze", "formal_authorized": False,
                    "note": "After output path metadata correction and equivalent baseline-width lookup; see redesign_report_cn.md",
                    "sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest().upper() for p in sorted(files)}}
        snapshot_path = summary / f"implementation_snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        with snapshot_path.open("x", encoding="utf-8") as stream:
            json.dump(snapshot, stream, indent=2)
        report["implementation_snapshot"] = snapshot_path.relative_to(ROOT).as_posix()
    (summary / "smoke_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# H18 smoke and artifact audit", "", f"Implementation smoke: {'PASS' if passed else 'FAIL'}.",
             "", "Four methods; seed 351; 1 episode; 300 train/test steps; sequential execution.",
             "This checks wiring, not effectiveness, predictive validity, or a 10% improvement.", "",
             "| Method | Completed | Wiring | Updates | Type reads at recorded snapshots | Shuffled labels |",
             "|---|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['method']} | {row['status']} | {row['passed']} | {row['updates']} | "
                     f"{row['snapshot_type_reads']} | {row['snapshot_changed_labels']} |")
    lines += ["", f"H17 frozen files checked: {len(hashes)}. Changed: {modified}.",
              "All source logs, checkpoints, statuses, and original metadata backups are retained.",
              "The original status output path omitted the simulator prefix. The existing logger helper",
              "resolved the actual directory; the correction did not rerun or alter any experiment.", "",
              "## Interpretation limits", "",
              "The first pre-fit predictor error can be worse than persistence. A nonzero policy bias",
              "only confirms a working pathway. No trained predictive advantage is established here.",
              "The MSE units are squared queue counts normalized by 20, not seconds or reward.",
              "Recorded provider snapshots are not exhaustive transition telemetry. Type reads and",
              "label changes do not establish phase-local placebo strength across a full experiment.",
              "Before a screen, freeze a common held-out predictive check, phase-level perturbation",
              "audit and complete-batch final-test analyzer. The historical 7F endpoint defect remains",
              "a separate publication blocker; the old reuse chain is not repaired by this audit."]
    (summary / "smoke_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
