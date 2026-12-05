"""Run preregistered S2 generated-yellow physical safety trajectories."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_dbh_safety_s1 as s1


CONFIG = ROOT / "configs/experiments_dbh_safety_s2/protocol_v1.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def settings() -> dict[str, Any]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    checks = {config["protocol"]: config["protocol_sha256"],
              "scripts/run_dbh_safety_s2.py": config["runner_sha256"],
              "tests/test_dbh_strict_signal_transition.py": config["test_sha256"]}
    for path, expected in checks.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"S2 frozen file changed: {path}")
    if config["seeds"] != [431, 432, 433] or config["physical_seconds"] != 3600:
        raise ValueError("S2 trajectory budget changed")
    if config["conditions"] != {"strict_yellow_step0p5": {"strict": True, "step_length": 0.5}}:
        raise ValueError("S2 condition changed")
    if config["control_training_authorized"] or config["max_parallel"] != 1:
        raise ValueError("S2 permits sequential diagnostics only")
    return config


def summarize(config: dict[str, Any], root: Path) -> dict[str, Any]:
    rows = [json.loads((root / f"strict_yellow_step0p5_seed{seed}/result.json").read_text(encoding="utf-8"))
            for seed in config["seeds"]]
    checks = []
    for row in rows:
        checks.append({
            "seed": row["seed"],
            "yellow_exactly_3s": row["yellow_runs"] > 0 and row["yellow_duration_min"] == 3.0
                                 and row["yellow_duration_max"] == 3.0,
            "zero_direct_green": row["direct_green_to_different_green_violations"] == 0,
            "zero_collision": row["unique_collision_ids"] == 0 and row["collision_event_steps"] == 0,
            "teleport_below_1pct": row["teleport_unique_fraction_departed"] < 0.01,
            "scheduled_vehicle_accounting": row["departed"] + row["pending_at_end"] == config["expected_departures"],
            "unique_collision_ids": row["unique_collision_ids"],
            "collision_event_steps": row["collision_event_steps"],
            "unique_teleport_ids": row["unique_teleport_ids"],
            "teleport_fraction_departed": row["teleport_unique_fraction_departed"],
            "yellow_runs": row["yellow_runs"],
            "yellow_duration_min": row["yellow_duration_min"],
            "yellow_duration_max": row["yellow_duration_max"],
        })
    schedule_match = len({row["action_schedule_sha256"] for row in rows}) == len(rows)
    required = ("yellow_exactly_3s", "zero_direct_green", "zero_collision",
                "teleport_below_1pct", "scheduled_vehicle_accounting")
    passed = schedule_match and all(all(row[key] for key in required) for row in checks)
    with (root / "seed_checks.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    result = {"status": "PASS" if passed else "FAIL", "completed_runs": len(rows),
              "seed_checks": checks, "distinct_seed_action_schedules": schedule_match,
              "control_training_authorized": False, "matched_ppo_smoke_authorized": passed,
              "historical_metric_comparison_authorized": False, "completed_at": now()}
    write_json(root / "decision.json", result)
    report = ["# S2 generated-yellow safety result", "", f"Decision: **{result['status']}**", "",
              "This is an environment safety diagnostic, not an algorithm comparison.", "",
              "| Seed | Yellow 3 s | Direct green=0 | Collision=0 | Teleport <1% | Unique collisions | Unique teleports |",
              "|---:|---|---|---|---|---:|---:|"]
    for row in checks:
        report.append(f"| {row['seed']} | {row['yellow_exactly_3s']} | {row['zero_direct_green']} | "
                      f"{row['zero_collision']} | {row['teleport_below_1pct']} | "
                      f"{row['unique_collision_ids']} | {row['unique_teleport_ids']} |")
    report += ["", "A PASS authorizes only a separately registered matched PPO smoke. No long training or reuse of historical metrics is authorized.", ""]
    (root / "summary_report.md").write_text("\n".join(report), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--condition", choices=("strict_yellow_step0p5",), help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    config = settings()
    root = ROOT / config["output_root"]
    if args.condition:
        if not args.execute or args.seed not in config["seeds"]:
            raise ValueError("unregistered S2 child")
        s1.run_one(config, root, args.condition, args.seed)
        return
    snapshot = s1.implementation_snapshot(config)
    if not args.execute:
        print(json.dumps({"status": "PRE_RUN_PASS", "snapshot": snapshot}, sort_keys=True))
        return
    if sys.platform != "linux":
        raise RuntimeError("execute S2 in WSL")
    import fcntl
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / "controller.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if root.exists() and not args.resume:
            raise FileExistsError("S2 v1 exists; preserve it")
        root.mkdir(exist_ok=args.resume)
        registration = root / "registration.json"
        if registration.exists():
            if json.loads(registration.read_text(encoding="utf-8"))["snapshot"] != snapshot:
                raise ValueError("S2 resume snapshot mismatch")
        else:
            write_json(registration, {"registered_at": now(), "snapshot": snapshot, "results_seen": False})
        status = {"status": "RUNNING", "total": 3, "completed": 0, "running": 0,
                  "pending": 3, "failed": 0, "control_training": False, "runs": []}
        try:
            for seed in config["seeds"]:
                row = {"condition": "strict_yellow_step0p5", "seed": seed, "status": "PENDING"}
                status["runs"].append(row)
                result_path = root / f"strict_yellow_step0p5_seed{seed}/result.json"
                if result_path.exists():
                    row["status"] = "COMPLETED"
                    status["completed"] += 1
                    status["pending"] -= 1
                    continue
                row.update(status="RUNNING", start_time=now())
                status["running"] = 1
                status["pending"] -= 1
                write_json(root / "run_status.json", status)
                log_path = root / f"strict_yellow_step0p5_seed{seed}.log"
                with log_path.open("x", encoding="utf-8") as log:
                    child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--execute",
                                              "--condition", "strict_yellow_step0p5", "--seed", str(seed)],
                                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    row["pid"] = child.pid
                    code = child.wait(timeout=config["run_timeout_seconds"])
                row.update(status="COMPLETED" if code == 0 else "FAILED", exit_code=code, end_time=now())
                status["running"] = 0
                status["completed" if code == 0 else "failed"] += 1
                write_json(root / "run_status.json", status)
                if code:
                    raise RuntimeError(f"S2 seed {seed} failed")
                print(json.dumps(row), flush=True)
            if s1.implementation_snapshot(config) != snapshot:
                raise ValueError("S2 frozen source changed during execution")
            decision = summarize(config, root)
            status.update(status="COMPLETED", decision=decision["status"])
        except Exception:
            status.update(status="FAILED", failure=traceback.format_exc())
            raise
        finally:
            status["running"] = 0
            status["ended_at"] = now()
            write_json(root / "run_status.json", status)
        print(json.dumps({"status": status["status"], "decision": status.get("decision")}), flush=True)


if __name__ == "__main__":
    main()
