#!/usr/bin/env python3
"""Prepare the registered two-run repair and reuse the valid unchanged MP smoke."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_h24_network_predictive_control_recovery1 as recovery


def normalized_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    value["model"]["name"] = "unchanged_native_mp"
    return value


def main() -> None:
    import fcntl
    original_dir = ROOT / "outputs/behavior_signal_summary/dbh_h24/smoke_v1"
    original = json.loads((original_dir / "registration.json").read_text(encoding="utf-8"))
    old = next(r for r in original["runs"] if r["method"] == "maxpressure")
    old_dir = ROOT / old["output_dir"]
    execution = json.loads((old_dir / "execution.json").read_text(encoding="utf-8"))
    status = json.loads((old_dir / "status.json").read_text(encoding="utf-8"))
    if not execution["passed"] or status["status"] != "COMPLETED":
        raise RuntimeError("the original native MP smoke is not valid for reuse")
    protected = ["world/world_sumo.py", "trainer/tsc_trainer.py", "agent/maxpressure.py",
        "agent/ppo.py", "generator/custom_reward.py", "generator/lane_vehicle.py",
        "common/read_only_metrics.py", "data/raw_data/changsha4x4/changsha4x4.net.xml",
        "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml"]
    for relative in protected:
        if recovery.digest(ROOT / relative) != original["hashes"][relative]:
            raise RuntimeError(f"baseline reuse input changed: {relative}")
    with (original_dir.parent / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = recovery.prepare("smoke")
        new = next(r for r in registration["runs"] if r["method"] == "maxpressure")
        new_dir = ROOT / new["output_dir"]
        if normalized_config(ROOT / old["config"]) != normalized_config(ROOT / new["config"]):
            raise RuntimeError("native baseline configuration differs beyond names")
        artifacts = ["runtime.json", "decisions.csv", "planner_diagnostics.jsonl", "run.log"]
        for file_name in artifacts:
            shutil.copy2(old_dir / file_name, new_dir / file_name)
            for path in (old_dir / file_name, new_dir / file_name):
                registration["hashes"][path.relative_to(ROOT).as_posix()] = recovery.digest(path)
        recovery.save(new_dir / "execution.json", {**execution, "run_name": new["run_name"],
            "reuse_source": old["run_name"], "rerun": False})
        recovery.save(new_dir / "status.json", {**status, "run_name": new["run_name"],
            "notes": "REUSED_UNCHANGED_VALID_NATIVE_MP_SMOKE; not rerun"})
        registration["baseline_reuse_audit"] = {"passed": True, "source": old["run_name"],
            "normalized_tsc_config_equal": True, "protected_input_hashes_equal": True,
            "artifacts": artifacts, "new_simulations": 2}
        registration["hashes"][Path(__file__).relative_to(ROOT).as_posix()] = recovery.digest(Path(__file__))
        recovery.save(recovery.out("smoke") / "registration.json", registration)
        recovery.write_status("smoke", registration)
        print(json.dumps(registration["baseline_reuse_audit"]))


if __name__ == "__main__":
    main()
