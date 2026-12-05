"""Same frozen H32B1 source fixtures, corrected import environment only."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h32_architecture import digest, save_new, stamp, verify

SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_rollout_import_recovery1.json"


def run() -> None:
    import numpy as np
    import torch
    original_path = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_rollout_interface_v1.json"
    original = json.loads(original_path.read_text())
    recovery = json.loads(SETTINGS.read_text())
    for name in original.keys() - {"stage", "output_root", "review_script"}:
        if recovery.get(name) != original[name]:
            raise RuntimeError("source settings changed beyond import recovery: " + name)
    cfg = {**original, **recovery}
    out = ROOT / cfg["output_root"]
    out.mkdir(parents=True, exist_ok=False)
    with (out / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = json.loads((ROOT / recovery["failed_registration"]).read_text())
        verify(prior)
        failure = json.loads((ROOT / recovery["failed_result"]).read_text())
        if (failure["status"] != "FIXTURES_FAIL" or
                (ROOT / recovery["failed_log"]).read_text().strip() != "No SUMO in environment path"):
            raise RuntimeError("registered import-only failure evidence changed")
        protected = {**prior["protected_hashes"], **prior["hashes"], **prior["library_hashes"]}
        paths = [SETTINGS, Path(__file__), ROOT / recovery["recovery_protocol"], ROOT / cfg["review_script"],
                 ROOT / recovery["failed_registration"], ROOT / recovery["failed_result"], ROOT / recovery["failed_log"]]
        reg = {"registered_utc": stamp(), "settings": cfg,
               "hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
               "protected_hashes": protected, "library_hashes": prior["library_hashes"],
               "runtime": prior["runtime"], "fixture_method_count": prior["fixture_method_count"],
               "simulation_ticks": 0, "traffic_training_updates": 0,
               "environment_only_recovery": recovery["environment"]}
        verify(reg); save_new(out / "registration.json", reg)
        env = dict(os.environ, **recovery["environment"])
        started = time.perf_counter()
        result = subprocess.run([sys.executable, "-m", "unittest", "tests.test_h32_pareto_asymmetric_ppo",
                                 original["test_module"], "-v"], cwd=ROOT, env=env, capture_output=True,
                                text=True, timeout=original["timeout_seconds"])
        with (out / "software.log").open("x", encoding="utf-8") as log:
            log.write(result.stdout + result.stderr)
        verify(reg)
        receipt = {"status": "FIXTURES_PASS_REVIEW_PENDING" if result.returncode == 0 else "FIXTURES_FAIL",
                   "finished_utc": stamp(), "returncode": result.returncode,
                   "wall_seconds": time.perf_counter() - started, "new_fixture_method_count": reg["fixture_method_count"],
                   "regression_method_count": 39, "protected_hash_count": len(protected),
                   "simulation_ticks": 0, "traffic_training_updates": 0}
        save_new(out / "software_result.json", receipt)
        print(json.dumps(receipt))
        if result.returncode: raise SystemExit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-and-check", required=True, action="store_true")
    parser.parse_args()
    run()
