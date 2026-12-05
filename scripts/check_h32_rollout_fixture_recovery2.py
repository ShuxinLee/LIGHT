"""Freeze and run exact assertions with bounded source fixture repairs only."""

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
SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_rollout_fixture_recovery2.json"


def run() -> None:
    cfg = json.loads(SETTINGS.read_text())
    original = json.loads((ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_rollout_import_recovery1.json").read_text())
    for key in ("software_seed", "fixture_dimensions", "hidden", "nodes", "actions", "update_interval",
                "batch_size", "ppo_epochs", "gamma", "gae_lambda", "clip_range", "learning_rate", "value_coef",
                "grad_clip", "max_kl", "max_entropy_drop", "numeric_tolerance", "common_direction_tolerance",
                "step_seconds", "action_ticks", "torch_threads", "timeout_seconds", "environment"):
        if cfg[key] != original[key]: raise RuntimeError("model/settings/gate changed: " + key)
    if any(cfg[k] for k in ("traffic_authorized", "traffic_fitting_authorized", "control_screen_authorized")):
        raise RuntimeError("traffic not authorized")
    out = ROOT / cfg["output_root"]
    out.mkdir(parents=True, exist_ok=False)
    with (out / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = json.loads((ROOT / cfg["failed_registration"]).read_text()); verify(prior)
        failure = json.loads((ROOT / cfg["failed_result"]).read_text())
        log = (ROOT / cfg["failed_log"]).read_text()
        if failure["status"] != "FIXTURES_FAIL" or "Ran 69 tests" not in log or "FAILED (errors=3)" not in log:
            raise RuntimeError("bounded fixture failure evidence changed")
        paths = [SETTINGS, Path(__file__), ROOT / cfg["recovery_protocol"], ROOT / cfg["test_source"],
                 ROOT / cfg["review_script"], ROOT / cfg["failed_registration"], ROOT / cfg["failed_result"], ROOT / cfg["failed_log"]]
        protected = {**prior["protected_hashes"], **prior["hashes"], **prior["library_hashes"]}
        reg = {"registered_utc": stamp(), "settings": cfg,
               "hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
               "protected_hashes": protected, "library_hashes": prior["library_hashes"],
               "runtime": prior["runtime"], "fixture_method_count": 30,
               "simulation_ticks": 0, "traffic_training_updates": 0}
        verify(reg); save_new(out / "registration.json", reg)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, "-m", "unittest", "tests.test_h32_pareto_asymmetric_ppo",
                                 cfg["test_module"], "-v"], cwd=ROOT, capture_output=True, text=True,
                                env=dict(os.environ, **cfg["environment"]), timeout=cfg["timeout_seconds"])
        with (out / "software.log").open("x", encoding="utf-8") as stream: stream.write(result.stdout + result.stderr)
        verify(reg)
        receipt = {"status": "FIXTURES_PASS_REVIEW_PENDING" if result.returncode == 0 else "FIXTURES_FAIL",
                   "finished_utc": stamp(), "returncode": result.returncode, "wall_seconds": time.perf_counter() - started,
                   "new_fixture_method_count": 30, "regression_method_count": 39, "protected_hash_count": len(protected),
                   "simulation_ticks": 0, "traffic_training_updates": 0}
        save_new(out / "software_result.json", receipt); print(json.dumps(receipt))
        if result.returncode: raise SystemExit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--prepare-and-check", required=True, action="store_true")
    parser.parse_args(); run()
