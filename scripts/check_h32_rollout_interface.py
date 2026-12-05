"""Register H32B1 once before software execution; never launch traffic."""

from __future__ import annotations

import argparse
import ast
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h32_architecture import digest, save_new, stamp, verify

SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_rollout_interface_v1.json"


def run() -> None:
    import numpy as np
    import torch
    cfg = json.loads(SETTINGS.read_text())
    if (cfg["traffic_authorized"] or cfg["traffic_fitting_authorized"]
            or cfg["control_screen_authorized"] or cfg["software_seed"] != 32105
            or (cfg["update_interval"], cfg["batch_size"], cfg["ppo_epochs"]) != (1024, 64, 4)):
        raise ValueError("registered source-only budget changed")
    out = ROOT / cfg["output_root"]
    out.mkdir(parents=True, exist_ok=False)
    with (out / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = json.loads((ROOT / cfg["protected_registration"]).read_text())
        verify(prior)
        protected = {**prior["protected_hashes"], **prior["hashes"], **prior["library_hashes"]}
        names = [cfg["protocol"], cfg["source"], cfg["baseline_source"], cfg["test_source"],
                 cfg["review_script"], cfg["reference_config"], cfg["protected_registration"],
                 "scripts/check_h32_rollout_interface.py", "scripts/check_h32_architecture.py",
                 "experiments/h32-pareto-asymmetric-ppo/settings_rollout_interface_v1.json"]
        prohibited = {"setRoute", "setRouteID", "rerouteTraveltime", "rerouteEffort", "changeTarget",
                      "setSpeed", "setAcceleration", "slowDown", "saveState", "loadState", "changeLane"}
        for name in names:
            if not name.endswith(".py"): continue
            for node in ast.walk(ast.parse((ROOT / name).read_text())):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in prohibited:
                    raise RuntimeError("forbidden simulator call: " + name)
        reg = {"registered_utc": stamp(), "settings": cfg,
               "hashes": {name: digest(ROOT / name) for name in names},
               "protected_hashes": protected,
               "library_hashes": {m.__file__: digest(Path(m.__file__)) for m in (np, torch)},
               "runtime": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__},
               "fixture_method_count": sum(isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
                    for n in ast.walk(ast.parse((ROOT / cfg["test_source"]).read_text()))),
               "simulation_ticks": 0, "traffic_training_updates": 0}
        verify(reg); save_new(out / "registration.json", reg)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, "-m", "unittest", "tests.test_h32_pareto_asymmetric_ppo",
                                 cfg["test_module"], "-v"], cwd=ROOT, capture_output=True, text=True,
                                timeout=cfg["timeout_seconds"])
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
