"""Engineering-only 60 s smoke for the frozen H22 trace collector."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h22_high_res_service_trace as base


SEED = 1399
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_smoke_recovery_v1"
PREFIX = "h22_highres_smoke_recovery_v1"


def configure() -> None:
    base.OUT = OUT
    base.SEEDS = (SEED,)
    base.HORIZON_SECONDS = 60.0
    base.TICKS = 600
    base.PREFIX = PREFIX
    base.network_name = lambda seed: "changsha4x4_h22_highres_smoke_recovery_seed{}".format(seed)
    base.sim_config = lambda seed: ROOT / "configs/sim/{}.cfg".format(base.network_name(seed))
    base.seed_output = lambda seed: OUT / str(seed)
    base.target_output = lambda seed: (
        ROOT / "data/output_data/tsc/sumo_safety_s4_shared_ppo_lc"
        / base.network_name(seed) / PREFIX
    )


def main() -> None:
    configure()
    os.chdir(ROOT)
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        base.child(int(sys.argv[2]))
        return
    if OUT.exists() or base.sim_config(SEED).exists() or base.target_output(SEED).exists():
        raise FileExistsError("H22 smoke artifacts already exist; preserve them")
    OUT.mkdir(parents=True)
    staged = base.stage_seed(SEED)
    registered = [
        base.PROTOCOL, base.RECOVERY, base.NETWORK, base.ROUTE, base.ROUTE_AUDIT,
        ROOT / "scripts/run_h22_high_res_service_trace.py", Path(__file__),
        ROOT / "world/world_sumo.py", ROOT / "trainer/tsc_trainer.py",
        ROOT / "configs/tsc/safety_s4_shared_ppo_lc.yml",
    ]
    hashes = {str(path.relative_to(ROOT)): base.digest(path) for path in registered}
    base.write_json(OUT / "registration.json", {
        "seed": SEED, "engineering_only": True, "ticks": 600,
        "physical_seconds": 60.0, "step_length": 0.1,
        "action_interval_ticks": 200, "training": False,
        "policy_updates": 0, "hashes": hashes,
        "staged_files": [str(path.relative_to(ROOT)) for path in staged],
    })
    log_path = OUT / "smoke.log"
    started = time.monotonic()
    environment = dict(os.environ, SUMO_HOME="/usr/share/sumo")
    with log_path.open("x", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, "-u", str(Path(__file__)), "--child", str(SEED)],
            cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            timeout=900,
        )
    if result.returncode:
        base.write_json(OUT / "status.json", {
            "status": "FAILED", "returncode": result.returncode,
            "seconds": time.monotonic() - started,
        })
        raise RuntimeError("H22 smoke failed; preserved smoke.log")
    trace = json.loads((OUT / str(SEED) / "trace_audit.json").read_text(encoding="utf-8"))
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    checkpoints = all(
        base.digest(base.target_output(SEED) / "model" / name) == value
        for name, value in base.checkpoint_manifest().items()
    )
    hashes_unchanged = all(base.digest(ROOT / path) == value for path, value in hashes.items())
    harmful = sum(log_text.lower().count(term.lower()) for term in base.HARMFUL)
    passed = bool(
        trace["ticks"] == 600
        and abs(trace["end_time"] - trace["start_time"] - 60.0) <= 1e-6
        and len(trace["intersections"]) == 16
        and trace["collision_ids"] == 0
        and trace["direct_green_to_different_green_violations"] == 0
        and checkpoints and hashes_unchanged and harmful == 0
        and (OUT / str(SEED) / "signals.jsonl").stat().st_size > 0
        and (OUT / str(SEED) / "queue_observations.jsonl").stat().st_size > 0
        and (OUT / str(SEED) / "crossings.jsonl").stat().st_size > 0
    )
    status: Dict[str, Any] = {
        "status": "COMPLETED" if passed else "FAILED_GATE",
        "passed": passed,
        "seconds": time.monotonic() - started,
        "trace": trace,
        "copied_checkpoints_match": checkpoints,
        "registered_hashes_unchanged": hashes_unchanged,
        "harmful_error_count": harmful,
        "mechanism_evidence": "NOT_EVALUATED",
    }
    base.write_json(OUT / "status.json", status)
    print(json.dumps({"passed": passed, "ticks": trace["ticks"]}, sort_keys=True))


if __name__ == "__main__":
    main()
