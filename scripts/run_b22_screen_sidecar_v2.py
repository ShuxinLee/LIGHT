"""Audited sidecars four through six for the frozen B22 screen."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_b22_baseline_screen as screen

ALLOWED = {
    "b22_shared_ppo_lc_screen_s1112",
    "b22_shared_ppo_lc_screen_s1111",
    "b22_ppo_lc_screen_s1113",
}
AMENDMENT = ROOT / "experiments/b22-baseline-selection/protocol_screen_v1_parallelism_amendment_2.md"
SIDECAR_ROOT = screen.OUT / "sidecars_parallel6"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, choices=sorted(ALLOWED))
    args = parser.parse_args()
    os.chdir(ROOT)
    directory = SIDECAR_ROOT / args.target
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "sidecar.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration_path = screen.OUT / "registration.json"
        registration = json.loads(registration_path.read_text())
        if not all(
            (ROOT / path).exists() and digest(ROOT / path) == expected
            for path, expected in registration["hashes"].items()
        ):
            raise RuntimeError("Original screen registration drift")
        spec = next(item for item in registration["runs"] if item["run_name"] == args.target)
        status = json.loads((screen.OUT / args.target / "status.json").read_text())
        if status.get("status") != "PENDING":
            raise RuntimeError(f"Sidecar target is not PENDING: {status}")
        process_text = subprocess.check_output(["ps", "-eo", "args"], text=True)
        active_children = [
            line for line in process_text.splitlines()
            if "run_b22_baseline_screen.py --child b22_" in line
        ]
        if len(active_children) < 3 or len(active_children) >= 6:
            raise RuntimeError(f"Expected 3-5 active children, found {len(active_children)}")
        sidecar_registration = {
            "target": args.target,
            "created_before_claim": True,
            "original_registration_sha256": digest(registration_path),
            "amendment_sha256": digest(AMENDMENT),
            "sidecar_sha256": digest(Path(__file__)),
            "active_child_count_before_claim": len(active_children),
            "max_actual_parallel": 6,
            "start_time": time.time(),
        }
        screen.save(directory / "registration.json", sidecar_registration)
        result = screen.execute(spec, registration["hashes"])
        screen.save(directory / "decision.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
