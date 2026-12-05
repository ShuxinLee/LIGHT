"""Freeze and execute exactly one bounded H33 software suite/static review."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "experiments/h33-service-deficit-ppo/settings_architecture_v1.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", required=True)
    args = parser.parse_args()
    settings = json.loads(SETTINGS.read_text())
    if any(settings[k] for k in ("traffic_authorized", "screen_authorized", "formal_authorized")):
        raise RuntimeError("source-only stage cannot authorize traffic")
    output = ROOT / settings["output_root"]
    output.mkdir(parents=True, exist_ok=False)
    source = [ROOT / "utils/traffic/service_deficit_ppo.py", ROOT / "tests/test_service_deficit_ppo.py",
              Path(__file__).resolve(), ROOT / "scripts/review_h33_architecture.py"]
    source += list((ROOT / "experiments/h33-service-deficit-ppo").glob("*"))
    source_names = {p.relative_to(ROOT).as_posix() for p in source if p.is_file()}
    protected = {p.relative_to(ROOT).as_posix() for directory in ("agent", "world", "trainer", "utils/traffic")
                 for p in (ROOT / directory).rglob("*.py")
                 if p.relative_to(ROOT).as_posix() not in source_names}
    protected.update((settings["network_file"], settings["route_file"], "configs/tsc/b22_confirm_ppo_s1121.yml"))
    libraries = [Path(np.__file__).resolve(), Path(torch.__file__).resolve()]
    registration = {"registered_utc": datetime.now(timezone.utc).isoformat(), "settings": settings,
                    "python": sys.executable, "numpy_version": np.__version__, "torch_version": torch.__version__,
                    "source_hashes": {p: sha(ROOT / p) for p in sorted(source_names)},
                    "protected_hashes": {p: sha(ROOT / p) for p in sorted(protected)},
                    "library_hashes": {str(p): sha(p) for p in libraries},
                    "simulation_ticks_authorized": 0, "maximum_source_seconds_each": settings["source_timeout_seconds"]}
    (output / "registration.json").write_text(json.dumps(registration, indent=2))
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""})
    start = time.monotonic()
    commands = [[sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_service_deficit_ppo.py", "-v"],
                [sys.executable, "scripts/review_h33_architecture.py", "--output", str(output)]]
    receipts = []
    for name, command in zip(("fixtures", "independent_review"), commands):
        step = time.monotonic()
        try:
            result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                                    timeout=settings["source_timeout_seconds"])
            code, stdout, stderr = result.returncode, result.stdout, result.stderr
        except subprocess.TimeoutExpired as error:
            code = 124
            stdout = str(error.stdout or "")
            stderr = str(error.stderr or "") + "\nREGISTERED_SOURCE_TIMEOUT"
        (output / (name + "_stdout.log")).write_text(stdout)
        (output / (name + "_stderr.log")).write_text(stderr)
        receipts.append({"stage": name, "command": command, "exit_code": code,
                         "wall_seconds": time.monotonic() - step})
        if code:
            break
    fixtures_text = (output / "fixtures_stderr.log").read_text()
    count = re.search(r"Ran (\d+) tests", fixtures_text)
    unchanged = all(sha(ROOT / p) == digest for p, digest in registration["protected_hashes"].items())
    passed = len(receipts) == 2 and all(r["exit_code"] == 0 for r in receipts) and unchanged
    summary = {"status": "SOURCE_ONLY_PASS" if passed else "SOURCE_ONLY_FAIL",
               "finished_utc": datetime.now(timezone.utc).isoformat(), "commands": receipts,
               "software_tests_run": int(count.group(1)) if count else None,
               "protected_hashes_unchanged": unchanged, "protected_hash_count": len(protected),
               "source_hash_count": len(source_names), "library_hash_count": len(libraries),
               "wall_seconds": time.monotonic() - start, "simulation_ticks": 0, "traffic_updates": 0,
               "traffic_authorized": False, "screen_authorized": False, "formal_authorized": False}
    (output / "source_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
