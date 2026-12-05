"""Exclusive pre-data source registration; never launches the traffic engine."""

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


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "experiments/h33-service-deficit-ppo/settings_causal_source_v1.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = Path(name) if name.startswith("/") else ROOT / name
        if digest(path) != expected:
            raise RuntimeError("frozen input changed: " + name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    cfg = json.loads(SETTINGS.read_text())
    prior = json.loads((ROOT / cfg["prior_registration"]).read_text())
    protected = {**prior["source_hashes"], **prior["protected_hashes"], **prior["library_hashes"]}
    verify(protected)
    if cfg["traffic_authorized"] or cfg["training_authorized"]:
        raise ValueError("source gate cannot authorize traffic")
    output = ROOT / cfg["output_root"]
    output.mkdir(parents=True, exist_ok=False)
    sources = [SETTINGS, ROOT / cfg["protocol"], Path(__file__).resolve(),
               ROOT / "scripts/review_h33_causal_source.py", ROOT / "utils/traffic/h33_causal_telemetry.py",
               ROOT / "tests/test_h33_causal_telemetry.py"]
    registration = {"registered_utc": datetime.now(timezone.utc).isoformat(), "settings": cfg,
                    "protected_hashes": protected,
                    "source_hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}}
    (output / "registration.json").write_text(json.dumps(registration, indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    started = time.monotonic()
    receipts = []
    for name, command in (("fixtures", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_h33_causal_telemetry.py", "-v"]),
                          ("independent_review", [sys.executable, "scripts/review_h33_causal_source.py", "--output", str(output)])):
        step = time.monotonic()
        try:
            p = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True, timeout=cfg["source_timeout_seconds"])
            code, stdout, stderr = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as exc:
            code, stdout, stderr = 124, str(exc.stdout or ""), str(exc.stderr or "") + "REGISTERED_TIMEOUT"
        (output / (name + "_stdout.log")).write_text(stdout)
        (output / (name + "_stderr.log")).write_text(stderr)
        receipts.append({"stage": name, "command": command, "code": code, "wall_seconds": time.monotonic() - step})
        if code:
            break
    verify(protected)
    verify(registration["source_hashes"])
    count = re.search(r"Ran (\d+) tests", (output / "fixtures_stderr.log").read_text())
    result = {"status": "SOURCE_PASS" if len(receipts) == 2 and all(r["code"] == 0 for r in receipts) else "SOURCE_FAIL",
              "finished_utc": datetime.now(timezone.utc).isoformat(), "commands": receipts,
              "software_tests": int(count.group(1)) if count else None,
              "protected_hash_count": len(protected), "new_source_hash_count": len(sources),
              "wall_seconds": time.monotonic() - started, "traffic_ticks": 0, "traffic_updates": 0}
    (output / "source_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    raise SystemExit(0 if result["status"] == "SOURCE_PASS" else 1)


if __name__ == "__main__":
    main()
