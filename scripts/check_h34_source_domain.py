"""Freeze and execute the bounded H34 source-only topology/support gate once."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "experiments/h34-native-actuation-domain/settings_source_v1.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(groups: dict[str, dict[str, str]]) -> None:
    for group in groups.values():
        for name, expected in group.items():
            path = Path(name) if name.startswith("/") else ROOT / name
            if digest(path) != expected:
                raise RuntimeError("frozen source input changed:" + name)


def main() -> None:
    import sumolib
    from sumolib.net.connection import Connection
    from sumolib.net.node import Node
    cfg = json.loads(SETTINGS.read_text())
    if cfg["traffic_authorized"] or cfg["training_authorized"]:
        raise ValueError("source-only gate cannot authorize traffic")
    inherited = json.loads((ROOT / cfg["inherited_registration"]).read_text())
    protected = {key: inherited[key] for key in ("hashes", "protected_hashes", "library_hashes", "runtime_hashes")}
    verify(protected)
    files = [Path(__file__), SETTINGS, ROOT / cfg["protocol"], ROOT / cfg["network_file"],
             ROOT / "utils/traffic/native_actuation_domain.py", ROOT / "tests/test_native_actuation_domain.py",
             ROOT / "scripts/review_h34_source_domain.py"]
    libraries = [Path(sumolib.__file__), Path(inspect.getfile(sumolib.net)), Path(inspect.getfile(Connection)), Path(inspect.getfile(Node))]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    library_hashes = {str(p): digest(p) for p in libraries}
    output = ROOT / cfg["output_root"]
    output.mkdir(parents=True, exist_ok=False)
    reg = {"registered_utc": datetime.now(timezone.utc).isoformat(), "settings": cfg,
           "new_hashes": hashes, "new_library_hashes": library_hashes,
           "inherited_groups": protected, "traffic_authorized": False}
    with (output / "registration.json").open("x") as stream:
        json.dump(reg, stream, indent=2)
    verify({**protected, "new": hashes, "new_libraries": library_hashes})
    commands = [([sys.executable, "-m", "unittest", "tests.test_native_actuation_domain", "-v"], cfg["source_timeout_seconds"], "fixtures"),
                ([sys.executable, "scripts/review_h34_source_domain.py", "--output", str(output)], cfg["review_timeout_seconds"], "review")]
    results = []
    for command, timeout, name in commands:
        started = time.monotonic()
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
            env=dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""))
        (output / (name + ".log")).write_text(run.stdout + run.stderr)
        results.append({"command": command, "code": run.returncode, "wall_seconds": time.monotonic() - started})
        if run.returncode:
            break
    verify({**protected, "new": hashes, "new_libraries": library_hashes})
    report = {"status": "SOURCE_PASS" if len(results) == 2 and all(r["code"] == 0 for r in results) else "SOURCE_FAIL",
              "finished_utc": datetime.now(timezone.utc).isoformat(), "commands": results,
              "actual_traffic_ticks": 0, "training_updates": 0}
    with (output / "source_result.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report))
    if report["status"] != "SOURCE_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    main()
