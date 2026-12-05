"""Register and execute H32 source fixtures once; NEVER launches SUMO."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_architecture_v1.json"


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_new(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write("\n")


def verify(registration: dict) -> None:
    for name, expected in registration["hashes"].items():
        if digest(ROOT / name) != expected:
            raise RuntimeError("H32 frozen file changed: " + name)
    for name, expected in registration["protected_hashes"].items():
        p = Path(name)
        if digest(p if p.is_absolute() else ROOT / p) != expected:
            raise RuntimeError("protected original changed: " + name)
    for name, expected in registration["library_hashes"].items():
        if digest(Path(name)) != expected:
            raise RuntimeError("frozen software library changed: " + name)


def prepare_and_check() -> None:
    import numpy as np
    import torch
    cfg = json.loads(SETTINGS.read_text())
    if (cfg["traffic_authorized"] or cfg["traffic_fitting_authorized"]
            or cfg["software_seed"] != 32100 or cfg["nodes"] != 16 or cfg["actions"] != 4):
        raise ValueError("source-only stage/budget changed")
    out = ROOT / cfg["output_root"]
    out.mkdir(parents=True, exist_ok=False)
    with (out / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = json.loads((ROOT / cfg["prior_registration"]).read_text())
        registrations = [cfg["prior_registration"], *prior["settings"]["protected_registrations"]]
        protected: dict[str, str] = {}
        for ref in registrations:
            previous = json.loads((ROOT / ref).read_text())
            for name, expected in {**previous["hashes"], **previous.get("library_hashes", {})}.items():
                if name in protected and protected[name] != expected:
                    raise RuntimeError("prior frozen hash versions conflict: " + name)
                protected[name] = expected
        sources = [SETTINGS, Path(__file__), ROOT / cfg["source"], ROOT / cfg["test_source"],
                   ROOT / cfg["review_script"], ROOT / cfg["prior_registration"]]
        sources.extend(SETTINGS.parent.glob("*.md"))
        banned = {"setRoute", "setRouteID", "rerouteTraveltime", "rerouteEffort",
                  "changeTarget", "setSpeed", "setAcceleration", "slowDown",
                  "saveState", "loadState", "changeLane"}
        for name in (cfg["source"], cfg["test_source"], cfg["review_script"]):
            for node in ast.walk(ast.parse((ROOT / name).read_text())):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    raise RuntimeError("forbidden simulator call")
        libraries = {m.__file__: digest(Path(m.__file__)) for m in (np, torch)}
        libraries[sys.executable] = digest(Path(sys.executable))
        reg = {
            "registered_utc": stamp(), "settings": cfg,
            "hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
            "protected_hashes": protected, "library_hashes": libraries,
            "runtime": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__},
            "simulation_ticks": 0, "traffic_training_updates": 0,
            "fixture_method_count": sum(isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
                                        for n in ast.walk(ast.parse((ROOT / cfg["test_source"]).read_text()))),
        }
        verify(reg)
        save_new(out / "registration.json", reg)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, "-m", "unittest", cfg["test_module"], "-v"],
                                cwd=ROOT, capture_output=True, text=True,
                                timeout=cfg["timeout_seconds"])
        with (out / "software.log").open("x", encoding="utf-8") as log:
            log.write(result.stdout + result.stderr)
        verify(reg)
        receipt = {
            "status": "FIXTURES_PASS_REVIEW_PENDING" if result.returncode == 0 else "FIXTURES_FAIL",
            "finished_utc": stamp(), "returncode": result.returncode,
            "wall_seconds": time.perf_counter() - started, "simulation_ticks": 0,
            "traffic_training_updates": 0, "fixture_method_count": reg["fixture_method_count"],
            "protected_hash_count": len(protected),
        }
        save_new(out / "software_result.json", receipt)
        print(json.dumps(receipt))
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-and-check", action="store_true", required=True)
    parser.parse_args()
    prepare_and_check()
