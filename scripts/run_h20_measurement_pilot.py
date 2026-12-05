"""Isolated evaluation-only instrumentation of the verified S4 policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_measurement/v1"
PREFIX = "h20_measurement_v1_seed321"
TARGET = ROOT / "data/output_data/tsc/sumo_safety_s4_shared_ppo_lc/changsha4x4_safety_s4_seed321" / PREFIX


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def save(name: str, value: dict) -> None:
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def child() -> None:
    from world.world_sumo import World
    from utils.behavior.service_events import ServiceEventCollector
    original = World.step
    collectors = []

    def instrumented(world, *args, **kwargs):
        if not collectors:
            collectors.append(ServiceEventCollector(world, OUT))
        collector = collectors[0]
        collector.before_step()
        result = original(world, *args, **kwargs)
        collector.after_step()
        return result

    World.step = instrumented
    sys.argv = ["run.py", "-t", "tsc", "-a", "safety_s4_shared_ppo_lc",
                "-w", "sumo", "-n", "changsha4x4_safety_s4_seed321", "-d", "onfly",
                "--interface", "libsumo", "--seed", "321", "--prefix", PREFIX,
                "--ngpu", "0", "--debug", "false"]
    try:
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    finally:
        for collector in collectors:
            collector.close()
            save("measurement_counts.json", {"steps": collector.steps, "counts": collector.counts})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    if args.child:
        child()
        return
    import scripts.run_dbh_safety_s4 as safety
    if OUT.exists() or TARGET.exists():
        raise FileExistsError("Pilot artifacts already exist; preserve them and audit before retrying")
    manifest = safety.checkpoint_manifest(321)
    files = [ROOT / "experiments/h20-service-dynamics/protocol_measurement_v1.md",
             ROOT / "utils/behavior/service_events.py", Path(__file__),
             ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml",
             ROOT / "data/raw_data/changsha4x4/changsha4x4.net.xml",
             ROOT / "world/world_sumo.py", ROOT / "agent/ppo.py"]
    frozen = {str(p.relative_to(ROOT)): digest(p) for p in files}
    OUT.mkdir(parents=True)
    (TARGET / "model").mkdir(parents=True)
    for name in manifest:
        shutil.copy2(safety.source_model_dir(321) / name, TARGET / "model" / name)
    save("registration.json", {"hashes": frozen, "checkpoints": manifest,
                               "training": False, "efficacy": "NOT_TESTED"})
    save("status.json", {"status": "RUNNING", "parent_pid": os.getpid()})
    env = os.environ.copy()
    env["SUMO_HOME"] = "/usr/share/sumo"
    with (OUT / "evaluation.log").open("x", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--child"],
                                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    if result.returncode:
        save("status.json", {"status": "FAILED", "returncode": result.returncode})
        raise RuntimeError("Pilot evaluation failed; see preserved evaluation.log")
    safety.target_output = lambda seed: TARGET
    report = safety.analyze(321, (OUT / "evaluation.log").read_text())
    types = set()
    crossings = 0
    with (OUT / "crossings.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            types.add(row["type_oracle"])
            crossings += 1
    original = json.loads((safety.OUTPUT / "seed321_safety_result.json").read_text())
    report.update(crossings=crossings, vehicle_types=sorted(types),
                  frozen_inputs_unchanged=all(digest(ROOT / p) == h for p, h in frozen.items()),
                  same_final_endpoint_as_s4=report["final_metric_line"] == original["final_metric_line"],
                  efficacy="NOT_TESTED", next_step="INDEPENDENT_CENSORED_SERVICE_DATASET")
    report["measurement_pass"] = (report["gate_pass"] and crossings > 100 and len(types) >= 3
                                  and report["frozen_inputs_unchanged"]
                                  and report["same_final_endpoint_as_s4"])
    save("decision.json", report)
    save("status.json", {"status": "COMPLETED", "measurement_pass": report["measurement_pass"]})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
