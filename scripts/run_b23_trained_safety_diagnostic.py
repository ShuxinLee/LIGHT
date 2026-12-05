"""Ten-episode B23 safety diagnostic with PPO calibration."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/behavior_signal_summary/b23_expanded_baselines/trained_safety_v1"
PROTOCOL = ROOT / "experiments/b23-expanded-baselines/protocol_trained_safety_diagnostic_v1.md"
SEED = 1202
METHODS = {
    "ppo": ("configs/tsc/ppo.yml", "ppo"),
    "mappo": ("configs/tsc/mappo.yml", "mappo"),
    "ma2c": ("configs/tsc/ma2c.yml", "ma2c"),
    "maddpg": ("configs/tsc/maddpg.yml", "maddpg"),
}
HARMFUL = (
    "traceback", "killed", "out of memory", "cuda error", "typeerror",
    "phase index", "observation shape", "action space error", "reward shape",
    "behavior_data error",
)


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alias(method: str) -> str:
    return f"b23_safety_{method}_s{SEED}"


def child(method: str) -> None:
    import scripts.run_b23_expanded_baseline_smoke as base

    base.OUT = OUT
    base.SEED = SEED
    base.METHODS = METHODS
    base.alias = alias
    base.child(method)


def prepare() -> dict[str, str]:
    import yaml
    from utils.logger import load_config

    OUT.mkdir(parents=True, exist_ok=False)
    reference_path = ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg"
    reference = json.loads(reference_path.read_text())
    inputs = [ROOT / reference["dir"] / reference[key] for key in ("roadnetFile", "flowFile")]
    frozen = {str(path.relative_to(ROOT)): digest(path) for path in [reference_path, *inputs, PROTOCOL]}

    for method, (source, _) in METHODS.items():
        directory = OUT / method
        directory.mkdir()
        cfgpath = ROOT / "configs/tsc" / f"{alias(method)}.yml"
        simpath = ROOT / "configs/sim" / f"{alias(method)}.cfg"
        if cfgpath.exists() or simpath.exists():
            raise FileExistsError(f"Generated config already exists for {method}")
        config, _ = load_config(source)
        config["world"].update(
            interval=0.5, seed=SEED, freeze_sim_config=True,
            only_signal_control=True, disable_route_guidance=True,
            disable_reroute=True, disable_dynamic_assignment=True,
            disable_emv_injection=True, disable_emv_preemption=True,
            emv_preemption="none", strict_signal_transition=True,
            strict_yellow_duration_seconds=3.0, safety_diagnostics_enabled=True,
            behavior_state={"enabled": False}, behavior_data={"enabled": False},
            behavior_reward={"enabled": False},
        )
        config["model"].update(
            name=alias(method), device="cuda", use_gpu=True,
            train_model=True, test_model=True, load_model=False,
            behavior_gate=False, behavior_graph=False, behavior_confidence=False,
            use_behavior_gate=False, use_behavior_graph=False,
            use_behavior_confidence=False,
        )
        config["trainer"].update(
            episodes=10, steps=3600, test_steps=3600, action_interval=10,
            test_when_train=False, learning_start=0, yellow_length=3,
        )
        config["logger"].update(save_rate=10)
        cfgpath.write_text(yaml.safe_dump(config, sort_keys=False))

        xml = ET.Element("configuration")
        inp = ET.SubElement(xml, "input")
        for tag, path in zip(("net-file", "route-files"), inputs):
            ET.SubElement(inp, tag, value=str(path.resolve()))
        random_number = ET.SubElement(xml, "random_number")
        ET.SubElement(random_number, "seed", value=str(SEED))
        timing = ET.SubElement(xml, "time")
        ET.SubElement(timing, "step-length", value="0.5")
        processing = ET.SubElement(xml, "processing")
        ET.SubElement(processing, "scale", value="1")
        runtime = directory / "runtime.sumocfg"
        ET.ElementTree(xml).write(runtime)
        simpath.write_text(json.dumps({
            **reference, "name": alias(method), "seed": SEED,
            "combined_file": str(runtime.resolve()),
        }, indent=2))
        for path in (ROOT / source, cfgpath, simpath, runtime):
            frozen[str(path.relative_to(ROOT))] = digest(path)
        save(directory / "status.json", {"status": "PENDING"})

    for path in (ROOT / "scripts/run_b23_expanded_baseline_smoke.py", Path(__file__).resolve()):
        frozen[str(path.relative_to(ROOT))] = digest(path)
    for folder in ("agent", "trainer", "world", "generator", "common"):
        for path in (ROOT / folder).glob("*.py"):
            frozen[str(path.relative_to(ROOT))] = digest(path)
    save(OUT / "registration.json", {
        "hashes": frozen, "methods": list(METHODS), "seed": SEED,
        "episodes": 10, "steps": 3600, "test_steps": 3600,
        "max_parallel": 3, "ranking_authorized": False,
    })
    return frozen


def final_test_safety(method: str) -> tuple[int, int]:
    name = alias(method)
    logger = ROOT / "data/output_data/tsc" / f"sumo_{name}" / name / "v1" / "logger"
    files = list(logger.glob("*_STEP.jsonl"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one STEP log for {method}, found {len(files)}")
    collisions = 0
    teleports = 0
    for line in files[0].read_text().splitlines():
        row = json.loads(line)
        if row.get("mode") != "FINAL_TEST":
            continue
        safety = row.get("signal_safety", {})
        collisions += len(safety.get("collision_ids", []))
        teleports += len(safety.get("teleport_start_ids", []))
    return collisions, teleports


def execute(method: str, hashes: dict[str, str]) -> dict[str, object]:
    directory = OUT / method
    started = time.monotonic()
    try:
        if not all(digest(ROOT / path) == value for path, value in hashes.items()):
            raise RuntimeError("Frozen input or code drift")
        with (directory / "run.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--child", method],
                stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, SUMO_HOME="/usr/share/sumo"),
            )
            save(directory / "status.json", {"status": "RUNNING", "pid": process.pid})
            try:
                code = process.wait(timeout=7200)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("Diagnostic timeout")
        runtime = json.loads((directory / "runtime.json").read_text()) if (directory / "runtime.json").exists() else {}
        log_text = (directory / "run.log").read_text(errors="replace")
        common = runtime.get("common_evaluation", {})
        native = runtime.get("native_evaluation", {})
        values = [common.get("queue"), common.get("delay"), native.get("travel_time"), native.get("throughput")]
        final_collisions, final_teleports = final_test_safety(method)
        checks = {
            "exit_ok": code == 0,
            "phase_shape": runtime.get("action_counts") == [4] * 16,
            "duration": runtime.get("world_steps") == 39600,
            "updates": runtime.get("optimizer_steps", 0) > 0 and runtime.get("parameter_changed", False),
            "finite_metrics": all(isinstance(value, (int, float)) and math.isfinite(value) for value in values),
            "final_test_safety": final_collisions == 0 and final_teleports == 0,
            "unchanged": all(digest(ROOT / path) == value for path, value in hashes.items()),
            "final_metric": "Final Travel Time is" in log_text,
            "no_harmful_log": not any(token in log_text.lower() for token in HARMFUL),
        }
        result = {
            "method": method, "checks": checks, "passed": all(checks.values()),
            "final_test_collisions": final_collisions,
            "final_test_teleports": final_teleports,
            "runtime": runtime, "seconds": time.monotonic() - started,
        }
        save(directory / "decision.json", result)
        save(directory / "status.json", {
            "status": "COMPLETED" if code == 0 else "FAILED", "passed": result["passed"],
        })
        return result
    except Exception as error:
        save(directory / "status.json", {"status": "FAILED", "error": repr(error)})
        return {"method": method, "passed": False, "error": repr(error)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=METHODS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return

    import fcntl
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with (OUT.parent / "trained_safety_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = prepare()
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda method: execute(method, hashes), METHODS))
        decision = {
            "completed": sum("error" not in result for result in results),
            "passed_methods": [result["method"] for result in results if result.get("passed")],
            "methods": results, "ranking_authorized": False,
        }
        save(OUT / "decision.json", decision)
        print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

