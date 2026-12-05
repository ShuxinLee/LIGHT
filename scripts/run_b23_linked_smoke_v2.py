"""Verify linked multi-agent execution after the B23 alias postmortem."""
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
OUT = ROOT / "outputs/behavior_signal_summary/b23_expanded_baselines/smoke_v2_linked"
PROTOCOL = ROOT / "experiments/b23-expanded-baselines/protocol_linked_smoke_v2.md"
SEED = 1203
METHODS = {
    "mappo": ("configs/tsc/mappo.yml", "mappo"),
    "ma2c": ("configs/tsc/ma2c.yml", "ma2c"),
    "maddpg": ("configs/tsc/maddpg.yml", "maddpg"),
}
HARMFUL = ("traceback", "killed", "out of memory", "cuda error", "typeerror")


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alias(method: str) -> str:
    return f"b23_linked_{method}_s{SEED}"


def child(method: str) -> None:
    import agent
    from common.registry import Registry
    import scripts.run_b23_expanded_baseline_smoke as base

    source_name = METHODS[method][1]
    cls = Registry.mapping["model_mapping"][source_name]
    original_link = cls.link_agents
    linking = {"link_calls": 0, "linked_agent_counts": []}

    def tracked_link(self, agents):
        linking["link_calls"] += 1
        linking["linked_agent_counts"].append(len(agents))
        return original_link(self, agents)

    cls.link_agents = tracked_link
    base.OUT = OUT
    base.SEED = SEED
    base.METHODS = METHODS
    base.alias = alias
    base.child(method)
    runtime_path = OUT / method / "runtime.json"
    runtime = json.loads(runtime_path.read_text())
    runtime.update(linking)
    save(runtime_path, runtime)


def prepare() -> dict[str, str]:
    import yaml
    from utils.logger import load_config

    OUT.mkdir(parents=True, exist_ok=False)
    reference_path = ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg"
    reference = json.loads(reference_path.read_text())
    inputs = [ROOT / reference["dir"] / reference[key] for key in ("roadnetFile", "flowFile")]
    frozen = {str(path.relative_to(ROOT)): digest(path) for path in [reference_path, *inputs, PROTOCOL]}

    for method, (source, source_name) in METHODS.items():
        directory = OUT / method
        directory.mkdir()
        cfgpath = ROOT / "configs/tsc" / f"{alias(method)}.yml"
        simpath = ROOT / "configs/sim" / f"{alias(method)}.cfg"
        if cfgpath.exists() or simpath.exists():
            raise FileExistsError(f"Generated config exists for {method}")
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
            name=source_name, device="cuda", use_gpu=True,
            train_model=True, test_model=True, load_model=False,
            batch_size=32, update_interval=32,
            behavior_gate=False, behavior_graph=False, behavior_confidence=False,
            use_behavior_gate=False, use_behavior_graph=False,
            use_behavior_confidence=False,
        )
        config["trainer"].update(
            episodes=1, steps=1200, test_steps=1200, action_interval=20,
            test_when_train=False, learning_start=0, buffer_size=256,
            update_model_rate=1, update_target_rate=10, yellow_length=3,
        )
        config["logger"].update(save_rate=1)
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
        "max_parallel": 3, "ranking_authorized": False,
        "resolved_model_names": {method: spec[1] for method, spec in METHODS.items()},
    })
    return frozen


def final_test_teleports(method: str) -> int:
    name = alias(method)
    logger = ROOT / "data/output_data/tsc" / f"sumo_{name}" / name / "v1" / "logger"
    files = list(logger.glob("*_STEP.jsonl"))
    if len(files) != 1:
        return -1
    total = 0
    for line in files[0].read_text().splitlines():
        row = json.loads(line)
        if row.get("mode") == "FINAL_TEST":
            total += len(row.get("signal_safety", {}).get("teleport_start_ids", []))
    return total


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
            code = process.wait(timeout=1800)
        runtime = json.loads((directory / "runtime.json").read_text())
        log_text = (directory / "run.log").read_text(errors="replace")
        common = runtime.get("common_evaluation", {})
        native = runtime.get("native_evaluation", {})
        values = [common.get("queue"), common.get("delay"), native.get("travel_time"), native.get("throughput")]
        checks = {
            "exit_ok": code == 0,
            "linked": runtime.get("link_calls") == 16 and runtime.get("linked_agent_counts") == [16] * 16,
            "phase_shape": runtime.get("action_counts") == [4] * 16,
            "duration": runtime.get("world_steps") == 2400,
            "updates": runtime.get("optimizer_steps", 0) > 0 and runtime.get("parameter_changed", False),
            "finite_metrics": all(isinstance(value, (int, float)) and math.isfinite(value) for value in values),
            "unchanged": all(digest(ROOT / path) == value for path, value in hashes.items()),
            "final_metric": "Final Travel Time is" in log_text,
            "no_harmful_log": not any(token in log_text.lower() for token in HARMFUL),
        }
        result = {
            "method": method, "checks": checks, "passed": all(checks.values()),
            "final_test_teleports_descriptive": final_test_teleports(method),
            "runtime": runtime, "seconds": time.monotonic() - started,
        }
        save(directory / "decision.json", result)
        save(directory / "status.json", {"status": "COMPLETED", "passed": result["passed"]})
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
    with (OUT.parent / "linked_smoke_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = prepare()
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda method: execute(method, hashes), METHODS))
        decision = {
            "passed": all(result.get("passed", False) for result in results),
            "passed_methods": [result["method"] for result in results if result.get("passed")],
            "methods": results, "ranking_authorized": False,
        }
        save(OUT / "decision.json", decision)
        print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

