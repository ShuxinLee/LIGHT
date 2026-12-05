"""B23 engineering smoke for additional repository-native learned baselines."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/behavior_signal_summary/b23_expanded_baselines/smoke_v1"
PROTOCOL = ROOT / "experiments/b23-expanded-baselines/protocol_compatibility_smoke_v1.md"
SEED = 1201
METHODS = {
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
    return f"b23_{method}_smoke_s{SEED}"


def install_common_metrics(instances: list[object]) -> None:
    from common.metrics import Metrics
    from common.read_only_metrics import CommonMetricAccumulator

    original_init = Metrics.__init__
    original_clear = Metrics.clear
    original_update = Metrics.update

    def adapted_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.b23_common = CommonMetricAccumulator(self.world)
        instances.append(self)

    def adapted_clear(self):
        original_clear(self)
        self.b23_common.clear()

    def adapted_update(self, rewards=None):
        original_update(self, rewards)
        self.b23_common.update()

    Metrics.__init__ = adapted_init
    Metrics.clear = adapted_clear
    Metrics.update = adapted_update


def child(method: str) -> None:
    import agent  # noqa: F401
    import torch
    from common.registry import Registry
    from world.world_sumo import World

    Registry.mapping["model_mapping"][alias(method)] = Registry.mapping["model_mapping"][METHODS[method][1]]
    metric_instances: list[object] = []
    install_common_metrics(metric_instances)
    state = {
        "optimizer_steps": 0,
        "parameter_changed": False,
        "world_steps": 0,
        "collisions_total": 0,
        "teleports_total": 0,
        "intersections": 0,
        "action_counts": [],
    }

    for optimizer_class in (torch.optim.Adam, torch.optim.RMSprop):
        original = optimizer_class.step

        def tracked(self, *args, _original=original, **kwargs):
            parameters = [p for group in self.param_groups for p in group["params"]]
            before = [p.detach().clone() for p in parameters]
            result = _original(self, *args, **kwargs)
            state["optimizer_steps"] += 1
            state["parameter_changed"] |= any(
                not torch.equal(p.detach(), old) for p, old in zip(parameters, before)
            )
            return result

        optimizer_class.step = tracked

    original_step = World.step
    worlds: list[object] = []

    def observed_step(world, action=None):
        if not worlds:
            worlds.append(world)
            state["intersections"] = len(world.intersections)
            state["action_counts"] = [len(i.phases) for i in world.intersections]
        result = original_step(world, action)
        state["world_steps"] += 1
        state["collisions_total"] += len(world.eng.simulation.getCollidingVehiclesIDList())
        state["teleports_total"] += len(world.eng.simulation.getStartingTeleportIDList())
        return result

    World.step = observed_step
    sys.argv = [
        "run.py", "-t", "tsc", "-a", alias(method), "-w", "sumo",
        "-n", alias(method), "-d", "onfly", "--interface", "libsumo",
        "--seed", str(SEED), "--prefix", "v1", "--ngpu", "0",
        "--debug", "false",
    ]
    try:
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        if len(metric_instances) != 1:
            raise RuntimeError(f"Expected one Metrics instance, found {len(metric_instances)}")
        metric = metric_instances[0]
        state["common_evaluation"] = metric.b23_common.result()
        state["native_evaluation"] = {
            "queue": float(metric.queue()),
            "delay": float(metric.delay()),
            "travel_time": float(metric.real_average_travel_time()),
            "throughput": int(metric.throughput()),
        }
    finally:
        save(OUT / method / "runtime.json", state)
        if worlds:
            try:
                worlds[0].eng.close()
            except Exception:
                pass


def prepare() -> dict[str, str]:
    import yaml
    from utils.logger import load_config

    OUT.mkdir(parents=True, exist_ok=False)
    reference_path = ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg"
    reference = json.loads(reference_path.read_text())
    inputs = [ROOT / reference["dir"] / reference[key] for key in ("roadnetFile", "flowFile")]
    frozen: dict[str, str] = {
        str(path.relative_to(ROOT)): digest(path) for path in [reference_path, *inputs, PROTOCOL]
    }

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

    for folder in ("agent", "trainer", "world", "generator", "common"):
        for path in (ROOT / folder).glob("*.py"):
            frozen[str(path.relative_to(ROOT))] = digest(path)
    frozen[str(Path(__file__).resolve().relative_to(ROOT))] = digest(Path(__file__).resolve())
    save(OUT / "registration.json", {
        "hashes": frozen, "methods": list(METHODS), "seed": SEED,
        "max_parallel": 3, "rank_authorized": False,
        "scenario": "S4 synthetic spatial heterogeneity",
    })
    return frozen


def execute(method: str, hashes: dict[str, str]) -> dict[str, object]:
    directory = OUT / method
    status = json.loads((directory / "status.json").read_text())
    if status["status"] == "COMPLETED":
        return json.loads((directory / "decision.json").read_text())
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
                code = process.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("Smoke timeout")
        runtime = json.loads((directory / "runtime.json").read_text()) if (directory / "runtime.json").exists() else {}
        log_text = (directory / "run.log").read_text(errors="replace")
        metrics = runtime.get("common_evaluation", {})
        metric_values = [metrics.get(key) for key in ("queue", "delay", "travel_time", "throughput")]
        checks = {
            "exit_ok": code == 0,
            "phase_shape": runtime.get("action_counts") == [4] * 16,
            "duration": runtime.get("world_steps") == 2400,
            "safety": runtime.get("collisions_total", -1) == 0 and runtime.get("teleports_total", -1) == 0,
            "updates": runtime.get("optimizer_steps", 0) > 0 and runtime.get("parameter_changed", False),
            "finite_common_metrics": all(isinstance(v, (int, float)) and math.isfinite(v) for v in metric_values),
            "unchanged": all(digest(ROOT / path) == value for path, value in hashes.items()),
            "final_metric": "Final Travel Time is" in log_text,
            "no_harmful_log": not any(token in log_text.lower() for token in HARMFUL),
        }
        result = {
            "method": method, "checks": checks, "passed": all(checks.values()),
            "seconds": time.monotonic() - started, "runtime": runtime,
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
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return

    import fcntl
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with (OUT.parent / "smoke_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = json.loads((OUT / "registration.json").read_text())["hashes"] if args.resume else prepare()
        if args.resume:
            valid = {"PENDING", "COMPLETED"}
            states = [json.loads((OUT / method / "status.json").read_text())["status"] for method in METHODS]
            if not all(state in valid for state in states):
                raise RuntimeError("Audit failed or stale run exists before resume")
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda method: execute(method, hashes), METHODS))
        decision = {
            "passed": all(result.get("passed", False) for result in results),
            "methods": results, "ranking_authorized": False,
        }
        save(OUT / "decision.json", decision)
        print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

