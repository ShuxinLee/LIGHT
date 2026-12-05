"""Matched-budget B22 baseline screen with common read-only metrics."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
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
OUT = ROOT / "outputs/behavior_signal_summary/b22_baselines/screen_v1"
PROTOCOL = ROOT / "experiments/b22-baseline-selection/protocol_screen_v1.md"
SEEDS = (1111, 1112, 1113)
METHODS = {
    "fixedtime": ("configs/tsc/fixedtime.yml", "fixedtime", False),
    "maxpressure": ("configs/tsc/maxpressure.yml", "maxpressure", False),
    "sotl": ("configs/tsc/sotl.yml", "b22_sotl_screen_source", False),
    "dqn": ("configs/tsc/dqn.yml", "dqn", True),
    "presslight": ("configs/tsc/presslight.yml", "presslight", True),
    "ppo": ("configs/tsc/ppo.yml", "ppo", True),
    "ppo_lc": ("configs/experiments_dbh_redesign_h4/exp_redesign_h4_ppo_lc.yml",
               "exp_redesign_h4_ppo_lc", True),
    "shared_ppo_lc": ("configs/experiments_dbh_redesign_h4/exp_redesign_h4_shared_ppo_lc.yml",
                      "exp_redesign_h4_shared_ppo_lc", True),
}


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_name(method: str, seed: int) -> str:
    return f"b22_{method}_screen_s{seed}"


def register_sotl() -> None:
    from agent.sotl import SOTLAgent
    from common.registry import Registry

    class CheckpointFreeSOTL(SOTLAgent):
        def load_model(self, e: int) -> None:
            return None

    Registry.mapping["model_mapping"]["b22_sotl_screen_source"] = CheckpointFreeSOTL


def install_common_metrics(instances: list[object]) -> None:
    from common.metrics import Metrics
    from common.read_only_metrics import CommonMetricAccumulator

    original_init = Metrics.__init__
    original_clear = Metrics.clear
    original_update = Metrics.update

    def adapted_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.b22_common = CommonMetricAccumulator(self.world)
        instances.append(self)

    def adapted_clear(self):
        original_clear(self)
        self.b22_common.clear()

    def adapted_update(self, rewards=None):
        original_update(self, rewards)
        self.b22_common.update()

    Metrics.__init__ = adapted_init
    Metrics.clear = adapted_clear
    Metrics.update = adapted_update


def child(name: str) -> None:
    import agent  # noqa: F401 - populates the registry
    import torch
    from common.registry import Registry
    from world.world_sumo import World

    registration = json.loads((OUT / "registration.json").read_text())
    spec = next(item for item in registration["runs"] if item["run_name"] == name)
    method = spec["method"]
    register_sotl()
    Registry.mapping["model_mapping"][name] = Registry.mapping["model_mapping"][METHODS[method][1]]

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
            parameters = [parameter for group in self.param_groups for parameter in group["params"]]
            before = [parameter.detach().clone() for parameter in parameters]
            result = _original(self, *args, **kwargs)
            state["optimizer_steps"] += 1
            state["parameter_changed"] |= any(
                not torch.equal(parameter.detach(), old)
                for parameter, old in zip(parameters, before)
            )
            return result

        optimizer_class.step = tracked

    original_step = World.step
    worlds: list[object] = []

    def observed_step(world, action=None):
        if not worlds:
            worlds.append(world)
            state["intersections"] = len(world.intersections)
            state["action_counts"] = [len(intersection.phases) for intersection in world.intersections]
        result = original_step(world, action)
        state["world_steps"] += 1
        state["collisions_total"] += len(world.eng.simulation.getCollidingVehiclesIDList())
        state["teleports_total"] += len(world.eng.simulation.getStartingTeleportIDList())
        return result

    World.step = observed_step
    sys.argv = [
        "run.py", "-t", "tsc", "-a", name, "-w", "sumo", "-n", name,
        "-d", "onfly", "--interface", "libsumo", "--seed", str(spec["seed"]),
        "--prefix", f"seed{spec['seed']}", "--ngpu", "0", "--debug", "false",
    ]
    try:
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        if len(metric_instances) != 1:
            raise RuntimeError(f"Expected one Metrics instance, found {len(metric_instances)}")
        metric = metric_instances[0]
        state["common_evaluation"] = metric.b22_common.result()
        state["native_evaluation"] = {
            "queue": float(metric.queue()),
            "delay": float(metric.delay()),
            "travel_time": float(metric.real_average_travel_time()),
            "throughput": int(metric.throughput()),
        }
        output_root = (ROOT / "data/output_data/tsc" / f"sumo_{name}" / name /
                       f"seed{spec['seed']}" / "logger")
        step_files = list(output_root.glob("*_STEP.jsonl"))
        if len(step_files) != 1:
            raise RuntimeError(f"Expected one final-test step log, found {len(step_files)}")
        test_teleports = 0
        test_collisions = 0
        safety_flags: list[dict] = []
        with step_files[0].open() as stream:
            for line in stream:
                record = json.loads(line)
                safety = record.get("signal_safety", {})
                test_teleports += len(safety.get("teleport_start_ids", []))
                test_collisions += len(safety.get("collision_ids", []))
                safety_flags.append(safety)
        state.update(
            final_test_step_log=str(step_files[0].relative_to(ROOT)),
            final_test_teleports=test_teleports,
            inferred_train_teleports=state["teleports_total"] - test_teleports,
            final_test_collisions=test_collisions,
            inferred_train_collisions=state["collisions_total"] - test_collisions,
            only_signal_control_all=bool(safety_flags) and all(
                item.get("only_signal_control") is True for item in safety_flags
            ),
            route_guidance_disabled_all=bool(safety_flags) and all(
                item.get("disable_route_guidance") is True for item in safety_flags
            ),
        )
        save(OUT / name / "runtime.json", state)
    finally:
        if worlds:
            try:
                worlds[0].eng.close()
            except Exception:
                pass


def prepare() -> dict[str, str]:
    import yaml
    from utils.logger import load_config

    OUT.mkdir(parents=True, exist_ok=False)
    reference = json.loads((ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg").read_text())
    net_path = ROOT / reference["dir"] / reference["roadnetFile"]
    route_path = ROOT / reference["dir"] / reference["flowFile"]
    hashes: dict[str, str] = {
        str(net_path.relative_to(ROOT)): digest(net_path),
        str(route_path.relative_to(ROOT)): digest(route_path),
    }
    runs: list[dict] = []
    for method, (source_config, _, learned) in METHODS.items():
        hashes[source_config] = digest(ROOT / source_config)
        for seed in SEEDS:
            name = run_name(method, seed)
            directory = OUT / name
            directory.mkdir()
            config_path = ROOT / "configs/tsc" / f"{name}.yml"
            sim_path = ROOT / "configs/sim" / f"{name}.cfg"
            if config_path.exists() or sim_path.exists():
                raise FileExistsError(f"Preserving existing generated config for {name}")
            config, _ = load_config(source_config)
            config["world"].update(
                interval=0.5,
                seed=seed,
                freeze_sim_config=True,
                only_signal_control=True,
                disable_route_guidance=True,
                disable_reroute=True,
                disable_dynamic_assignment=True,
                disable_emv_injection=True,
                disable_emv_preemption=True,
                emv_preemption="none",
                strict_signal_transition=True,
                strict_yellow_duration_seconds=3.0,
                safety_diagnostics_enabled=True,
                behavior_state={"enabled": False},
                behavior_data={"enabled": False},
                behavior_reward={"enabled": False},
            )
            config["model"].update(
                name=name,
                train_model=learned,
                test_model=True,
                load_model=False,
                behavior_gate=False,
                behavior_graph=False,
                behavior_confidence=False,
                use_behavior_gate=False,
                use_behavior_graph=False,
                use_behavior_confidence=False,
            )
            config["trainer"].update(
                episodes=50,
                steps=7200,
                test_steps=7200,
                action_interval=20,
                test_when_train=False,
            )
            config["logger"]["save_rate"] = 10
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))

            xml = ET.Element("configuration")
            inputs = ET.SubElement(xml, "input")
            ET.SubElement(inputs, "net-file", value=str(net_path.resolve()))
            ET.SubElement(inputs, "route-files", value=str(route_path.resolve()))
            random_number = ET.SubElement(xml, "random_number")
            ET.SubElement(random_number, "seed", value=str(seed))
            timing = ET.SubElement(xml, "time")
            ET.SubElement(timing, "step-length", value=".5")
            processing = ET.SubElement(xml, "processing")
            ET.SubElement(processing, "scale", value="1")
            runtime_sumocfg = directory / "runtime.sumocfg"
            ET.ElementTree(xml).write(runtime_sumocfg)
            sim = dict(reference)
            sim.update(name=name, seed=seed, demand_scale=1.0,
                       combined_file=str(runtime_sumocfg.resolve()))
            sim_path.write_text(json.dumps(sim, indent=2))

            output_dir = (ROOT / "data/output_data/tsc" / f"sumo_{name}" / name /
                          f"seed{seed}")
            spec = {
                "run_name": name,
                "method": method,
                "seed": seed,
                "learned": learned,
                "episodes": 50 if learned else 0,
                "train_simulation_seconds": 50 * 3600 if learned else 0,
                "test_simulation_seconds": 3600,
                "config": str(config_path.relative_to(ROOT)),
                "sim_config": str(sim_path.relative_to(ROOT)),
                "output_dir": str(output_dir.relative_to(ROOT)),
                "log_path": str((directory / "run.log").relative_to(ROOT)),
            }
            runs.append(spec)
            save(directory / "status.json", {"status": "PENDING"})
            for path in (config_path, sim_path, runtime_sumocfg):
                hashes[str(path.relative_to(ROOT))] = digest(path)

    core_paths = [
        PROTOCOL,
        ROOT / "experiments/b22-baseline-selection/baseline_candidate_compatibility_audit.md",
        ROOT / "common/read_only_metrics.py",
        Path(__file__),
        ROOT / "trainer/tsc_trainer.py",
        ROOT / "common/metrics.py",
        ROOT / "world/world_sumo.py",
        ROOT / "generator/lane_vehicle.py",
    ]
    core_paths.extend((ROOT / "agent").glob("*.py"))
    for path in core_paths:
        hashes[str(path.relative_to(ROOT))] = digest(path)
    registration = {
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "created_before_runs": True,
        "seeds": list(SEEDS),
        "max_parallel": 2,
        "ranking_stage": "screen_not_confirmation",
        "hashes": hashes,
        "runs": runs,
    }
    save(OUT / "registration.json", registration)
    write_status_csv(runs)
    return hashes


def execute(spec: dict, hashes: dict[str, str]) -> dict:
    name = spec["run_name"]
    directory = OUT / name
    status = json.loads((directory / "status.json").read_text())
    if status["status"] == "COMPLETED":
        return json.loads((directory / "decision.json").read_text())
    started = time.time()
    try:
        if not all(digest(ROOT / path) == expected for path, expected in hashes.items()):
            raise RuntimeError("Registered input/code drift")
        with (directory / "run.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--child", name],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, SUMO_HOME="/usr/share/sumo"),
            )
            save(directory / "status.json", {
                "status": "RUNNING", "pid": process.pid, "start_time": started,
            })
            try:
                code = process.wait(timeout=21600)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
        runtime = json.loads((directory / "runtime.json").read_text())
        common = runtime["common_evaluation"]
        native = runtime["native_evaluation"]
        learned = spec["learned"]
        expected_steps = 50 * 7200 + 7200 if learned else 7200
        queue_difference = abs(float(common["queue"]) - float(native["queue"]))
        delay_difference = abs(float(common["delay"]) - float(native["delay"]))
        checks = {
            "exit_ok": code == 0,
            "duration": runtime["world_steps"] == expected_steps,
            "decision_samples": common["decisions"] == 360,
            "intersection_samples": common["intersection_samples"] == 5760,
            "finite": all(math.isfinite(float(common[key])) for key in ("queue", "delay")),
            "queue_matches_native": queue_difference < 1e-5,
            "learned_delay_matches_native": (delay_difference < 1e-5) if learned else True,
            "optimizer_updated": (
                runtime["optimizer_steps"] > 0 and runtime["parameter_changed"]
            ) if learned else runtime["optimizer_steps"] == 0,
            "phase_shape": runtime["action_counts"] == [4] * 16,
            "no_collisions": runtime["collisions_total"] == 0,
            "only_signal_control": runtime["only_signal_control_all"],
            "route_guidance_disabled": runtime["route_guidance_disabled_all"],
            "inputs_unchanged": all(
                digest(ROOT / path) == expected for path, expected in hashes.items()
            ),
        }
        safety_eligible = all(checks.values()) and runtime["final_test_teleports"] == 0
        result = {
            "run_name": name,
            "method": spec["method"],
            "seed": spec["seed"],
            "passed_engineering": all(checks.values()),
            "safety_eligible": safety_eligible,
            "checks": checks,
            "metrics": {key: common[key] for key in ("queue", "delay")},
            "travel_time": native["travel_time"],
            "throughput": native["throughput"],
            "final_test_teleports": runtime["final_test_teleports"],
            "train_teleports": runtime["inferred_train_teleports"],
            "optimizer_steps": runtime["optimizer_steps"],
            "seconds": time.time() - started,
        }
        save(directory / "decision.json", result)
        save(directory / "status.json", {
            "status": "COMPLETED" if code == 0 else "FAILED",
            "passed_engineering": result["passed_engineering"],
            "safety_eligible": safety_eligible,
            "end_time": time.time(),
        })
        return result
    except Exception as error:
        failure = {
            "run_name": name,
            "method": spec["method"],
            "seed": spec["seed"],
            "error": repr(error),
            "seconds": time.time() - started,
        }
        save(directory / "decision.json", failure)
        save(directory / "status.json", {
            "status": "FAILED", "error": repr(error), "end_time": time.time(),
        })
        return failure


def write_status_csv(runs: list[dict]) -> None:
    fields = ["run_name", "method", "seed", "learned", "episodes", "status",
              "pid", "passed_engineering", "safety_eligible", "output_dir", "log_path"]
    temporary = OUT / "run_status.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for spec in runs:
            status_path = OUT / spec["run_name"] / "status.json"
            status = json.loads(status_path.read_text()) if status_path.exists() else {"status": "MISSING"}
            writer.writerow({
                "run_name": spec["run_name"],
                "method": spec["method"],
                "seed": spec["seed"],
                "learned": spec["learned"],
                "episodes": spec["episodes"],
                "status": status.get("status"),
                "pid": status.get("pid", ""),
                "passed_engineering": status.get("passed_engineering", ""),
                "safety_eligible": status.get("safety_eligible", ""),
                "output_dir": spec["output_dir"],
                "log_path": spec["log_path"],
            })
    temporary.replace(OUT / "run_status.csv")


def validate_registration(registration: dict) -> dict:
    import yaml

    runs = registration["runs"]
    unique_fields = ("run_name", "config", "sim_config", "output_dir", "log_path")
    checks: dict[str, bool] = {
        "run_count_24": len(runs) == 24,
        "methods_8": set(item["method"] for item in runs) == set(METHODS),
        "seeds_exact": set(item["seed"] for item in runs) == set(SEEDS),
        "three_runs_per_method": all(
            sum(item["method"] == method for item in runs) == 3 for method in METHODS
        ),
        "registered_hashes_match": all(
            (ROOT / path).exists() and digest(ROOT / path) == expected
            for path, expected in registration["hashes"].items()
        ),
    }
    for field in unique_fields:
        checks[f"unique_{field}"] = len({item[field] for item in runs}) == len(runs)
    config_checks = []
    for spec in runs:
        config_path = ROOT / spec["config"]
        sim_path = ROOT / spec["sim_config"]
        config = yaml.safe_load(config_path.read_text())
        world = config["world"]
        model = config["model"]
        trainer = config["trainer"]
        sim = json.loads(sim_path.read_text())
        config_checks.append(
            config_path.exists()
            and sim_path.exists()
            and trainer["episodes"] == 50
            and trainer["steps"] == 7200
            and trainer["test_steps"] == 7200
            and trainer["action_interval"] == 20
            and model["train_model"] is spec["learned"]
            and model["test_model"] is True
            and world["only_signal_control"] is True
            and world["disable_route_guidance"] is True
            and world["disable_reroute"] is True
            and world["disable_dynamic_assignment"] is True
            and world["behavior_state"]["enabled"] is False
            and world["behavior_data"]["enabled"] is False
            and world["behavior_reward"]["enabled"] is False
            and sim["demand_scale"] == 1.0
            and "spatially_heterogeneous.rou.xml" in sim["flowFile"]
        )
    checks["all_config_boundaries"] = all(config_checks)
    result = {"passed": all(checks.values()), "checks": checks, "runs": len(runs)}
    save(OUT / "pre_run_check.json", result)
    if not result["passed"]:
        raise RuntimeError("B22 screen pre-run check failed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return
    if args.max_parallel < 1 or args.max_parallel > 2:
        raise ValueError("Frozen screen protocol permits one or two workers")

    import fcntl

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with (OUT.parent / "screen_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            registration = json.loads((OUT / "registration.json").read_text())
            hashes = registration["hashes"]
            runs = registration["runs"]
            states = [json.loads((OUT / item["run_name"] / "status.json").read_text())["status"]
                      for item in runs]
            if any(state not in {"PENDING", "COMPLETED"} for state in states):
                raise RuntimeError("Audit FAILED/RUNNING entries before resume")
        else:
            hashes = prepare()
            registration = json.loads((OUT / "registration.json").read_text())
            runs = registration["runs"]
        validate_registration(registration)
        if args.prepare_only:
            print(json.dumps({"prepared": len(runs), "output": str(OUT)}, indent=2))
            return
        if not args.all:
            raise ValueError("Use --all for the frozen complete screen")
        results: list[dict] = []
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            futures = {pool.submit(execute, spec, hashes): spec for spec in runs}
            for future in as_completed(futures):
                results.append(future.result())
                write_status_csv(runs)
        decision = {
            "completed": sum("metrics" in item for item in results),
            "failed": sum("error" in item for item in results),
            "ranking_requires_analysis": True,
            "independent_confirmation_required": True,
            "results": sorted(results, key=lambda item: item["run_name"]),
        }
        save(OUT / "decision.json", decision)
        write_status_csv(runs)
        print(json.dumps({key: decision[key] for key in ("completed", "failed")}, indent=2))


if __name__ == "__main__":
    main()
