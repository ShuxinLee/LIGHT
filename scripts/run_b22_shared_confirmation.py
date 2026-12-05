"""Independent 200-episode PPO versus Shared-PPO-LC confirmation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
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
from scripts import run_b22_baseline_screen as screen

OUT = ROOT / "outputs/behavior_signal_summary/b22_baselines/shared_confirmation_v1"
PROTOCOL = ROOT / "experiments/b22-baseline-selection/protocol_shared_confirmation_v1.md"
SEEDS = (1121, 1122, 1123)
METHODS = {
    "ppo": ("configs/tsc/ppo.yml", "ppo"),
    "shared_ppo_lc": (
        "configs/experiments_dbh_redesign_h4/exp_redesign_h4_shared_ppo_lc.yml",
        "exp_redesign_h4_shared_ppo_lc",
    ),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def run_name(method: str, seed: int) -> str:
    return f"b22_confirm_{method}_s{seed}"


def child(name: str) -> None:
    import agent  # noqa: F401
    import torch
    from common.registry import Registry
    from world.world_sumo import World

    registration = json.loads((OUT / "registration.json").read_text())
    spec = next(item for item in registration["runs"] if item["run_name"] == name)
    Registry.mapping["model_mapping"][name] = Registry.mapping["model_mapping"][METHODS[spec["method"]][1]]
    metric_instances: list[object] = []
    screen.install_common_metrics(metric_instances)
    state: dict[str, object] = {
        "optimizer_steps": 0,
        "parameter_changed": False,
        "world_steps": 0,
        "collisions_total": 0,
        "teleports_total": 0,
        "action_counts": [],
    }
    for optimizer_class in (torch.optim.Adam, torch.optim.RMSprop):
        original = optimizer_class.step

        def tracked(self, *args, _original=original, **kwargs):
            parameters = [parameter for group in self.param_groups for parameter in group["params"]]
            before = [parameter.detach().clone() for parameter in parameters]
            result = _original(self, *args, **kwargs)
            state["optimizer_steps"] = int(state["optimizer_steps"]) + 1
            state["parameter_changed"] = bool(state["parameter_changed"]) or any(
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
            state["action_counts"] = [len(intersection.phases) for intersection in world.intersections]
        result = original_step(world, action)
        state["world_steps"] = int(state["world_steps"]) + 1
        state["collisions_total"] = int(state["collisions_total"]) + len(
            world.eng.simulation.getCollidingVehiclesIDList()
        )
        state["teleports_total"] = int(state["teleports_total"]) + len(
            world.eng.simulation.getStartingTeleportIDList()
        )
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
        output_root = ROOT / "data/output_data/tsc" / f"sumo_{name}" / name / f"seed{spec['seed']}" / "logger"
        step_files = list(output_root.glob("*_STEP.jsonl"))
        if len(step_files) != 1:
            raise RuntimeError(f"Expected one final-test step log, found {len(step_files)}")
        test_teleports = 0
        test_collisions = 0
        flags: list[dict[str, object]] = []
        with step_files[0].open() as stream:
            for line in stream:
                safety = json.loads(line).get("signal_safety", {})
                test_teleports += len(safety.get("teleport_start_ids", []))
                test_collisions += len(safety.get("collision_ids", []))
                flags.append(safety)
        state.update(
            final_test_step_log=str(step_files[0].relative_to(ROOT)),
            final_test_teleports=test_teleports,
            inferred_train_teleports=int(state["teleports_total"]) - test_teleports,
            final_test_collisions=test_collisions,
            inferred_train_collisions=int(state["collisions_total"]) - test_collisions,
            only_signal_control_all=bool(flags) and all(item.get("only_signal_control") is True for item in flags),
            route_guidance_disabled_all=bool(flags) and all(item.get("disable_route_guidance") is True for item in flags),
        )
        save(OUT / name / "runtime.json", state)
    finally:
        if worlds:
            try:
                worlds[0].eng.close()
            except Exception:
                pass


def prepare() -> dict[str, object]:
    import yaml
    from utils.logger import load_config

    if OUT.exists():
        raise FileExistsError(f"Preserving existing confirmation output: {OUT}")
    OUT.mkdir(parents=True)
    reference = json.loads((ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg").read_text())
    net_path = ROOT / reference["dir"] / reference["roadnetFile"]
    route_path = ROOT / reference["dir"] / reference["flowFile"]
    hashes: dict[str, str] = {
        str(PROTOCOL.relative_to(ROOT)): digest(PROTOCOL),
        str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
        str(net_path.relative_to(ROOT)): digest(net_path),
        str(route_path.relative_to(ROOT)): digest(route_path),
        "common/read_only_metrics.py": digest(ROOT / "common/read_only_metrics.py"),
        "trainer/tsc_trainer.py": digest(ROOT / "trainer/tsc_trainer.py"),
        "world/world_sumo.py": digest(ROOT / "world/world_sumo.py"),
    }
    runs: list[dict[str, object]] = []
    for method, (source_config, _) in METHODS.items():
        hashes[source_config] = digest(ROOT / source_config)
        for seed in SEEDS:
            name = run_name(method, seed)
            directory = OUT / name
            directory.mkdir()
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
                train_model=True,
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
                episodes=200,
                steps=7200,
                test_steps=7200,
                action_interval=20,
                test_when_train=False,
            )
            config["logger"]["save_rate"] = 20
            config_path = ROOT / "configs/tsc" / f"{name}.yml"
            sim_path = ROOT / "configs/sim" / f"{name}.cfg"
            if config_path.exists() or sim_path.exists():
                raise FileExistsError(f"Preserving generated config for {name}")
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
            sim.update(name=name, seed=seed, demand_scale=1.0, combined_file=str(runtime_sumocfg.resolve()))
            sim_path.write_text(json.dumps(sim, indent=2))
            output_dir = ROOT / "data/output_data/tsc" / f"sumo_{name}" / name / f"seed{seed}"
            spec = {
                "run_name": name,
                "method": method,
                "seed": seed,
                "episodes": 200,
                "steps": 7200,
                "test_steps": 7200,
                "config": str(config_path.relative_to(ROOT)),
                "sim_config": str(sim_path.relative_to(ROOT)),
                "output_dir": str(output_dir.relative_to(ROOT)),
                "log_path": str((directory / "run.log").relative_to(ROOT)),
            }
            runs.append(spec)
            save(directory / "status.json", {"status": "PENDING"})
            for path in (config_path, sim_path, runtime_sumocfg):
                hashes[str(path.relative_to(ROOT))] = digest(path)
    core_paths = list((ROOT / "agent").glob("*.py"))
    for path in core_paths:
        hashes[str(path.relative_to(ROOT))] = digest(path)
    registration = {
        "created_before_runs": True,
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "episodes": 200,
        "max_parallel": 3,
        "hashes": hashes,
        "runs": runs,
    }
    save(OUT / "registration.json", registration)
    write_status(runs)
    validate(registration)
    return registration


def validate(registration: dict[str, object]) -> None:
    import yaml

    runs = registration["runs"]
    checks = {
        "six_runs": len(runs) == 6,
        "methods_exact": {item["method"] for item in runs} == set(METHODS),
        "seeds_exact": {item["seed"] for item in runs} == set(SEEDS),
        "unique_runs": len({item["run_name"] for item in runs}) == 6,
        "hashes_match": all((ROOT / path).exists() and digest(ROOT / path) == expected for path, expected in registration["hashes"].items()),
    }
    boundaries = []
    for spec in runs:
        config = yaml.safe_load((ROOT / spec["config"]).read_text())
        world = config["world"]
        trainer = config["trainer"]
        boundaries.append(
            trainer["episodes"] == 200
            and trainer["steps"] == 7200
            and trainer["test_steps"] == 7200
            and trainer["action_interval"] == 20
            and world["only_signal_control"] is True
            and world["disable_route_guidance"] is True
            and world["disable_reroute"] is True
            and world["disable_dynamic_assignment"] is True
            and world["behavior_state"]["enabled"] is False
            and world["behavior_reward"]["enabled"] is False
        )
    checks["all_boundaries"] = all(boundaries)
    result = {"passed": all(checks.values()), "checks": checks}
    save(OUT / "pre_run_check.json", result)
    if not result["passed"]:
        raise RuntimeError("Confirmation pre-run check failed")


def execute(spec: dict[str, object], hashes: dict[str, str]) -> dict[str, object]:
    name = str(spec["run_name"])
    directory = OUT / name
    current = json.loads((directory / "status.json").read_text())
    if current.get("status") == "COMPLETED":
        return json.loads((directory / "decision.json").read_text())
    started = time.time()
    try:
        if not all((ROOT / path).exists() and digest(ROOT / path) == expected for path, expected in hashes.items()):
            raise RuntimeError("Registered input/code drift")
        with (directory / "run.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--child", name],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, SUMO_HOME="/usr/share/sumo"),
            )
            save(directory / "status.json", {"status": "RUNNING", "pid": process.pid, "start_time": started})
            code = process.wait(timeout=43200)
        runtime = json.loads((directory / "runtime.json").read_text())
        common = runtime["common_evaluation"]
        native = runtime["native_evaluation"]
        checks = {
            "exit_ok": code == 0,
            "duration": runtime["world_steps"] == 200 * 7200 + 7200,
            "decision_samples": common["decisions"] == 360,
            "intersection_samples": common["intersection_samples"] == 5760,
            "finite": all(math.isfinite(float(common[key])) for key in ("queue", "delay")),
            "queue_matches_native": abs(float(common["queue"]) - float(native["queue"])) < 1e-5,
            "optimizer_updated": runtime["optimizer_steps"] > 0 and runtime["parameter_changed"],
            "phase_shape": runtime["action_counts"] == [4] * 16,
            "no_collisions": runtime["collisions_total"] == 0,
            "only_signal_control": runtime["only_signal_control_all"],
            "route_guidance_disabled": runtime["route_guidance_disabled_all"],
            "inputs_unchanged": all((ROOT / path).exists() and digest(ROOT / path) == expected for path, expected in hashes.items()),
        }
        result = {
            "run_name": name,
            "method": spec["method"],
            "seed": spec["seed"],
            "passed_engineering": all(checks.values()),
            "safety_eligible": all(checks.values()) and runtime["final_test_teleports"] == 0,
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
        save(directory / "status.json", {"status": "COMPLETED", "passed_engineering": result["passed_engineering"], "safety_eligible": result["safety_eligible"], "end_time": time.time()})
        return result
    except Exception as error:
        result = {"run_name": name, "method": spec["method"], "seed": spec["seed"], "error": repr(error), "seconds": time.time() - started}
        save(directory / "decision.json", result)
        save(directory / "status.json", {"status": "FAILED", "error": repr(error), "end_time": time.time()})
        return result


def write_status(runs: list[dict[str, object]]) -> None:
    fields = ["run_name", "method", "seed", "episodes", "status", "pid", "passed_engineering", "safety_eligible", "output_dir", "log_path"]
    temporary = OUT / "run_status.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for spec in runs:
            status = json.loads((OUT / str(spec["run_name"]) / "status.json").read_text())
            writer.writerow({
                **{key: spec[key] for key in ("run_name", "method", "seed", "episodes", "output_dir", "log_path")},
                "status": status.get("status"),
                "pid": status.get("pid", ""),
                "passed_engineering": status.get("passed_engineering", ""),
                "safety_eligible": status.get("safety_eligible", ""),
            })
    temporary.replace(OUT / "run_status.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=3)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return
    if not args.all or args.max_parallel not in (1, 2, 3):
        raise ValueError("Use --all and max parallel 1-3")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lock_path = OUT.parent / "shared_confirmation_v1.controller.lock"
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A Shared-PPO-LC confirmation controller is already active") from error
        if args.resume:
            registration_path = OUT / "registration.json"
            if not registration_path.exists():
                raise FileNotFoundError("Cannot resume without registration.json")
            registration = json.loads(registration_path.read_text())
        else:
            registration = prepare()
        validate(registration)
        runs = registration["runs"]
        statuses = {
            str(spec["run_name"]): json.loads((OUT / str(spec["run_name"]) / "status.json").read_text())
            for spec in runs
        }
        active = [name for name, status in statuses.items() if status.get("status") == "RUNNING"]
        failed = [name for name, status in statuses.items() if status.get("status") == "FAILED"]
        if active or failed:
            raise RuntimeError(f"Resume requires an explicit stale/failure audit: RUNNING={active}, FAILED={failed}")
        pending = [spec for spec in runs if statuses[str(spec["run_name"])].get("status") != "COMPLETED"]
        results: list[dict[str, object]] = [
            json.loads((OUT / str(spec["run_name"]) / "decision.json").read_text())
            for spec in runs
            if statuses[str(spec["run_name"])].get("status") == "COMPLETED"
        ]
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            futures = {pool.submit(execute, spec, registration["hashes"]): spec for spec in pending}
            for future in as_completed(futures):
                results.append(future.result())
                write_status(runs)
        decision = {
            "completed": sum("metrics" in item for item in results),
            "failed": sum("error" in item for item in results),
            "analysis_required": True,
            "results": sorted(results, key=lambda item: str(item["run_name"])),
        }
        save(OUT / "decision.json", decision)
        write_status(runs)
        print(json.dumps({"completed": decision["completed"], "failed": decision["failed"]}, indent=2))


if __name__ == "__main__":
    main()
