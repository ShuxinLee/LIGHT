"""Frozen paired 50-episode B24 PPO versus phase-behavior residual screen."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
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
OUT = ROOT / "outputs/behavior_signal_summary/b24_phase_behavior_residual/screen_v1"
PROTOCOL = ROOT / "experiments/b24-ppo-phase-behavior-residual/protocol_v1.md"
SEEDS = (1231, 1232, 1233)
METHODS = {
    "ppo": ("configs/tsc/ppo.yml", "ppo"),
    "pbr_ppo": ("configs/tsc/phase_behavior_residual_ppo.yml", "phase_behavior_residual_ppo"),
}


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_name(method: str, seed: int) -> str:
    return f"b24_{method}_screen_s{seed}"


def child(name: str) -> None:
    import scripts.run_b22_baseline_screen as base

    base.OUT = OUT
    base.PROTOCOL = PROTOCOL
    base.SEEDS = SEEDS
    base.METHODS = METHODS
    base.run_name = run_name
    base.child(name)


def write_status(runs: list[dict]) -> None:
    fields = ["run_name", "method", "seed", "episodes", "status", "pid",
              "passed_engineering", "output_dir", "log_path"]
    temporary = OUT / "run_status.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for spec in runs:
            status = json.loads((OUT / spec["run_name"] / "status.json").read_text())
            writer.writerow({
                "run_name": spec["run_name"],
                "method": spec["method"],
                "seed": spec["seed"],
                "episodes": spec["episodes"],
                "status": status.get("status"),
                "pid": status.get("pid", ""),
                "passed_engineering": status.get("passed_engineering", ""),
                "output_dir": spec["output_dir"],
                "log_path": spec["log_path"],
            })
    temporary.replace(OUT / "run_status.csv")


def prepare() -> dict:
    import yaml
    from utils.logger import load_config

    OUT.mkdir(parents=True, exist_ok=False)
    reference_path = ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg"
    reference = json.loads(reference_path.read_text())
    net_path = ROOT / reference["dir"] / reference["roadnetFile"]
    route_path = ROOT / reference["dir"] / reference["flowFile"]
    hashes = {
        str(path.relative_to(ROOT)): digest(path)
        for path in (reference_path, net_path, route_path, PROTOCOL)
    }
    runs = []
    for method, (source, source_name) in METHODS.items():
        hashes[source] = digest(ROOT / source)
        for seed in SEEDS:
            name = run_name(method, seed)
            directory = OUT / name
            directory.mkdir()
            config_path = ROOT / "configs/tsc" / f"{name}.yml"
            sim_path = ROOT / "configs/sim" / f"{name}.cfg"
            if config_path.exists() or sim_path.exists():
                raise FileExistsError(f"Preserving generated B24 screen config {name}")
            config, _ = load_config(source)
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
                device="cuda",
                use_gpu=True,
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
                yellow_length=3,
            )
            config["logger"].update(save_rate=50)
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))

            xml = ET.Element("configuration")
            inputs = ET.SubElement(xml, "input")
            ET.SubElement(inputs, "net-file", value=str(net_path.resolve()))
            ET.SubElement(inputs, "route-files", value=str(route_path.resolve()))
            random_number = ET.SubElement(xml, "random_number")
            ET.SubElement(random_number, "seed", value=str(seed))
            timing = ET.SubElement(xml, "time")
            ET.SubElement(timing, "step-length", value="0.5")
            processing = ET.SubElement(xml, "processing")
            ET.SubElement(processing, "scale", value="1")
            runtime_config = directory / "runtime.sumocfg"
            ET.ElementTree(xml).write(runtime_config)
            sim_path.write_text(json.dumps({
                **reference,
                "name": name,
                "seed": seed,
                "demand_scale": 1.0,
                "combined_file": str(runtime_config.resolve()),
            }, indent=2))
            output_dir = ROOT / "data/output_data/tsc" / f"sumo_{name}" / name / f"seed{seed}"
            runs.append({
                "run_name": name,
                "method": method,
                "seed": seed,
                "episodes": 50,
                "config": str(config_path.relative_to(ROOT)),
                "sim_config": str(sim_path.relative_to(ROOT)),
                "output_dir": str(output_dir.relative_to(ROOT)),
                "log_path": str((directory / "run.log").relative_to(ROOT)),
            })
            save(directory / "status.json", {"status": "PENDING"})
            for path in (config_path, sim_path, runtime_config):
                hashes[str(path.relative_to(ROOT))] = digest(path)

    for path in (
        Path(__file__),
        ROOT / "scripts/run_b22_baseline_screen.py",
        ROOT / "scripts/analyze_b24_phase_behavior_screen.py",
        ROOT / "agent/phase_behavior_residual_ppo.py",
        ROOT / "agent/shared_phase_behavior_residual_ppo.py",
        ROOT / "utils/behavior/phase_vtype_provider.py",
        ROOT / "trainer/tsc_trainer.py",
        ROOT / "world/world_sumo.py",
        ROOT / "common/read_only_metrics.py",
    ):
        hashes[str(path.relative_to(ROOT))] = digest(path)
    registration = {
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "created_before_runs": True,
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "max_parallel": 6,
        "hashes": hashes,
        "runs": runs,
    }
    save(OUT / "registration.json", registration)
    write_status(runs)
    return registration


def validate(registration: dict) -> dict:
    import yaml

    runs = registration["runs"]
    checks = {
        "run_count_6": len(runs) == 6,
        "methods_exact": {run["method"] for run in runs} == set(METHODS),
        "seeds_exact": {run["seed"] for run in runs} == set(SEEDS),
        "three_runs_per_method": all(sum(run["method"] == method for run in runs) == 3 for method in METHODS),
        "unique_runs": len({run["run_name"] for run in runs}) == 6,
        "unique_outputs": len({run["output_dir"] for run in runs}) == 6,
        "unique_logs": len({run["log_path"] for run in runs}) == 6,
        "hashes_match": all((ROOT / path).exists() and digest(ROOT / path) == expected for path, expected in registration["hashes"].items()),
    }
    boundaries = []
    for spec in runs:
        config = yaml.safe_load((ROOT / spec["config"]).read_text())
        world, trainer = config["world"], config["trainer"]
        boundaries.append(
            trainer["episodes"] == 50
            and trainer["steps"] == 7200
            and trainer["test_steps"] == 7200
            and trainer["action_interval"] == 20
            and world["only_signal_control"] is True
            and world["disable_route_guidance"] is True
            and world["disable_reroute"] is True
            and world["disable_dynamic_assignment"] is True
            and world["behavior_reward"]["enabled"] is False
        )
    checks["boundaries"] = all(boundaries)
    result = {"passed": all(checks.values()), "checks": checks}
    save(OUT / "pre_run_check.json", result)
    if not result["passed"]:
        raise RuntimeError("B24 pre-run check failed")
    return result


def execute(spec: dict, hashes: dict[str, str]) -> dict:
    name = spec["run_name"]
    directory = OUT / name
    status = json.loads((directory / "status.json").read_text())
    if status["status"] == "COMPLETED":
        return json.loads((directory / "decision.json").read_text())
    started = time.time()
    try:
        if not all(digest(ROOT / path) == expected for path, expected in hashes.items()):
            raise RuntimeError("Registered B24 screen input/code drift")
        with (directory / "run.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--child", name],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, SUMO_HOME="/usr/share/sumo"),
            )
            save(directory / "status.json", {"status": "RUNNING", "pid": process.pid, "start_time": started})
            code = process.wait(timeout=28800)
        runtime = json.loads((directory / "runtime.json").read_text())
        common, native = runtime["common_evaluation"], runtime["native_evaluation"]
        checks = {
            "exit_ok": code == 0,
            "duration": runtime["world_steps"] == 50 * 7200 + 7200,
            "decision_samples": common["decisions"] == 360,
            "intersection_samples": common["intersection_samples"] == 5760,
            "finite": all(math.isfinite(float(common[key])) for key in ("queue", "delay")),
            "queue_matches_native": abs(float(common["queue"]) - float(native["queue"])) < 1e-5,
            "delay_matches_native": abs(float(common["delay"]) - float(native["delay"])) < 1e-5,
            "optimizer_updated": runtime["optimizer_steps"] > 0 and runtime["parameter_changed"],
            "phase_shape": runtime["action_counts"] == [4] * 16,
            "no_collisions": runtime["collisions_total"] == 0,
            "only_signal_control": runtime["only_signal_control_all"],
            "route_guidance_disabled": runtime["route_guidance_disabled_all"],
            "inputs_unchanged": all(digest(ROOT / path) == expected for path, expected in hashes.items()),
        }
        result = {
            "run_name": name,
            "method": spec["method"],
            "seed": spec["seed"],
            "passed_engineering": all(checks.values()),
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
        save(directory / "status.json", {"status": "COMPLETED", "passed_engineering": result["passed_engineering"], "end_time": time.time()})
        return result
    except Exception as error:
        failure = {"run_name": name, "method": spec["method"], "seed": spec["seed"], "error": repr(error), "seconds": time.time() - started}
        save(directory / "decision.json", failure)
        save(directory / "status.json", {"status": "FAILED", "error": repr(error), "end_time": time.time()})
        return failure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return
    if not 1 <= args.max_parallel <= 6:
        raise ValueError("B24 permits one to six workers")
    import fcntl
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with (OUT.parent / "screen_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            registration = json.loads((OUT / "registration.json").read_text())
            states = [json.loads((OUT / run["run_name"] / "status.json").read_text())["status"] for run in registration["runs"]]
            if any(state not in {"PENDING", "COMPLETED"} for state in states):
                raise RuntimeError("Audit FAILED/RUNNING B24 entries before resume")
        else:
            registration = prepare()
        validate(registration)
        if args.prepare_only:
            print(json.dumps({"prepared": len(registration["runs"]), "output": str(OUT)}, indent=2))
            return
        if not args.all:
            raise ValueError("Use --all for the frozen complete B24 screen")
        results = []
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            futures = {pool.submit(execute, spec, registration["hashes"]): spec for spec in registration["runs"]}
            for future in as_completed(futures):
                results.append(future.result())
                write_status(registration["runs"])
        decision = {
            "completed": sum("metrics" in result for result in results),
            "failed": sum("error" in result for result in results),
            "ranking_requires_frozen_analysis": True,
            "results": sorted(results, key=lambda result: result["run_name"]),
        }
        save(OUT / "decision.json", decision)
        write_status(registration["runs"])
        print(json.dumps({key: decision[key] for key in ("completed", "failed")}, indent=2))


if __name__ == "__main__":
    main()
