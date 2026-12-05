#!/usr/bin/env python3
"""Frozen, bounded network-control pilot; no policy training or route changes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SETTINGS = ROOT / "experiments/h26-service-parameter-applicability/settings_v1.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def stamp() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def settings() -> dict[str, Any]:
    return json.loads(SETTINGS.read_text(encoding="utf-8"))


def out(stage: str) -> Path:
    return ROOT / settings()["output_root"] / f"{stage}_v1"


def name(stage: str, method: str, seed: int) -> str:
    return f"h26_{stage}_{method}_s{seed}"


def assert_hashes(registration: dict[str, Any]) -> None:
    failures = [p for p, expected in registration["hashes"].items() if digest(ROOT / p) != expected]
    if failures:
        raise RuntimeError(f"frozen input/code drift: {failures}")


def prepare(stage: str) -> dict[str, Any]:
    cfg = settings()
    directory = out(stage)
    if directory.exists():
        raise FileExistsError(f"existing H26 artifacts preserved: {directory}")
    if stage == "collection":
        smoke = json.loads((out("smoke") / "decision.json").read_text(encoding="utf-8"))
        if not smoke["passed"]:
            raise RuntimeError("engineering smoke must pass before screen")
        assert_hashes(json.loads((out("smoke") / "registration.json").read_text(encoding="utf-8")))
    seeds = [cfg["smoke_seed"]] if stage == "smoke" else cfg["collection_seeds"]
    methods = ["neutral_nmpc"]
    seconds = cfg[f"{stage}_seconds"]
    directory.mkdir(parents=True)
    fixed_paths = [SETTINGS, ROOT / cfg["protocol"], ROOT / cfg["network"], ROOT / cfg["route"],
        ROOT / cfg["reference_config"], ROOT / cfg["reference_sim"],
        ROOT / "utils/traffic/phase_pressure.py",
        ROOT / "utils/traffic/network_predictive_control_recovery1.py", Path(__file__),
        ROOT / "utils/traffic/prefix_behavior_network_control.py",
        ROOT / "utils/traffic/prefix_prediction_diagnostics.py",
        ROOT / "utils/traffic/service_parameter_validation.py",
        ROOT / "scripts/run_h22_high_res_service_trace.py",
        ROOT / "tests/test_h26_service_parameter_validation.py",
        ROOT / "scripts/analyze_h26_service_parameters.py",
        ROOT / "scripts/audit_h26_service_parameters_independent.py",
        ROOT / "tests/test_h25_prefix_behavior_control.py",
        ROOT / "tests/test_h25_prediction_gate.py",
        ROOT / "scripts/analyze_h25_prefix_prediction.py",
        ROOT / "scripts/audit_h25_prefix_prediction_independent.py",
        ROOT / "tests/test_h24_network_predictive_control_recovery1.py", ROOT / "agent/maxpressure.py",
        ROOT / "agent/ppo.py", ROOT / "generator/custom_reward.py", ROOT / "generator/lane_vehicle.py",
        ROOT / "common/read_only_metrics.py", ROOT / "world/world_sumo.py", ROOT / "trainer/tsc_trainer.py"]
    frozen = {p.relative_to(ROOT).as_posix(): digest(p) for p in fixed_paths}
    reference = json.loads((ROOT / cfg["reference_sim"]).read_text(encoding="utf-8"))
    template = yaml.safe_load((ROOT / cfg["reference_config"]).read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        for method in methods:
            alias = name(stage, method, seed)
            run_dir = directory / alias
            run_dir.mkdir()
            tsc_path, sim_path = ROOT / f"configs/tsc/{alias}.yml", ROOT / f"configs/sim/{alias}.cfg"
            if tsc_path.exists() or sim_path.exists():
                raise FileExistsError(f"existing configuration preserved: {alias}")
            config = json.loads(json.dumps(template))
            config["world"].update(seed=seed, interval=cfg["step_seconds"], freeze_sim_config=True,
                only_signal_control=True, disable_route_guidance=True, disable_reroute=True,
                disable_dynamic_assignment=True, disable_emv_injection=True, disable_emv_preemption=True,
                emv_preemption="none", strict_signal_transition=True,
                strict_yellow_duration_seconds=cfg["yellow_seconds"], safety_diagnostics_enabled=True,
                behavior_data={"enabled": False}, behavior_state={"enabled": False}, behavior_reward={"enabled": False})
            config["model"].update(name=alias, train_model=False, test_model=True, load_model=False,
                behavior_gate=False, behavior_graph=False, behavior_confidence=False,
                use_behavior_gate=False, use_behavior_graph=False, use_behavior_confidence=False, stay_bonus=0.0)
            config["trainer"].update(episodes=1, steps=int(seconds / cfg["step_seconds"]),
                test_steps=int(seconds / cfg["step_seconds"]), action_interval=cfg["action_ticks"], test_when_train=False)
            tsc_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            xml = ET.Element("configuration")
            inputs = ET.SubElement(xml, "input")
            ET.SubElement(inputs, "net-file", value=str((ROOT / cfg["network"]).resolve()))
            ET.SubElement(inputs, "route-files", value=str((ROOT / cfg["route"]).resolve()))
            for parent, tag, value in [("random_number", "seed", seed), ("time", "step-length", cfg["step_seconds"]),
                                       ("processing", "scale", 1.0)]:
                ET.SubElement(ET.SubElement(xml, parent), tag, value=str(value))
            runtime = run_dir / "runtime.sumocfg"
            ET.ElementTree(xml).write(runtime, encoding="utf-8", xml_declaration=True)
            sim = dict(reference, name=alias, seed=seed, interval=cfg["step_seconds"], scale=1.0, demand_scale=1.0,
                combined_file=str(runtime.resolve()),
                roadnetFile=Path(cfg["network"]).relative_to("data").as_posix(),
                flowFile=Path(cfg["route"]).relative_to("data").as_posix())
            sim_path.write_text(json.dumps(sim, indent=2), encoding="utf-8")
            for path in (tsc_path, sim_path, runtime):
                frozen[path.relative_to(ROOT).as_posix()] = digest(path)
            spec = {"run_name": alias, "method": method, "seed": seed, "stage": stage,
                "seconds": seconds, "config": tsc_path.relative_to(ROOT).as_posix(),
                "output_dir": run_dir.relative_to(ROOT).as_posix(),
                "log_path": (run_dir / "run.log").relative_to(ROOT).as_posix()}
            runs.append(spec)
            save(run_dir / "status.json", {"status": "PENDING", "run_name": alias})
    for field in ("run_name", "config", "output_dir", "log_path"):
        if len({r[field] for r in runs}) != len(runs):
            raise RuntimeError(f"duplicate {field}")
    registration = {"experiment": "H26_SERVICE_PARAMETER_APPLICABILITY_V1", "stage": stage,
        "created_utc": stamp(), "hypothesis": "current-environment service parameters add heldout predictive value over pooled calibration",
        "runs": runs, "hashes": frozen, "max_parallel": cfg["max_parallel"], "policy_updates_authorized": False}
    save(directory / "registration.json", registration)
    write_status(stage, registration)
    return registration


def write_status(stage: str, registration: dict[str, Any]) -> None:
    destination = out(stage) / "run_status.csv"
    temp = destination.with_suffix(".tmp")
    fields = ["run_name", "method", "seed", "stage", "seconds", "status", "pid", "start_time", "end_time", "config", "output_dir", "log_path", "notes"]
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for spec in registration["runs"]:
            status = json.loads((ROOT / spec["output_dir"] / "status.json").read_text(encoding="utf-8"))
            writer.writerow({field: status.get(field, spec.get(field, "")) for field in fields})
    temp.replace(destination)


def child(stage: str, alias: str) -> None:
    import numpy as np
    import torch
    from agent.ppo import PPOAgent
    from common.read_only_metrics import CommonMetricAccumulator, snapshot as common_snapshot
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from utils.traffic.network_predictive_control_recovery1 import LiveNetworkModel, NetworkPlanner, PlannerSettings, projected_reward_cost
    from utils.traffic.prefix_behavior_network_control import PrefixLiveModel, PrefixPlanner
    from utils.traffic.service_parameter_validation import ParameterDiagnostics
    from world.world_sumo import World

    cfg = settings()
    registration = json.loads((out(stage) / "registration.json").read_text(encoding="utf-8"))
    assert_hashes(registration)
    spec = next(r for r in registration["runs"] if r["run_name"] == alias)
    destination = ROOT / spec["output_dir"]
    method = spec["method"]
    diagnostic: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    worlds: list[Any] = []
    memo: dict[str, Any] = {}
    result: dict[str, Any] = {"optimizer_steps": 0, "world_steps": 0, "collisions": 0,
        "teleports": 0, "phase_errors": 0, "reward_algebra_max_error": 0.0, "route_mismatches": 0}
    metric: list[CommonMetricAccumulator] = []
    static_xml = ET.parse(ROOT / cfg["route"])
    static_routes = {str(v.attrib["id"]): str(v.find("route").attrib["edges"]).split()
                     for v in static_xml.getroot().findall("vehicle")}
    if not static_routes:
        raise RuntimeError("this protocol requires explicit existing vehicles/routes")
    initial_state_hash: list[str] = []
    departures: list[tuple[float, str]] = []

    def forbid_update(*args: Any, **kwargs: Any) -> None:
        result["optimizer_steps"] += 1
        raise RuntimeError("H26 policy updates are prohibited")

    torch.optim.Adam.step = forbid_update
    torch.optim.RMSprop.step = forbid_update

    class ControlShell(PPOAgent):
        def load_model(self, e: int = -1) -> None:
            return None

        def train(self) -> None:
            forbid_update()

        def get_action(self, ob: Any, phase: Any, test: bool = True) -> Any:
            world = self.world
            now = float(world.eng.simulation.getTime())
            if memo.get("time") != now:
                if "model" not in memo:
                    memo["model"] = PrefixLiveModel(world, PlannerSettings(**cfg["planner"]))
                    memo["monitor"] = ParameterDiagnostics(memo["model"], destination)
                    planner_class = PrefixPlanner if method == "prefix_behavior_nmpc" else NetworkPlanner
                    memo["planner"] = planner_class(memo["model"].topology, memo["model"].settings)
                live = memo["model"]
                observed = live.snapshot(method == "prefix_behavior_nmpc")
                start = time.monotonic()
                action, info = memo["planner"].plan(observed)
                memo.update(time=now, actions=action)
                shadow = live.snapshot(True)
                for field in ("queue", "occupancy", "arrivals", "turn_share"):
                    if not np.array_equal(getattr(observed, field), getattr(shadow, field)):
                        raise RuntimeError("paired shadow sensing changed physical snapshot")
                memo["monitor"].forecast(now, shadow, action)
                algebra = projected_reward_cost(live.topology, observed, observed.queue, observed.occupancy)
                actual = -sum(float(CustomRewardGenerator(world, inter, "scheme_a").generate()[0]) for inter in world.intersections)
                result["reward_algebra_max_error"] = max(result["reward_algebra_max_error"], abs(algebra - actual))
                diagnostic.append({"time": now, "inference_seconds": time.monotonic() - start,
                    **dict(info), **dict(observed.diagnostics), "reward_algebra_error": abs(algebra - actual)})
            self.action = int(memo["actions"][self.rank])
            return np.array([self.action])

    Registry.mapping["model_mapping"][alias] = ControlShell
    original_step = World.step

    def observe(world: Any, action: Any = None) -> Any:
        if not worlds:
            worlds.append(world)
            metric.append(CommonMetricAccumulator(world))
            result["intersections"] = len(world.intersections)
            result["action_counts"] = [len(inter.phases) for inter in world.intersections]
            world_settings = Registry.mapping["world_mapping"]["setting"].param
            result["boundaries"] = {"only_signal_control": bool(world.only_signal_control),
                "disable_route_guidance": bool(world.disable_route_guidance),
                "disable_reroute": bool(world_settings.get("disable_reroute")),
                "disable_dynamic_assignment": bool(world_settings.get("disable_dynamic_assignment")),
                "behavior_reward_disabled": not world.is_behavior_reward_enabled()}
            initial_state_hash.append(hashlib.sha256(json.dumps({"phases": [inter.get_current_phase() for inter in world.intersections],
                "vehicles": list(world.eng.vehicle.getIDList()), "time": float(world.eng.simulation.getTime())}, sort_keys=True).encode()).hexdigest())
        flattened = np.asarray(action).reshape(-1)
        if len(flattened) != cfg["expected_intersections"] or any(int(a) not in inter.phases for a, inter in zip(flattened, world.intersections)):
            result["phase_errors"] += 1
            raise RuntimeError("invalid joint phase action")
        monitor = memo["monitor"]
        monitor.before_step()
        after = original_step(world, action)
        monitor.after_step()
        result["world_steps"] += 1
        now = float(world.eng.simulation.getTime())
        result["collisions"] += len(world.eng.simulation.getCollidingVehiclesIDList())
        result["teleports"] += len(world.eng.simulation.getStartingTeleportIDList())
        for vehicle in world.eng.simulation.getDepartedIDList():
            expected = static_routes.get(str(vehicle))
            actual = list(world.eng.vehicle.getRoute(vehicle))
            if expected != actual:
                result["route_mismatches"] += 1
            departures.append((now, str(vehicle)))
        if result["world_steps"] % cfg["action_ticks"] == 0:
            metric[0].update()
            common = common_snapshot(world)
            physical_queue = float(monitor.physical_queue().sum()) / len(world.intersections)
            decision_rows.append({"time": now, "physical_queue": physical_queue,
                "queue": sum(v["queue"] for v in common.values()) / len(common),
                "delay": sum(v["delay"] for v in common.values()) / len(common),
                "joint_action": json.dumps(flattened.astype(int).tolist()),
                "collisions_cumulative": result["collisions"], "teleports_cumulative": result["teleports"]})
        return after

    World.step = observe
    sys.argv = ["run.py", "-t", "tsc", "-a", alias, "-w", "sumo", "-n", alias,
        "-d", "onfly", "--interface", "libsumo", "--seed", str(spec["seed"]), "--prefix", "v1", "--ngpu", "0", "--debug", "false"]
    try:
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        result.update(common=metric[0].result(), initial_state_hash=initial_state_hash[0],
            requested_route_file_sha256=digest(ROOT / cfg["route"]), departure_records=departures)
        result["travel_time"] = float(worlds[0].get_average_travel_time())
        result["throughput"] = int(worlds[0].get_cur_throughput())
        result["physical_queue"] = float(np.mean([row["physical_queue"] for row in decision_rows]))
    finally:
        if "monitor" in memo:
            result.update(memo["monitor"].close(destination))
        result.update(method=method, seed=spec["seed"], end_time=stamp())
        save(destination / "runtime.json", result)
        with (destination / "decisions.csv").open("w", encoding="utf-8", newline="") as handle:
            fields = ["time", "physical_queue", "queue", "delay", "joint_action", "collisions_cumulative", "teleports_cumulative"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(decision_rows)
        with (destination / "planner_diagnostics.jsonl").open("w", encoding="utf-8") as handle:
            for row in diagnostic:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        World.step = original_step
        if worlds:
            try:
                worlds[0].eng.close()
            except Exception:
                pass


def execute(stage: str, spec: dict[str, Any], registration: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    directory = ROOT / spec["output_dir"]
    with (directory / "claim.lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        if old["status"] == "COMPLETED":
            return json.loads((directory / "execution.json").read_text(encoding="utf-8"))
        if old["status"] != "PENDING":
            raise RuntimeError(f"explicit stale/failed audit required; not reclaiming {spec['run_name']}")
        started = time.monotonic()
        try:
            assert_hashes(registration)
            with (ROOT / spec["log_path"]).open("x", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "--stage", stage, "--child", spec["run_name"]],
                    stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, SUMO_HOME="/usr/share/sumo", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
                save(directory / "status.json", {"status": "RUNNING", "pid": process.pid, "start_time": stamp()})
                try:
                    code = process.wait(timeout=settings()["wall_timeout_seconds"])
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
            runtime = json.loads((directory / "runtime.json").read_text(encoding="utf-8")) if (directory / "runtime.json").exists() else {}
            log_text = (ROOT / spec["log_path"]).read_text(encoding="utf-8", errors="replace")
            harm = bool(re.search(r"Traceback \(most recent|TypeError:|\bKilled\b|CUDA.*(?:out of memory|error)|phase index error|observation shape error", log_text, re.I))
            checks = {"exit_ok": code == 0, "no_harmful_exception": not harm,
                "physical_duration": runtime.get("world_steps") == int(spec["seconds"] / settings()["step_seconds"]),
                "full_network": runtime.get("intersections") == settings()["expected_intersections"],
                "existing_actions": runtime.get("action_counts") == [4] * 16 and runtime.get("phase_errors") == 0,
                "no_updates": runtime.get("optimizer_steps") == 0,
                "signal_only": bool(runtime.get("boundaries")) and all(runtime.get("boundaries", {}).values()),
                "routes_unchanged": runtime.get("route_mismatches") == 0,
                "reward_unchanged": runtime.get("reward_algebra_max_error", math.inf) < 1e-4,
                "final_metrics": "Final Travel Time is" in log_text,
                "finite_common_metrics": all(math.isfinite(runtime.get("common", {}).get(k, math.nan)) for k in ("queue", "delay")),
                "finite_physical_queue": math.isfinite(runtime.get("physical_queue", math.nan)),
                "physical_count_agreement": runtime.get("halting_count_max_difference") == 0,
                "neutral_limit": runtime.get("neutral_limit_max_error", math.inf) < 1e-8,
                "style_mass": runtime.get("style_mass_max_error", math.inf) < 1e-8,
                "service_ticks": runtime.get("service_trace", {}).get("ticks") == int(spec["seconds"] / settings()["step_seconds"]),
                "no_direct_green_violation": runtime.get("service_trace", {}).get("direct_green_to_different_green_violations") == 0,
                "raw_trace_resolution": runtime.get("service_trace", {}).get("step_length") == 0.5,
                "forecast_completeness": runtime.get("forecast_intervals") == spec["seconds"] / settings()["planner"]["interval_seconds"]
                    and not runtime.get("pending_forecast", True)}
            assert_hashes(registration)
            execution = {"run_name": spec["run_name"], "passed": all(checks.values()), "checks": checks,
                "wall_seconds": time.monotonic() - started, "exit_code": code}
            save(directory / "execution.json", execution)
            running_status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
            save(directory / "status.json", {**running_status, "status": "COMPLETED" if all(checks.values()) else "FAILED", "pid": "",
                "end_time": stamp(), "notes": json.dumps(checks)})
            return execution
        except Exception as error:
            execution = {"run_name": spec["run_name"], "passed": False, "error": repr(error), "wall_seconds": time.monotonic() - started}
            save(directory / "execution.json", execution)
            running_status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
            save(directory / "status.json", {**running_status, "status": "FAILED", "pid": "", "end_time": stamp(), "notes": repr(error)})
            return execution


def audit(stage: str, registration: dict[str, Any]) -> dict[str, Any]:
    executions = [json.loads((ROOT / r["output_dir"] / "execution.json").read_text(encoding="utf-8")) for r in registration["runs"]]
    runtimes = {r["run_name"]: json.loads((ROOT / r["output_dir"] / "runtime.json").read_text(encoding="utf-8"))
                if (ROOT / r["output_dir"] / "runtime.json").exists() else {} for r in registration["runs"]}
    checks: dict[str, bool] = {"all_executions_pass": all(v["passed"] for v in executions)}
    for spec in registration["runs"]:
        record = runtimes[spec["run_name"]]
        raw_path = ROOT / spec["output_dir"] / "decisions.csv"
        with raw_path.open(encoding="utf-8") if raw_path.exists() else open(os.devnull) as handle:
            rows = list(csv.DictReader(handle))
        expected = spec["seconds"] / (settings()["step_seconds"] * settings()["action_ticks"])
        checks[spec["run_name"] + "_raw_sample_count"] = len(rows) == expected
        for field in ("queue", "delay"):
            recomputed = sum(float(r[field]) for r in rows) / max(1, len(rows))
            checks[spec["run_name"] + "_" + field + "_arithmetic"] = abs(recomputed - record.get("common", {}).get(field, math.inf)) < 1e-7
        recomputed_physical = sum(float(r["physical_queue"]) for r in rows) / max(1, len(rows))
        checks[spec["run_name"] + "_physical_queue_arithmetic"] = abs(recomputed_physical - record.get("physical_queue", math.inf)) < 1e-7
        baseline = runtimes[name(stage, "neutral_nmpc", spec["seed"])]
        departed = record.get("service_trace", {}).get("departed_ids", 0)
        checks[spec["run_name"] + "_safety"] = record.get("collisions", -1) == 0 and departed > 0 and record.get("teleports", math.inf) / departed < .01
        checks[spec["run_name"] + "_initial_state_pair"] = record.get("initial_state_hash") == baseline.get("initial_state_hash")
    assert_hashes(registration)
    passed = all(checks.values())
    decision = {"stage": stage, "passed": passed, "checks": checks,
        "prediction_authorized": passed if stage == "smoke" else False, "screen_authorized": False,
        "formal_validation_authorized": False, "policy_training_authorized": False,
        "dual_ten_percent_established": False}
    save(out(stage) / "decision.json", decision)
    return decision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "collection"), required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--child")
    parser.add_argument("--max-parallel", type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.stage, args.child)
        return
    if not 1 <= args.max_parallel <= settings()["max_parallel"]:
        parser.error("registered maximum is two workers")
    import fcntl
    parent = out(args.stage).parent
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out(args.stage) / "registration.json"
        registration = json.loads(path.read_text(encoding="utf-8")) if args.resume else prepare(args.stage)
        assert_hashes(registration)
        if args.prepare:
            print(json.dumps({"prepared": len(registration["runs"]), "stage": args.stage}))
            return
        if not args.all:
            parser.error("choose --prepare or --all")
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            futures = [pool.submit(execute, args.stage, spec, registration) for spec in registration["runs"]]
            for future in futures:
                print(json.dumps(future.result()), flush=True)
                write_status(args.stage, registration)
        print(json.dumps(audit(args.stage, registration)), flush=True)


if __name__ == "__main__":
    main()



