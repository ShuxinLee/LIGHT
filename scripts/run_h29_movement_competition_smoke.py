"""H29B isolated paired real-update engineering smoke, never long training."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SETTINGS = ROOT / "experiments/h29-movement-competitive-ddqn/intended_movement_smoke_settings_v1.json"
PROTOCOL = ROOT / "experiments/h29-movement-competitive-ddqn/protocol_intended_movement_smoke_v1.md"


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def assert_hashes(registration: dict[str, Any]) -> None:
    for path, expected in registration["hashes"].items():
        if digest(ROOT / path) != expected:
            raise RuntimeError(f"frozen file changed: {path}")
    for path, expected in registration["library_hashes"].items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f"frozen library changed: {path}")


def prepare() -> dict[str, Any]:
    import inspect
    import pfrl
    import yaml
    cfg = json.loads(SETTINGS.read_text(encoding="utf-8"))
    output = ROOT / cfg["output_root"]
    if (output / "registration.json").exists():
        raise RuntimeError("registration exists; use --resume, never overwrite")
    reference = yaml.safe_load((ROOT / cfg["reference_config"]).read_text(encoding="utf-8"))
    flags = dict(reference["world"])
    flags.update(only_signal_control=True, disable_route_guidance=True, disable_reroute=True,
                 disable_dynamic_assignment=True, disable_emv_injection=True,
                 disable_emv_preemption=True, strict_signal_transition=True,
                 strict_yellow_duration_seconds=cfg["yellow_seconds"], safety_diagnostics_enabled=True,
                 behavior_data={"enabled": False}, behavior_state={"enabled": False},
                 behavior_reward={"enabled": False}, emv_preemption="none")
    runs = []
    for arm in cfg["arms"]:
        name = f"h29c_intent_{arm}_s{cfg['seed']}"
        directory = output / name
        if directory.exists():
            raise RuntimeError(f"partial output exists; inspect before recovery: {directory}")
        directory.mkdir(parents=True)
        tree = ET.Element("configuration")
        inputs = ET.SubElement(tree, "input")
        ET.SubElement(inputs, "net-file", value=str(ROOT / cfg["network_file"]))
        ET.SubElement(inputs, "route-files", value=str(ROOT / cfg["route_file"]))
        ET.SubElement(ET.SubElement(tree, "time"), "step-length", value=str(cfg["step_seconds"]))
        ET.SubElement(ET.SubElement(tree, "random_number"), "seed", value=str(cfg["seed"]))
        ET.SubElement(ET.SubElement(tree, "processing"), "scale", value="1.0")
        ET.ElementTree(tree).write(directory / "runtime.sumocfg", encoding="utf-8", xml_declaration=True)
        sim = json.loads((ROOT / cfg["reference_sim"]).read_text(encoding="utf-8"))
        sim.update(name=name, seed=cfg["seed"], interval=cfg["step_seconds"], scale=1.0,
                   demand_scale=1.0, dir=str(ROOT / "data"),
                   combined_file=str(directory / "runtime.sumocfg"))
        save(directory / "sim.json", sim)
        save(directory / "world_flags.json", flags)
        runs.append({"run_name": name, "arm": arm, "seed": cfg["seed"],
                     "output_dir": str(directory.relative_to(ROOT)),
                     "log_path": str((directory / "run.log").relative_to(ROOT))})
        save(directory / "status.json", {"status": "PENDING", "pid": None})
    for field in ("run_name", "output_dir", "log_path"):
        if len({run[field] for run in runs}) != len(runs):
            raise RuntimeError(f"duplicate {field}")
    sources = [SETTINGS, PROTOCOL, Path(__file__),
               ROOT / "experiments/h29-movement-competitive-ddqn/protocol_runtime_smoke_v1.md",
               ROOT / "experiments/h29-movement-competitive-ddqn/runtime_smoke_settings_v1.json",
               ROOT / "utils/traffic/movement_competition_features.py",
               ROOT / "utils/traffic/movement_competition_learner.py",
               ROOT / "utils/traffic/movement_competition_q.py",
               ROOT / "utils/traffic/phase_pressure.py",
               ROOT / "scripts/audit_h29_runtime_smoke.py",
               ROOT / "tests/test_h29_runtime_integration.py",
               ROOT / "world/world_sumo.py", ROOT / "generator/custom_reward.py",
               ROOT / "generator/lane_vehicle.py", ROOT / cfg["network_file"],
               ROOT / cfg["route_file"], ROOT / cfg["reference_config"], ROOT / cfg["reference_sim"]]
    for run in runs:
        sources += [ROOT / run["output_dir"] / file
                    for file in ("runtime.sumocfg", "sim.json", "world_flags.json")]
    libraries = [Path(inspect.getfile(pfrl.agents.DoubleDQN)),
                 Path(inspect.getfile(pfrl.agents.DQN))]
    registration = {"registered_utc": stamp(), "settings": cfg, "runs": runs,
                    "hashes": {str(p.relative_to(ROOT)): digest(p) for p in sources},
                    "library_hashes": {str(p): digest(p) for p in libraries},
                    "screen_authorized": False, "formal_authorized": False}
    save(output / "registration.json", registration)
    return registration


def weight_hash(model: Any) -> str:
    result = hashlib.sha256()
    for name, parameter in sorted(model.state_dict().items()):
        result.update(name.encode())
        result.update(parameter.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def child(registration: dict[str, Any], name: str) -> None:
    import numpy as np
    import torch
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from utils.traffic.movement_competition_features import (
        common_reward_from_native, runtime_layout_audit, snapshot_node)
    from utils.traffic.movement_competition_learner import batch_movements, build_learner
    from utils.traffic.movement_competition_q import build_movement_layout
    from world.world_sumo import World

    assert_hashes(registration)
    cfg = registration["settings"]
    spec = next(run for run in registration["runs"] if run["run_name"] == name)
    directory = ROOT / spec["output_dir"]
    random.seed(spec["seed"])
    np.random.seed(spec["seed"])
    torch.manual_seed(spec["seed"])
    torch.set_num_threads(1)
    flags = json.loads((directory / "world_flags.json").read_text(encoding="utf-8"))
    Registry.mapping["world_mapping"]["yaml_setting"] = SimpleNamespace(param=flags)
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(directory))
    world = World(str(directory / "sim.json"), interface="libsumo")
    learner = build_learner(spec["arm"] == "bh_apc_ddqn", cfg["learner"])
    initial_hash = weight_hash(learner.model)
    initial_behavior = learner.model.core.movement_encoder[0].weight[:, 10:].detach().clone()
    result: dict[str, Any] = {"run_name": name, "initial_weight_hash": initial_hash,
                              "parameter_count": sum(p.numel() for p in learner.model.parameters()),
                              "phase_errors": 0, "collisions": 0, "teleports": 0,
                              "route_mismatches": 0, "type_mismatches": 0,
                              "short_yellow": 0, "direct_green_change": 0,
                              "halting_count_max_difference": 0, "reward_algebra_max_error": 0.0,
                              "boundaries": {"only_signal_control": world.only_signal_control,
                                             "disable_guidance": world.disable_route_guidance,
                                             "emv_disabled": not world.ev_enable,
                                             "preemption_disabled": world.emv_preemption is None,
                                             "behavior_reward_disabled": not world.is_behavior_reward_enabled(),
                                             "disable_reroute": flags["disable_reroute"],
                                             "disable_dynamic_assignment": flags["disable_dynamic_assignment"]}}
    # Full paths are read only by this equality audit, never by the feature collector.
    static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
              for v in ET.parse(ROOT / cfg["route_file"]).getroot().findall("vehicle")}
    if not static:
        raise RuntimeError("route guard expects existing explicit vehicles")
    samples: dict[str, list[dict[str, float]]] = {}
    with (directory / "observations.jsonl").open("x", encoding="utf-8") as decisions, \
            (directory / "ticks.jsonl").open("x", encoding="utf-8") as ticks:
        try:
            for mode, seconds in (("train", cfg["train_seconds"]), ("test", cfg["test_seconds"])):
                world.reset()
                world.subscribe(["lane_count", "lane_waiting_count", "lane_delay", "pressure"])
                world._update_infos()
                layouts = [build_movement_layout(intersection) for intersection in world.intersections]
                mapping = [runtime_layout_audit(intersection, layout)
                           for intersection, layout in zip(world.intersections, layouts)]
                if len(mapping) != 16 or not all(m["passed"] for m in mapping):
                    raise RuntimeError("native four-phase mapping audit failed")
                save(directory / f"mapping_{mode}.json", mapping)
                reward_generators = [CustomRewardGenerator(world, inter, "scheme_a") for inter in world.intersections]
                rewards = [0.0] * 16
                rows = []
                samples[mode] = rows
                previous_states: dict[str, str] = {}
                yellow_onsets: dict[str, float] = {}
                seen_vehicles: set[str] = set()
                start_hash = weight_hash(learner.model)
                updates_start = learner.optim_t
                if mode == "test":
                    learner.training = False
                for decision in range(int(seconds / (cfg["step_seconds"] * cfg["action_ticks"]))):
                    raw, observations = [], []
                    for inter, layout in zip(world.intersections, layouts):
                        record, observation = snapshot_node(world.eng, inter, layout, cfg["style_types"])
                        raw.append(record)
                        observations.append(observation)
                    q = learner.model(batch_movements(observations, torch.device("cpu"), lambda x: x)).q_values.detach().numpy()
                    actions = [int(action) for action in learner.batch_act(observations)]
                    if q.shape != (16, 4) or not np.isfinite(q).all():
                        raise ValueError("phase Q shape/nonfinite error")
                    if len(actions) != 16 or any(action not in inter.phases for action, inter in zip(actions, world.intersections)):
                        result["phase_errors"] += 1
                        raise ValueError("illegal phase action")
                    if mode == "train" and decision <= 1:
                        save(directory / f"initial_snapshot_{decision}.json", {"raw": raw, "q": q.tolist(),
                                                                               "weight_hash": weight_hash(learner.model)})
                    for _ in range(cfg["action_ticks"]):
                        states = {inter.id: world.eng.trafficlight.getRedYellowGreenState(inter.id)
                                  for inter in world.intersections}
                        before_time = float(world.eng.simulation.getTime())
                        for node, state in states.items():
                            previous = previous_states.get(node, state)
                            if "y" in state and "y" not in previous:
                                yellow_onsets[node] = before_time
                            if "y" not in state and "y" in previous:
                                elapsed = before_time - yellow_onsets.pop(node)
                                if abs(elapsed - cfg["yellow_seconds"]) > 1e-8:
                                    result["short_yellow"] += 1
                            if "y" not in state and "y" not in previous and state != previous:
                                result["direct_green_change"] += 1
                            previous_states[node] = state
                        world.step(actions)
                        now = float(world.eng.simulation.getTime())
                        result["collisions"] += len(world.eng.simulation.getCollidingVehiclesIDList())
                        result["teleports"] += len(world.eng.simulation.getStartingTeleportIDList())
                        for vehicle in world.eng.vehicle.getIDList():
                            if vehicle not in seen_vehicles:
                                seen_vehicles.add(vehicle)
                                expected = static.get(vehicle)
                                if expected is None or list(world.eng.vehicle.getRoute(vehicle)) != expected[0]:
                                    result["route_mismatches"] += 1
                                if expected is None or world.eng.vehicle.getTypeID(vehicle) != expected[1]:
                                    result["type_mismatches"] += 1
                        lanes = {}
                        for inter in world.intersections:
                            for road in inter.in_roads:
                                for lane in inter.road_lane_mapping[road]:
                                    if lane in lanes:
                                        continue
                                    ids = list(world.eng.lane.getLastStepVehicleIDs(lane))
                                    speeds = [float(world.eng.vehicle.getSpeed(vehicle)) for vehicle in ids]
                                    halting = int(world.eng.lane.getLastStepHaltingNumber(lane))
                                    explicit = sum(speed < 0.1 for speed in speeds)
                                    result["halting_count_max_difference"] = max(result["halting_count_max_difference"], abs(halting - explicit))
                                    limit = float(world.eng.lane.getMaxSpeed(lane))
                                    lanes[lane] = {"speeds": speeds, "limit": limit, "halting": halting}
                        node_metrics = {}
                        for inter in world.intersections:
                            roads = [[lane for lane in inter.road_lane_mapping[road]] for road in inter.in_roads]
                            queue = sum(lanes[lane]["halting"] for road in roads for lane in road)
                            delay = float(np.mean([np.mean([1 - np.mean(lanes[lane]["speeds"]) / lanes[lane]["limit"]
                                                           if lanes[lane]["speeds"] else 0.0 for lane in road]) for road in roads]))
                            node_metrics[inter.id] = {"roads": roads, "queue": queue, "delay": delay}
                        metric = {"time": now, "queue": float(np.mean([v["queue"] for v in node_metrics.values()])),
                                  "delay": float(np.mean([v["delay"] for v in node_metrics.values()]))}
                        rows.append(metric)
                        ticks.write(json.dumps({"mode": mode, "lanes": lanes, "nodes": node_metrics,
                                                "states_before": states, **metric}, allow_nan=False) + "\n")
                    native_q = world.get_info("lane_waiting_count")
                    native_count = world.get_info("lane_count")
                    reward_raw = []
                    for index, inter in enumerate(world.intersections):
                        incoming = [[native_q[lane] for lane in inter.road_lane_mapping[road]] for road in inter.in_roads]
                        incoming_counts = [native_count[lane] for road in inter.in_roads for lane in inter.road_lane_mapping[road]]
                        outgoing_counts = [native_count[lane] for road in inter.out_roads for lane in inter.road_lane_mapping[road]]
                        components = {"incoming_detector_queue": incoming, "incoming_counts": incoming_counts,
                                      "outgoing_counts": outgoing_counts}
                        rewards[index] = float(reward_generators[index].generate()[0])
                        components["actual_reward"] = rewards[index]
                        reward_raw.append(components)
                        result["reward_algebra_max_error"] = max(result["reward_algebra_max_error"], abs(common_reward_from_native(components) - rewards[index]))
                    _, next_observations = zip(*(snapshot_node(world.eng, inter, layout, cfg["style_types"])
                                                 for inter, layout in zip(world.intersections, layouts)))
                    learner.batch_observe(next_observations, rewards, [False] * 16,
                                          [decision == int(seconds / 10) - 1] * 16)
                    losses = [float(value) for value in learner.loss_record]
                    if not all(math.isfinite(value) for value in losses):
                        raise ValueError("nonfinite TD loss")
                    decisions.write(json.dumps({"mode": mode, "decision": decision, "raw": raw,
                                                "q": q.tolist(), "actions": actions, "reward_raw": reward_raw,
                                                "transitions": learner.t, "optimizer_steps": learner.optim_t}, allow_nan=False) + "\n")
                    print(f"[{stamp()}] {name} {mode} decision={decision+1} sim_time={now} updates={learner.optim_t}", flush=True)
                result[mode] = {"ticks": len(rows), "updates": learner.optim_t - updates_start,
                                "weights_start": start_hash, "weights_end": weight_hash(learner.model),
                                "queue": float(np.mean([r["queue"] for r in rows])),
                                "delay": float(np.mean([r["delay"] for r in rows])),
                                "travel_time": float(np.mean(list(world.vehicles.values()))) if world.vehicles else None,
                                "throughput": len(world.vehicles)}
            result.update(transitions=learner.t, optimizer_steps=learner.optim_t,
                          final_weight_hash=weight_hash(learner.model),
                          behavior_columns_changed=not torch.equal(initial_behavior, learner.model.core.movement_encoder[0].weight[:, 10:]),
                          replay_size=len(learner.replay_buffer), loss=list(learner.loss_record))
            learner.save(str(directory / "checkpoint"))
            assert_hashes(registration)
            save(directory / "runtime.json", result)
        finally:
            world.eng.close()


def execute(spec: dict[str, Any], registration: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    directory = ROOT / spec["output_dir"]
    with (directory / "claim.lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        if status["status"] == "COMPLETED":
            return json.loads((directory / "execution.json").read_text(encoding="utf-8"))
        if status["status"] != "PENDING":
            raise RuntimeError("failed/stale execution requires explicit audit, no automatic reclaim")
        started = time.monotonic()
        save(directory / "status.json", {"status": "RUNNING", "pid": None, "start_time": stamp()})
        try:
            assert_hashes(registration)
            with (ROOT / spec["log_path"]).open("x", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "--child", spec["run_name"]],
                    stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, SUMO_HOME="/usr/share/sumo", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
                save(directory / "status.json", {"status": "RUNNING", "pid": process.pid, "start_time": stamp()})
                try:
                    code = process.wait(timeout=registration["settings"]["wall_timeout_seconds"])
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
            text = (ROOT / spec["log_path"]).read_text(encoding="utf-8", errors="replace")
            harmful = bool(re.search(r"Traceback \(most recent|TypeError:|\bKilled\b|CUDA.*out of memory", text))
            runtime_path = directory / "runtime.json"
            value = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else {}
            passed = code == 0 and not harmful and bool(value)
            execution = {"passed": passed, "run_name": spec["run_name"], "exit_code": code,
                         "harmful_log": harmful, "wall_seconds": time.monotonic() - started}
        except Exception as error:
            execution = {"passed": False, "run_name": spec["run_name"], "error": repr(error),
                         "wall_seconds": time.monotonic() - started}
        save(directory / "execution.json", execution)
        save(directory / "status.json", {"status": "COMPLETED" if execution["passed"] else "FAILED",
                                         "pid": None, "end_time": stamp(), "execution": execution})
        return execution


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--child")
    parser.add_argument("--max-parallel", type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = json.loads(SETTINGS.read_text(encoding="utf-8"))
    output = ROOT / cfg["output_root"]
    if args.child:
        child(json.loads((output / "registration.json").read_text(encoding="utf-8")), args.child)
        return
    if not 1 <= args.max_parallel <= cfg["max_parallel"]:
        parser.error("frozen maximum two workers")
    import fcntl
    output.mkdir(parents=True, exist_ok=True)
    with (output / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = json.loads((output / "registration.json").read_text(encoding="utf-8")) if args.resume else prepare()
        assert_hashes(registration)
        if args.prepare:
            print(json.dumps({"prepared": len(registration["runs"]), "registered_utc": registration["registered_utc"]}))
            return
        if not args.all:
            parser.error("use --prepare or --all")
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            futures = [pool.submit(execute, spec, registration) for spec in registration["runs"]]
            for future in futures:
                print(json.dumps(future.result()), flush=True)
        subprocess.run([sys.executable, "scripts/audit_h29_runtime_smoke.py"], check=True)


if __name__ == "__main__":
    main()
