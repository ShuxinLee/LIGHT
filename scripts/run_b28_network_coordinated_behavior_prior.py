#!/usr/bin/env python3
"""Run the frozen B28 paired network counterfactual validation."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import pickle
import random
import runpy
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.behavior.network_behavior_service_prior import (  # noqa: E402
    LOGIT_COEFFICIENT,
    intersection_prior,
)
from utils.behavior.replay_state import snapshot  # noqa: E402


OUT = ROOT / "outputs/behavior_signal_summary/b28_network_coordinated_behavior_prior/counterfactual_v1"
PROTOCOL = ROOT / "experiments/b28-network-coordinated-behavior-prior/protocol_v1.md"
COMPATIBILITY = ROOT / "outputs/behavior_signal_summary/b28_network_coordinated_behavior_prior/compatibility_v1/decision.json"
NETWORK = ROOT / "data/raw_data/changsha4x4/changsha4x4.net.xml"
ROUTE = ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml"
CHECKPOINT_SEEDS: Tuple[int, ...] = (1121, 1122, 1123)
SIMULATOR_SEEDS: Tuple[int, ...] = (1311, 1312, 1313)
DECISION_TIMES: Tuple[int, ...] = (600, 900, 1200, 1500, 1800)
BRANCHES: Tuple[str, ...] = ("baseline", "candidate")
EXPECTED_AGENTS = 16
EXPECTED_SAMPLES = 120
HORIZON_SECONDS = 60.0
STEP_SECONDS = 0.5
MAX_PARALLEL_DEFAULT = 2


class HorizonReached(Exception):
    """Stop a child after the registered counterfactual horizon."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def alias(checkpoint_seed: int, simulator_seed: int) -> str:
    return f"b28_ppo_ck{checkpoint_seed}_s{simulator_seed}"


def run_name(checkpoint_seed: int, simulator_seed: int, decision_time: int, branch: str) -> str:
    return f"b28_ck{checkpoint_seed}_s{simulator_seed}_t{decision_time:04d}_{branch}"


def policy_output(spec: Dict[str, Any]) -> Path:
    name = alias(int(spec["checkpoint_seed"]), int(spec["simulator_seed"]))
    return ROOT / "data/output_data/tsc" / f"sumo_{name}" / name / spec["run_name"]


def checkpoint_dir(seed: int) -> Path:
    return (
        ROOT
        / "data/output_data/tsc"
        / f"sumo_b22_confirm_ppo_s{seed}"
        / f"b22_confirm_ppo_s{seed}"
        / f"seed{seed}"
        / "model"
    )


def frozen_specs() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for checkpoint_seed, simulator_seed in zip(CHECKPOINT_SEEDS, SIMULATOR_SEEDS):
        for decision_time in DECISION_TIMES:
            for branch in BRANCHES:
                name = run_name(checkpoint_seed, simulator_seed, decision_time, branch)
                specs.append(
                    {
                        "run_name": name,
                        "checkpoint_seed": checkpoint_seed,
                        "simulator_seed": simulator_seed,
                        "decision_time": decision_time,
                        "branch": branch,
                        "status": "PENDING",
                        "output_dir": str((OUT / "runs" / name).relative_to(ROOT).as_posix()),
                        "policy_output_dir": str(policy_output({
                            "checkpoint_seed": checkpoint_seed,
                            "simulator_seed": simulator_seed,
                            "run_name": name,
                        }).relative_to(ROOT).as_posix()),
                        "log_path": str((OUT / "logs" / f"{name}.log").relative_to(ROOT).as_posix()),
                    }
                )
    return specs


def _rng_hash(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()


def rng_provenance() -> Dict[str, str]:
    import torch

    result = {
        "python": _rng_hash(random.getstate()),
        "numpy": _rng_hash(np.random.get_state()),
        "torch_cpu": hashlib.sha256(torch.random.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
    }
    if torch.cuda.is_available():
        result["torch_cuda"] = hashlib.sha256(
            b"".join(state.cpu().numpy().tobytes() for state in torch.cuda.get_rng_state_all())
        ).hexdigest()
    return result


def parse_static_routes() -> Dict[str, List[str]]:
    root = ET.parse(ROUTE).getroot()
    return {
        str(vehicle.attrib["id"]): str(vehicle.find("route").attrib["edges"]).split()
        for vehicle in root.findall("vehicle")
    }


def canonical_state(world: Any, cumulative_departures: Sequence[str], registration: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    state = snapshot(world)
    vehicle_types = {
        str(vehicle_id): str(world.eng.vehicle.getTypeID(vehicle_id))
        for vehicle_id in sorted(world.eng.vehicle.getIDList())
    }
    value = {
        "simulator_seed": int(spec["simulator_seed"]),
        "checkpoint_seed": int(spec["checkpoint_seed"]),
        "decision_time": int(spec["decision_time"]),
        "state": state,
        "vehicle_types": vehicle_types,
        "cumulative_departures": sorted(set(map(str, cumulative_departures))),
        "rng": rng_provenance(),
        "network_sha256": registration["fixed_hashes"][NETWORK.relative_to(ROOT).as_posix()],
        "route_sha256": registration["fixed_hashes"][ROUTE.relative_to(ROOT).as_posix()],
        "checkpoint_manifest_sha256": registration["checkpoint_manifest_sha256"][str(spec["checkpoint_seed"])],
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    value["state_hash"] = hashlib.sha256(encoded).hexdigest()
    return value


def choose_actions(logits: Sequence[float], prior: Sequence[float]) -> Tuple[int, int, List[float]]:
    logits_array = np.asarray(logits, dtype=np.float64)
    prior_array = np.asarray(prior, dtype=np.float64)
    if logits_array.ndim != 1 or logits_array.shape != prior_array.shape:
        raise ValueError("logits and prior must be matching vectors")
    adjusted = logits_array + LOGIT_COEFFICIENT * prior_array
    return int(np.argmax(logits_array)), int(np.argmax(adjusted)), adjusted.tolist()


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return float(np.mean(items)) if items else 0.0


def child(name: str) -> None:
    import agent  # noqa: F401
    import torch
    from agent.ppo import PPOAgent
    from common.registry import Registry
    from world.world_sumo import World

    registration = json.loads((OUT / "registration.json").read_text(encoding="utf-8"))
    spec = next(item for item in registration["runs"] if item["run_name"] == name)
    checkpoint_seed = int(spec["checkpoint_seed"])
    simulator_seed = int(spec["simulator_seed"])
    decision_time = float(spec["decision_time"])
    branch = str(spec["branch"])
    model_alias = alias(checkpoint_seed, simulator_seed)
    Registry.mapping["model_mapping"][model_alias] = Registry.mapping["model_mapping"]["ppo"]

    diagnostics: Dict[int, Dict[str, Any]] = {}
    original_action = PPOAgent.get_action

    def b28_action(self: PPOAgent, ob: Any, phase: Any, test: bool = False) -> np.ndarray:
        current_time = float(self.world.eng.simulation.getTime())
        if not test or abs(current_time - decision_time) > 1e-9:
            return original_action(self, ob, phase, test=test)
        feature = self._build_feature(ob, phase)
        tensor = torch.tensor(feature, dtype=torch.float32, device=self.device)
        logits = self.actor(tensor, train=False).detach().cpu().numpy()[0]
        prior_record = intersection_prior(self.world, self.inter)
        baseline_action, candidate_action, adjusted = choose_actions(logits, prior_record["prior"])
        actual_action = baseline_action if branch == "baseline" else candidate_action
        result = np.asarray([actual_action], dtype=np.int64)
        self.last_action = self.action
        self.action = result
        diagnostics[int(self.rank)] = {
            "rank": int(self.rank),
            "intersection_id": str(self.inter.id),
            "logits": logits.astype(float).tolist(),
            "prior": np.asarray(prior_record["prior"], dtype=float).tolist(),
            "adjusted_logits": adjusted,
            "baseline_action": baseline_action,
            "candidate_action": candidate_action,
            "actual_action": actual_action,
            "action_changed": baseline_action != candidate_action,
            "phase_services": prior_record["phase_services"],
        }
        return result

    PPOAgent.get_action = b28_action
    original_step = World.step
    worlds: List[Any] = []
    cumulative_departures: set[str] = set()
    timeseries: List[Dict[str, Any]] = []
    horizon_arrivals: set[str] = set()
    collision_events: List[str] = []
    teleport_events: List[str] = []
    route_mismatches: List[Dict[str, Any]] = []
    static_routes = parse_static_routes()
    preaction: Dict[str, Any] | None = None

    def observed_step(world: Any, action: Any = None) -> Any:
        nonlocal preaction
        if not worlds:
            worlds.append(world)
        before = float(world.eng.simulation.getTime())
        if abs(before - decision_time) <= 1e-9:
            if len(diagnostics) != EXPECTED_AGENTS:
                raise RuntimeError(f"expected {EXPECTED_AGENTS} action diagnostics, found {len(diagnostics)}")
            preaction = canonical_state(world, cumulative_departures, registration, spec)
            preaction["joint_action"] = [int(item) for item in np.asarray(action).reshape(-1)]
            preaction["action_diagnostics"] = [diagnostics[index] for index in range(EXPECTED_AGENTS)]
            atomic_json(OUT / "runs" / name / "preaction.json", preaction)
        result = original_step(world, action)
        after = float(world.eng.simulation.getTime())
        departed = list(map(str, world.eng.simulation.getDepartedIDList()))
        arrived = list(map(str, world.eng.simulation.getArrivedIDList()))
        cumulative_departures.update(departed)
        if decision_time < after <= decision_time + HORIZON_SECONDS + 1e-9:
            vehicles = list(map(str, world.eng.vehicle.getIDList()))
            for vehicle_id in vehicles:
                expected = static_routes.get(vehicle_id)
                actual = list(map(str, world.eng.vehicle.getRoute(vehicle_id)))
                if expected is None or actual != expected:
                    route_mismatches.append({"vehicle_id": vehicle_id, "expected": expected, "actual": actual})
            delay = world.get_lane_delay()
            collision_ids = list(map(str, world.eng.simulation.getCollidingVehiclesIDList()))
            teleport_ids = list(map(str, world.eng.simulation.getStartingTeleportIDList()))
            collision_events.extend(collision_ids)
            teleport_events.extend(teleport_ids)
            horizon_arrivals.update(arrived)
            timeseries.append(
                {
                    "time": after,
                    "queue": int(sum(world.eng.vehicle.getSpeed(vehicle_id) < 0.1 for vehicle_id in vehicles)),
                    "lane_delay_mean": _mean(delay.values()),
                    "departed_ids": departed,
                    "arrived_ids": arrived,
                    "collision_ids": collision_ids,
                    "teleport_start_ids": teleport_ids,
                    "signal_states": [
                        str(world.eng.trafficlight.getRedYellowGreenState(intersection.id))
                        for intersection in world.intersections
                    ],
                    "signal_phase_indices": [
                        int(world.eng.trafficlight.getPhase(intersection.id))
                        for intersection in world.intersections
                    ],
                }
            )
        if after >= decision_time + HORIZON_SECONDS - 1e-9:
            if preaction is None:
                raise RuntimeError("preaction state was not captured")
            world_settings = Registry.mapping["world_mapping"]["setting"].param
            result_record = {
                "run_name": name,
                "checkpoint_seed": checkpoint_seed,
                "simulator_seed": simulator_seed,
                "decision_time": int(decision_time),
                "branch": branch,
                "state_hash": preaction["state_hash"],
                "samples": len(timeseries),
                "queue_mean": _mean(row["queue"] for row in timeseries),
                "delay_mean": _mean(row["lane_delay_mean"] for row in timeseries),
                "throughput": len(horizon_arrivals),
                "travel_time_descriptive": _mean(
                    world.vehicles[vehicle_id]
                    for vehicle_id in sorted(horizon_arrivals)
                    if vehicle_id in world.vehicles
                ),
                "collisions": len(collision_events),
                "teleport_starts": len(teleport_events),
                "route_mismatch_count": len(route_mismatches),
                "route_mismatches": route_mismatches[:20],
                "changed_intersections": sum(item["action_changed"] for item in diagnostics.values()),
                "only_signal_control": bool(world.only_signal_control),
                "disable_route_guidance": bool(world.disable_route_guidance),
                "disable_reroute": bool(world_settings.get("disable_reroute", False)),
                "disable_dynamic_assignment": bool(world_settings.get("disable_dynamic_assignment", False)),
                "behavior_reward_enabled": bool(world.is_behavior_reward_enabled()),
            }
            atomic_json(OUT / "runs" / name / "result.json", result_record)
            with (OUT / "runs" / name / "timeseries.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["time", "queue", "lane_delay_mean", "departed_ids", "arrived_ids", "collision_ids", "teleport_start_ids", "signal_states", "signal_phase_indices"])
                writer.writeheader()
                for row in timeseries:
                    writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})
            raise HorizonReached()
        return result

    World.step = observed_step
    sys.argv = [
        "run.py", "-t", "tsc", "-a", model_alias, "-w", "sumo", "-n", model_alias,
        "-d", "onfly", "--interface", "libsumo", "--seed", str(simulator_seed),
        "--prefix", name, "--ngpu", "0", "--debug", "false",
    ]
    try:
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    except HorizonReached:
        pass
    finally:
        PPOAgent.get_action = original_action
        if worlds:
            try:
                worlds[0].eng.close()
            except Exception:
                pass
    if len(timeseries) != EXPECTED_SAMPLES:
        raise RuntimeError(f"expected {EXPECTED_SAMPLES} horizon samples, found {len(timeseries)}")


def _copy_checkpoints(spec: Dict[str, Any]) -> Dict[str, str]:
    source = checkpoint_dir(int(spec["checkpoint_seed"]))
    target = policy_output(spec) / "model"
    target.mkdir(parents=True, exist_ok=False)
    manifest: Dict[str, str] = {}
    for rank in range(EXPECTED_AGENTS):
        filename = f"200_{rank}.pt"
        src = source / filename
        dst = target / filename
        shutil.copy2(src, dst)
        manifest[filename] = sha256(src)
        if sha256(dst) != manifest[filename]:
            raise RuntimeError(f"checkpoint copy mismatch: {dst}")
    return manifest


def prepare() -> Dict[str, Any]:
    import yaml

    compatibility = json.loads(COMPATIBILITY.read_text(encoding="utf-8"))
    if not compatibility.get("passed"):
        raise RuntimeError("B28 static compatibility audit did not pass")
    if OUT.exists():
        raise FileExistsError(f"preserving existing B28 output: {OUT}")
    OUT.mkdir(parents=True)
    (OUT / "runs").mkdir()
    (OUT / "logs").mkdir()

    specs = frozen_specs()
    if len(specs) != 30 or len({item["run_name"] for item in specs}) != 30:
        raise RuntimeError("frozen B28 matrix must contain exactly 30 unique branches")
    fixed_hashes = {
        PROTOCOL.relative_to(ROOT).as_posix(): sha256(PROTOCOL),
        COMPATIBILITY.relative_to(ROOT).as_posix(): sha256(COMPATIBILITY),
        NETWORK.relative_to(ROOT).as_posix(): sha256(NETWORK),
        ROUTE.relative_to(ROOT).as_posix(): sha256(ROUTE),
        "agent/ppo.py": sha256(ROOT / "agent/ppo.py"),
        "trainer/tsc_trainer.py": sha256(ROOT / "trainer/tsc_trainer.py"),
        "world/world_sumo.py": sha256(ROOT / "world/world_sumo.py"),
        "utils/behavior/network_behavior_service_prior.py": sha256(ROOT / "utils/behavior/network_behavior_service_prior.py"),
        Path(__file__).relative_to(ROOT).as_posix(): sha256(Path(__file__)),
    }
    checkpoint_manifest_sha256: Dict[str, str] = {}
    copied_for_output: set[str] = set()

    reference_sim = json.loads((ROOT / "configs/sim/b22_confirm_ppo_s1121.cfg").read_text(encoding="utf-8"))
    for checkpoint_seed, simulator_seed in zip(CHECKPOINT_SEEDS, SIMULATOR_SEEDS):
        model_alias = alias(checkpoint_seed, simulator_seed)
        source_config = ROOT / f"configs/tsc/b22_confirm_ppo_s{checkpoint_seed}.yml"
        config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
        config["world"].update(
            seed=simulator_seed,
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
            behavior_data={"enabled": False},
            behavior_state={"enabled": False},
            behavior_reward={"enabled": False},
        )
        config["model"].update(
            name=model_alias,
            train_model=False,
            test_model=True,
            load_model=True,
            behavior_gate=False,
            behavior_graph=False,
            behavior_confidence=False,
            use_behavior_gate=False,
            use_behavior_graph=False,
            use_behavior_confidence=False,
        )
        config["trainer"].update(episodes=200, steps=4000, test_steps=4000, action_interval=20, test_when_train=False)
        config_path = ROOT / "configs/tsc" / f"{model_alias}.yml"
        sim_path = ROOT / "configs/sim" / f"{model_alias}.cfg"
        if config_path.exists() or sim_path.exists():
            raise FileExistsError(f"preserving generated B28 config for {model_alias}")
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        runtime = OUT / f"runtime_s{simulator_seed}.sumocfg"
        xml = ET.Element("configuration")
        inputs = ET.SubElement(xml, "input")
        ET.SubElement(inputs, "net-file", value=str(NETWORK.resolve()))
        ET.SubElement(inputs, "route-files", value=str(ROUTE.resolve()))
        random_node = ET.SubElement(xml, "random_number")
        ET.SubElement(random_node, "seed", value=str(simulator_seed))
        timing = ET.SubElement(xml, "time")
        ET.SubElement(timing, "step-length", value=str(STEP_SECONDS))
        processing = ET.SubElement(xml, "processing")
        ET.SubElement(processing, "scale", value="1")
        ET.ElementTree(xml).write(runtime, encoding="utf-8", xml_declaration=True)
        sim = dict(reference_sim)
        sim.update(name=model_alias, seed=simulator_seed, scale=1.0, demand_scale=1.0, combined_file=str(runtime.resolve()))
        sim_path.write_text(json.dumps(sim, indent=2), encoding="utf-8")
        fixed_hashes[config_path.relative_to(ROOT).as_posix()] = sha256(config_path)
        fixed_hashes[sim_path.relative_to(ROOT).as_posix()] = sha256(sim_path)
        fixed_hashes[runtime.relative_to(ROOT).as_posix()] = sha256(runtime)

        source_hashes = [sha256(checkpoint_dir(checkpoint_seed) / f"200_{rank}.pt") for rank in range(EXPECTED_AGENTS)]
        checkpoint_manifest_sha256[str(checkpoint_seed)] = hashlib.sha256("".join(source_hashes).encode("ascii")).hexdigest()

    for spec in specs:
        run_directory = ROOT / spec["output_dir"]
        run_directory.mkdir()
        output_key = spec["policy_output_dir"]
        if output_key in copied_for_output:
            raise RuntimeError(f"duplicate policy output: {output_key}")
        copied_for_output.add(output_key)
        spec["checkpoint_files"] = _copy_checkpoints(spec)

    registration = {
        "experiment": "B28_NETWORK_COORDINATED_BEHAVIOR_SERVICE_PRIOR_V1",
        "created_utc": utc_now(),
        "protocol": PROTOCOL.relative_to(ROOT).as_posix(),
        "compatibility_decision": compatibility["decision"],
        "checkpoint_seeds": list(CHECKPOINT_SEEDS),
        "simulator_seeds": list(SIMULATOR_SEEDS),
        "decision_times": list(DECISION_TIMES),
        "branches": list(BRANCHES),
        "horizon_seconds": HORIZON_SECONDS,
        "expected_samples": EXPECTED_SAMPLES,
        "logit_coefficient": LOGIT_COEFFICIENT,
        "max_parallel": MAX_PARALLEL_DEFAULT,
        "policy_updates": 0,
        "fixed_hashes": fixed_hashes,
        "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
        "runs": specs,
    }
    atomic_json(OUT / "registration.json", registration)
    write_status(specs)
    return registration


def write_status(specs: Sequence[Dict[str, Any]]) -> None:
    fields = ["run_name", "checkpoint_seed", "simulator_seed", "decision_time", "branch", "status", "pid", "start_time", "end_time", "output_dir", "policy_output_dir", "log_path", "notes"]
    temporary = OUT / "run_status.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for spec in specs:
            writer.writerow({field: spec.get(field, "") for field in fields})
    temporary.replace(OUT / "run_status.csv")


def _verify_registration(registration: Dict[str, Any]) -> None:
    for relative, expected in registration["fixed_hashes"].items():
        if sha256(ROOT / relative) != expected:
            raise RuntimeError(f"registered input drift: {relative}")
    for spec in registration["runs"]:
        for filename, expected in spec["checkpoint_files"].items():
            path = policy_output(spec) / "model" / filename
            if sha256(path) != expected:
                raise RuntimeError(f"staged checkpoint drift: {path}")


def execute_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    log_path = ROOT / spec["log_path"]
    spec["status"] = "RUNNING"
    spec["start_time"] = utc_now()
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", __file__, "--child", spec["run_name"]],
            cwd=ROOT,
            env=dict(os.environ, SUMO_HOME="/usr/share/sumo"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        spec["pid"] = process.pid
        code = process.wait(timeout=1200)
    spec["end_time"] = utc_now()
    spec["pid"] = ""
    result_path = ROOT / spec["output_dir"] / "result.json"
    if code == 0 and result_path.exists():
        spec["status"] = "COMPLETED"
        spec["notes"] = "paired branch completed"
    else:
        spec["status"] = "FAILED"
        spec["notes"] = f"child_exit={code}; result_exists={result_path.exists()}"
    return spec


def run_all(max_parallel: int, resume: bool) -> Dict[str, Any]:
    if max_parallel < 1 or max_parallel > 3:
        raise ValueError("max_parallel must be between 1 and 3")
    lock_path = OUT / "controller.lock"
    lock = lock_path.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    registration = json.loads((OUT / "registration.json").read_text(encoding="utf-8"))
    _verify_registration(registration)
    specs = registration["runs"]
    existing: Dict[str, Dict[str, str]] = {}
    with (OUT / "run_status.csv").open("r", encoding="utf-8", newline="") as handle:
        existing = {row["run_name"]: row for row in csv.DictReader(handle)}
    for spec in specs:
        previous = existing.get(spec["run_name"], {})
        result_exists = (ROOT / spec["output_dir"] / "result.json").exists()
        if previous.get("status") == "COMPLETED" and result_exists:
            spec.update(previous)
            continue
        if previous.get("status") in {"RUNNING", "FAILED"} and not resume:
            raise RuntimeError(f"{spec['run_name']} requires explicit --resume after audit")
        spec["status"] = "PENDING"
        spec["pid"] = ""
        spec["notes"] = ""
        log_path = ROOT / spec["log_path"]
        if log_path.exists():
            if not resume:
                raise FileExistsError(f"preserving existing log: {log_path}")
            spec["log_path"] = str((OUT / "logs" / f"{spec['run_name']}_resume_{int(time.time())}.log").relative_to(ROOT).as_posix())
    pending = [spec for spec in specs if spec["status"] != "COMPLETED"]
    write_status(specs)
    atomic_json(OUT / "controller_status.json", {"status": "RUNNING", "pid": os.getpid(), "max_parallel": max_parallel, "pending": len(pending), "started_utc": utc_now()})
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = {pool.submit(execute_spec, spec): spec for spec in pending}
        for future in as_completed(futures):
            updated = future.result()
            for index, item in enumerate(specs):
                if item["run_name"] == updated["run_name"]:
                    specs[index] = updated
                    break
            write_status(specs)
    counts = {status: sum(item["status"] == status for item in specs) for status in ("COMPLETED", "RUNNING", "PENDING", "FAILED")}
    atomic_json(OUT / "controller_status.json", {"status": "COMPLETED" if counts["FAILED"] == 0 and counts["COMPLETED"] == len(specs) else "FAILED", "max_parallel": max_parallel, "counts": counts, "ended_utc": utc_now()})
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--child")
    parser.add_argument("--max-parallel", type=int, default=MAX_PARALLEL_DEFAULT)
    args = parser.parse_args()
    if args.child:
        child(args.child)
        return
    if args.prepare:
        registration = prepare()
        print(json.dumps({"prepared": len(registration["runs"]), "output": str(OUT)}))
        return
    if args.all:
        if not (OUT / "registration.json").exists():
            prepare()
        print(json.dumps(run_all(args.max_parallel, args.resume)))
        return
    parser.error("choose --prepare, --all, or --child")


if __name__ == "__main__":
    main()
