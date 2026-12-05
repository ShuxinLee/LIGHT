"""Collect preregistered 0.1 s service traces without training a policy."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROTOCOL = ROOT / "experiments/h22-high-resolution-service-measurement/protocol_v1.md"
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_v1_recovery1"
NETWORK = ROOT / "data/raw_data/changsha4x4/changsha4x4.net.xml"
ROUTE = ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios/balanced_high_entropy.rou.xml"
ROUTE_AUDIT = ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios/balanced_high_entropy_route_equivalence_audit.md"
SEEDS = (1401, 1402)
HELD_OUT_SEED = 1403
RECOVERY = ROOT / "experiments/h22-high-resolution-service-measurement/engineering_recovery_v1.md"
RECOVERY_V2 = ROOT / "experiments/h22-high-resolution-service-measurement/engineering_recovery_v2.md"
STEP_LENGTH = 0.1
HORIZON_SECONDS = 1800.0
TICKS = 18000
ACTION_INTERVAL = 200
PREFIX = "h22_highres_capture_v1"
SOURCE_CHECKPOINT_SEED = 321
HARMFUL = (
    "Traceback", "Killed", "CUDA out of memory", "OutOfMemory", "TypeError",
    "phase index", "observation shape", "action space", "reward shape",
    "behavior_data error",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def network_name(seed: int) -> str:
    return "changsha4x4_h22_highres_seed{}".format(seed)


def sim_config(seed: int) -> Path:
    return ROOT / "configs/sim/{}.cfg".format(network_name(seed))


def seed_output(seed: int) -> Path:
    return OUT / str(seed)


def target_output(seed: int) -> Path:
    return (
        ROOT / "data/output_data/tsc/sumo_safety_s4_shared_ppo_lc"
        / network_name(seed) / PREFIX
    )


def is_green_character(value: str) -> bool:
    return value in ("G", "g")


def is_green_phase(value: str) -> bool:
    return "y" not in value.lower() and any(char in "Gg" for char in value)


def transition_candidates(
    links: Sequence[Tuple[str, int, str, str]], new_lane: Optional[str]
) -> List[Tuple[str, int, str, str]]:
    if new_lane is None:
        return []
    return [item for item in links if new_lane == item[2] or (item[3] and new_lane == item[3])]


class HighResolutionTraceCollector:
    """Read-only TraCI instrumentation attached around each physical SUMO tick."""

    def __init__(self, world: Any, directory: Path) -> None:
        self.world = world
        self.directory = directory
        self.signals = (directory / "signals.jsonl").open("x", encoding="utf-8")
        self.queues = (directory / "queue_observations.jsonl").open("x", encoding="utf-8")
        self.crossings = (directory / "crossings.jsonl").open("x", encoding="utf-8")
        self.links: Dict[str, List[Tuple[str, int, str, str]]] = {}
        self.intersections = [intersection.id for intersection in world.intersections]
        for intersection in world.intersections:
            for index, group in enumerate(
                world.eng.trafficlight.getControlledLinks(intersection.id)
            ):
                for incoming, outgoing, via in group:
                    self.links.setdefault(incoming, []).append(
                        (intersection.id, index, outgoing, via)
                    )
        self.previous: Dict[str, Dict[str, Any]] = {}
        self.counts: Counter[str] = Counter()
        self.departed: set[str] = set()
        self.teleports: set[str] = set()
        self.collisions: set[str] = set()
        self.previous_signals: Optional[Dict[str, str]] = None
        self.direct_green_violations = 0
        self.ticks = 0
        self.start_time = float(world.eng.simulation.getTime())

    def before_step(self) -> None:
        eng = self.world.eng
        current_time = float(eng.simulation.getTime())
        states = {
            intersection: str(eng.trafficlight.getRedYellowGreenState(intersection))
            for intersection in self.intersections
        }
        if self.previous_signals is not None:
            self.direct_green_violations += sum(
                is_green_phase(self.previous_signals[key])
                and is_green_phase(states[key])
                and self.previous_signals[key] != states[key]
                for key in self.intersections
            )
        self.previous_signals = states
        self.signals.write(json.dumps({"time": current_time, "states": states}) + "\n")

        self.departed.update(map(str, eng.simulation.getDepartedIDList()))
        self.teleports.update(map(str, eng.simulation.getStartingTeleportIDList()))
        self.collisions.update(map(str, eng.simulation.getCollidingVehiclesIDList()))
        self.previous = {}
        for lane, lane_links in self.links.items():
            length = float(eng.lane.getLength(lane))
            for vehicle in eng.lane.getLastStepVehicleIDs(lane):
                position = float(eng.vehicle.getLanePosition(vehicle))
                speed = float(eng.vehicle.getSpeed(vehicle))
                vehicle_type = str(eng.vehicle.getTypeID(vehicle))
                distance = length - position
                self.previous[str(vehicle)] = {
                    "incoming": lane,
                    "distance": distance,
                    "speed": speed,
                    "type": vehicle_type,
                    "links": lane_links,
                }
                if distance <= 80.0 and speed <= 0.1:
                    self.queues.write(json.dumps({
                        "time": current_time,
                        "vehicle": str(vehicle),
                        "incoming": lane,
                        "distance": distance,
                        "speed": speed,
                        "type": vehicle_type,
                    }) + "\n")

    def after_step(self) -> None:
        eng = self.world.eng
        end_time = float(eng.simulation.getTime())
        alive = set(map(str, eng.vehicle.getIDList()))
        teleported_now = set(map(str, eng.simulation.getStartingTeleportIDList()))
        self.teleports.update(teleported_now)
        self.collisions.update(map(str, eng.simulation.getCollidingVehiclesIDList()))
        for vehicle, old in self.previous.items():
            if vehicle in teleported_now:
                self.counts["teleport_excluded"] += 1
                continue
            new_lane = str(eng.vehicle.getLaneID(vehicle)) if vehicle in alive else None
            if new_lane == old["incoming"]:
                self.counts["stayed"] += 1
                continue
            candidates = transition_candidates(old["links"], new_lane)
            if len(candidates) == 1:
                intersection, index, outgoing, via = candidates[0]
                before_state = self.previous_signals[intersection]
                after_state = str(eng.trafficlight.getRedYellowGreenState(intersection))
                self.crossings.write(json.dumps({
                    "vehicle": vehicle,
                    "type": old["type"],
                    "intersection": intersection,
                    "link_index": index,
                    "incoming": old["incoming"],
                    "outgoing": outgoing,
                    "via": via,
                    "observed_destination": new_lane,
                    "start": end_time - STEP_LENGTH,
                    "end": end_time,
                    "distance_before": old["distance"],
                    "speed_before": old["speed"],
                    "signal_before": before_state[index],
                    "signal_after": after_state[index],
                }) + "\n")
                self.counts["confirmed_crossing"] += 1
            elif new_lane is None:
                self.counts["disappeared_censored"] += 1
            elif len(candidates) > 1:
                self.counts["ambiguous"] += 1
            else:
                self.counts["lane_change_or_unknown"] += 1
        self.ticks += 1

    def close(self) -> Dict[str, Any]:
        self.signals.close()
        self.queues.close()
        self.crossings.close()
        return {
            "ticks": self.ticks,
            "start_time": self.start_time,
            "end_time": float(self.world.eng.simulation.getTime()),
            "step_length": STEP_LENGTH,
            "intersections": self.intersections,
            "incoming_lanes": sorted(self.links),
            "counts": dict(self.counts),
            "departed_ids": len(self.departed),
            "teleport_ids": len(self.teleports),
            "collision_ids": len(self.collisions),
            "direct_green_to_different_green_violations": self.direct_green_violations,
        }


def checkpoint_manifest() -> Dict[str, str]:
    from scripts import run_dbh_safety_s4 as safety
    return safety.checkpoint_manifest(SOURCE_CHECKPOINT_SEED)


def stage_seed(seed: int) -> List[Path]:
    from scripts import run_dbh_safety_s4 as safety

    directory = seed_output(seed)
    directory.mkdir(parents=True)
    runtime = directory / "runtime.sumocfg"
    root = ET.Element("configuration")
    inputs = ET.SubElement(root, "input")
    ET.SubElement(inputs, "net-file", value=str(NETWORK.resolve()))
    ET.SubElement(inputs, "route-files", value=str(ROUTE.resolve()))
    random_number = ET.SubElement(root, "random_number")
    ET.SubElement(random_number, "seed", value=str(seed))
    timing = ET.SubElement(root, "time")
    ET.SubElement(timing, "step-length", value=str(STEP_LENGTH))
    processing = ET.SubElement(root, "processing")
    ET.SubElement(processing, "scale", value="1")
    ET.ElementTree(root).write(runtime, encoding="utf-8", xml_declaration=True)

    reference = json.loads(
        (ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg").read_text(encoding="utf-8")
    )
    config = {
        **reference,
        "seed": seed,
        "name": network_name(seed),
        "interval": STEP_LENGTH,
        "flowFile": str(ROUTE.relative_to(ROOT / "data")),
        "combined_file": str(runtime.resolve()),
        "demand_scale": 1.0,
    }
    write_json(sim_config(seed), config)

    model = target_output(seed) / "model"
    model.mkdir(parents=True)
    for filename in checkpoint_manifest():
        shutil.copy2(safety.source_model_dir(SOURCE_CHECKPOINT_SEED) / filename, model / filename)
    return [runtime, sim_config(seed)]


def child(seed: int) -> None:
    import utils.logger as logger

    original_config = logger.modify_config_file

    def configure(path: str, config: Dict[str, Any]) -> Any:
        config["world"].update(
            seed=seed,
            interval=STEP_LENGTH,
            freeze_sim_config=True,
            only_signal_control=True,
            disable_route_guidance=True,
            disable_reroute=True,
            disable_dynamic_assignment=True,
            disable_emv_injection=True,
            disable_emv_preemption=True,
        )
        config["trainer"].update(
            steps=TICKS, test_steps=TICKS, action_interval=ACTION_INTERVAL,
            test_when_train=False,
        )
        config["model"].update(train_model=False, test_model=True)
        return original_config(path, config)

    logger.modify_config_file = configure
    from world.world_sumo import World

    original_step = World.step
    original_generate_valid_phase = World.generate_valid_phase
    collectors: List[HighResolutionTraceCollector] = []

    def generate_valid_phase_at_reference_horizon(world: Any) -> Any:
        original_ratio = world.step_ratio
        ratio = int(round(0.5 / float(world.step_length)))
        if ratio < 1 or abs(ratio * float(world.step_length) - 0.5) > 1e-9:
            raise AssertionError("H22 phase discovery requires a divisor of 0.5 s")
        world.step_ratio = ratio
        try:
            phases = original_generate_valid_phase(world)
        finally:
            world.step_ratio = original_ratio
        if any(len(items) != 4 for items in phases.values()):
            raise AssertionError("H22 phase discovery did not recover four actions")
        return phases

    def instrumented(world: Any, *args: Any, **kwargs: Any) -> Any:
        if not collectors:
            if abs(float(world.eng.simulation.getDeltaT()) - STEP_LENGTH) > 1e-9:
                raise AssertionError("SUMO did not load the registered 0.1 s step")
            collectors.append(HighResolutionTraceCollector(world, seed_output(seed)))
        collector = collectors[0]
        collector.before_step()
        result = original_step(world, *args, **kwargs)
        collector.after_step()
        return result

    World.generate_valid_phase = generate_valid_phase_at_reference_horizon
    World.step = instrumented
    sys.argv = [
        "run.py", "-t", "tsc", "-a", "safety_s4_shared_ppo_lc", "-w", "sumo",
        "-n", network_name(seed), "-d", "onfly", "--interface", "libsumo",
        "--seed", str(seed), "--prefix", PREFIX, "--ngpu", "0", "--debug", "false",
    ]
    try:
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    finally:
        if collectors:
            write_json(seed_output(seed) / "trace_audit.json", collectors[0].close())


def run_seed(seed: int, hashes: Mapping[str, str]) -> Dict[str, Any]:
    directory = seed_output(seed)
    started = time.monotonic()
    status: Dict[str, Any] = {"seed": seed, "status": "RUNNING", "started_at": now()}
    write_json(directory / "status.json", status)
    log_path = directory / "run.log"
    try:
        if not all(digest(ROOT / path) == value for path, value in hashes.items()):
            raise AssertionError("registered source hash drift before run")
        environment = dict(os.environ, SUMO_HOME="/usr/share/sumo")
        with log_path.open("x", encoding="utf-8") as log:
            process = subprocess.run(
                [sys.executable, "-u", str(Path(__file__)), "--child", str(seed)],
                cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                timeout=3600,
            )
        if process.returncode:
            raise RuntimeError("seed {} exited {}".format(seed, process.returncode))
        audit = json.loads((directory / "trace_audit.json").read_text(encoding="utf-8"))
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        copied = all(
            digest(target_output(seed) / "model" / filename) == value
            for filename, value in checkpoint_manifest().items()
        )
        status.update(
            status="COMPLETED",
            ended_at=now(),
            seconds=time.monotonic() - started,
            ticks=audit["ticks"],
            physical_seconds=audit["end_time"] - audit["start_time"],
            copied_checkpoints_match=copied,
            harmful_error_count=sum(log_text.lower().count(term.lower()) for term in HARMFUL),
            registered_hashes_unchanged=all(
                digest(ROOT / path) == value for path, value in hashes.items()
            ),
        )
    except Exception:
        status.update(status="FAILED", ended_at=now(), failure=traceback.format_exc())
    write_json(directory / "status.json", status)
    return status


def main() -> None:
    os.chdir(ROOT)
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(int(sys.argv[2]))
        return
    if OUT.exists():
        raise FileExistsError("H22 output exists; preserve it and audit before recovery")
    if "Decision: `PASS`" not in ROUTE_AUDIT.read_text(encoding="utf-8"):
        raise AssertionError("balanced route equivalence audit is not PASS")
    for seed in (*SEEDS, HELD_OUT_SEED):
        if sim_config(seed).exists() or target_output(seed).exists():
            raise FileExistsError("staged H22 artifact already exists for seed {}".format(seed))

    OUT.mkdir(parents=True)
    staged: List[Path] = []
    for seed in SEEDS:
        staged.extend(stage_seed(seed))
    registered = [
        PROTOCOL, RECOVERY, RECOVERY_V2, NETWORK, ROUTE, ROUTE_AUDIT, Path(__file__),
        ROOT / "world/world_sumo.py", ROOT / "trainer/tsc_trainer.py",
        ROOT / "configs/tsc/safety_s4_shared_ppo_lc.yml",
    ]
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in registered}
    write_json(OUT / "registration.json", {
        "registered_at": now(),
        "seeds": list(SEEDS),
        "held_out_seed_not_run": HELD_OUT_SEED,
        "step_length": STEP_LENGTH,
        "horizon_seconds": HORIZON_SECONDS,
        "ticks": TICKS,
        "action_interval_ticks": ACTION_INTERVAL,
        "action_interval_seconds": ACTION_INTERVAL * STEP_LENGTH,
        "max_parallel": 2,
        "training": False,
        "policy_updates": 0,
        "hashes": hashes,
        "checkpoint_manifest": checkpoint_manifest(),
        "staged_files": [str(path.relative_to(ROOT)) for path in staged],
    })
    write_json(OUT / "status.json", {
        "status": "RUNNING", "total": len(SEEDS), "completed": 0,
        "running": len(SEEDS), "pending": 0, "failed": 0,
    })
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda seed: run_seed(seed, hashes), SEEDS))
    completed = sum(row["status"] == "COMPLETED" for row in results)
    failed = len(results) - completed
    write_json(OUT / "status.json", {
        "status": "COMPLETED" if failed == 0 else "FAILED",
        "total": len(SEEDS), "completed": completed, "running": 0,
        "pending": 0, "failed": failed, "runs": results,
    })
    print(json.dumps({"completed": completed, "failed": failed}, sort_keys=True))


if __name__ == "__main__":
    main()
