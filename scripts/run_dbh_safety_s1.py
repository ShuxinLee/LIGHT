"""Run the preregistered S1 phase-execution/simulator-step safety diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/experiments_dbh_safety_s1/protocol_v1.json"
INPUT_HASHES = {
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml": "EC3BC9015AC769E71612870B9C28E7C3BB86C1AA3655D5557ECC842DA76126C3",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.vtype.xml": "B33731F3E6595391CF238C8EBABCEAB38ADD75AE5DBC6BCF15576E4B34B107F0",
    "data/behavior/changsha/behavior_vehicle_profiles.json": "A22485E52E0DD2273290AF6BC11E7D1429E2BD099E1377B33B5D6066DB8F3BB4",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous_route_equivalence_audit.md": "CC39386CEC6947EEF9056EBD863C33EB24E849E691564F34EF73F560DB92ED1A",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("empty S1 table")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def settings() -> dict[str, Any]:
    value = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    if digest(ROOT / value["protocol"]) != value["protocol_sha256"]:
        raise ValueError("S1 protocol changed")
    if value["seeds"] != [421, 422, 423] or value["physical_seconds"] != 3600:
        raise ValueError("S1 trajectory budget changed")
    if value["decision_interval_seconds"] != 10 or value["yellow_duration_seconds"] != 3:
        raise ValueError("S1 timing changed")
    if value["control_training_authorized"] or value["max_parallel"] != 1:
        raise ValueError("S1 is sequential diagnostics only")
    expected = {
        "legacy_step1p0": {"strict": False, "step_length": 1.0},
        "strict_step1p0": {"strict": True, "step_length": 1.0},
        "legacy_step0p5": {"strict": False, "step_length": 0.5},
        "strict_step0p5": {"strict": True, "step_length": 0.5},
    }
    if value["conditions"] != expected:
        raise ValueError("S1 factors changed")
    return value


def schedule(seed: int, config: dict[str, Any]) -> np.ndarray:
    decisions = config["physical_seconds"] // config["decision_interval_seconds"]
    return np.random.RandomState(seed).randint(config["actions"], size=(decisions, config["intersections"]))


def implementation_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    from scripts.run_dbh_h18_smoke import audit
    audit("behavior")
    paths = [CONFIG, config["protocol"], "scripts/run_dbh_safety_s1.py",
             "tests/test_dbh_safety_s1_runner.py",
             "tests/test_dbh_strict_signal_transition.py", "world/world_sumo.py"]
    return {"inputs": {path: digest(ROOT / path) for path in INPUT_HASHES},
            "implementation": {path: digest(ROOT / path) for path in paths},
            "preimplementation_world_sha256": "85C5F2E109D17C6F0BD398F9FFA6E363CA47FDFBEFECDBA12BDD7200DDBEA476",
            "config": config}


def runtime_config(config: dict[str, Any], directory: Path, condition: str, seed: int) -> Path:
    source = json.loads((ROOT / config["sim_config"]).read_text(encoding="utf-8"))
    factor = config["conditions"][condition]
    root = ET.Element("configuration")
    inputs = ET.SubElement(root, "input")
    ET.SubElement(inputs, "net-file", value=str((ROOT / source["dir"] / source["roadnetFile"]).resolve()))
    ET.SubElement(inputs, "route-files", value=str((ROOT / source["dir"] / source["flowFile"]).resolve()))
    random = ET.SubElement(root, "random_number")
    ET.SubElement(random, "seed", value=str(seed))
    time = ET.SubElement(root, "time")
    ET.SubElement(time, "step-length", value=str(factor["step_length"]))
    processing = ET.SubElement(root, "processing")
    ET.SubElement(processing, "scale", value="1")
    xml_path = directory / "runtime.sumocfg"
    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)
    copied = deepcopy(source)
    copied.update(name=f"s1_{condition}_seed{seed}", combined_file=str(xml_path.resolve()), seed=seed)
    json_path = directory / "runtime.json"
    write_json(json_path, copied)
    return json_path


def is_green(state: str) -> bool:
    return "y" not in state.lower() and any(char in "Gg" for char in state)


def run_one(config: dict[str, Any], root: Path, condition: str, seed: int) -> None:
    from common.registry import Registry
    from common.utils import load_config
    from world.world_sumo import World

    directory = root / f"{condition}_seed{seed}"
    directory.mkdir(exist_ok=False)
    registered = json.loads((root / "registration.json").read_text(encoding="utf-8"))["snapshot"]
    if implementation_snapshot(config) != registered:
        raise ValueError("S1 source changed after registration")
    reference, _, errors = load_config(str(ROOT / config["reference_config"]))
    if errors:
        raise ValueError(errors)
    world_settings = deepcopy(reference["world"])
    world_settings.update(strict_signal_transition=config["conditions"][condition]["strict"],
                          strict_yellow_duration_seconds=config["yellow_duration_seconds"])
    Registry.mapping["world_mapping"]["yaml_setting"] = SimpleNamespace(param=world_settings)
    Registry.mapping["world_mapping"]["setting"] = SimpleNamespace(param={})
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(directory))
    runtime = runtime_config(config, directory, condition, seed)
    actions = schedule(seed, config)
    world = World(str(runtime), interface="libsumo")
    opened = False
    try:
        world.reset()
        opened = True
        step = float(world.eng.simulation.getDeltaT())
        if not np.isclose(step, config["conditions"][condition]["step_length"]):
            raise ValueError("effective step length mismatch")
        if int(world.eng.simulation.getOption("seed")) != seed or float(world.eng.simulation.getOption("scale")) != 1:
            raise ValueError("effective seed/scale mismatch")
        if len(world.intersections) != 16 or not world.only_signal_control or not world.disable_route_guidance:
            raise ValueError("S1 signal-only boundary mismatch")
        if world.strict_signal_transition != config["conditions"][condition]["strict"]:
            raise ValueError("S1 factor not loaded")
        if any(getattr(world, name, False) for name in ("ev_enable",)) or getattr(world, "emv_preemption", None) is not None:
            raise ValueError("unexpected route/action intervention")
        profiles = json.loads((ROOT / "data/behavior/changsha/behavior_vehicle_profiles.json").read_text(encoding="utf-8"))["profiles"]
        loaded = {label: {"tau": float(world.eng.vehicletype.getTau(p["id"])),
                          "accel": float(world.eng.vehicletype.getAccel(p["id"])),
                          "decel": float(world.eng.vehicletype.getDecel(p["id"]))}
                  for label, p in profiles.items()}
        for label, values in loaded.items():
            if any(not np.isclose(values[k], profiles[label][k]) for k in values):
                raise ValueError("vType changed")
        substeps = round(config["decision_interval_seconds"] / step)
        if not np.isclose(substeps * step, config["decision_interval_seconds"]):
            raise ValueError("decision interval not divisible by simulator step")
        collision_ids, teleport_ids = set(), set()
        collision_steps = teleport_steps = collision_involvements = teleport_starts = 0
        overlap_ids, direct_violations = set(), 0
        yellow_durations: list[float] = []
        yellow_elapsed = [0.0] * len(world.intersections)
        rows = []
        departed = arrived = 0
        for decision, requested in enumerate(actions):
            for substep in range(substeps):
                before_states = [world.eng.trafficlight.getRedYellowGreenState(i.id) for i in world.intersections]
                before_phases = [int(world.eng.trafficlight.getPhase(i.id)) for i in world.intersections]
                world.step(requested.tolist())
                after_states = [world.eng.trafficlight.getRedYellowGreenState(i.id) for i in world.intersections]
                after_phases = [int(world.eng.trafficlight.getPhase(i.id)) for i in world.intersections]
                current_collision = set(map(str, world.eng.simulation.getCollidingVehiclesIDList()))
                current_teleport = set(map(str, world.eng.simulation.getStartingTeleportIDList()))
                if current_collision:
                    collision_steps += 1
                    collision_involvements += len(current_collision)
                    collision_ids.update(current_collision)
                if current_teleport:
                    teleport_steps += 1
                    teleport_starts += len(current_teleport)
                    teleport_ids.update(current_teleport)
                overlap_ids.update(current_collision & current_teleport)
                departed += int(world.eng.simulation.getDepartedNumber())
                arrived += int(world.eng.simulation.getArrivedNumber())
                for index, inter in enumerate(world.intersections):
                    if is_green(before_states[index]) and is_green(after_states[index]) and before_states[index] != after_states[index]:
                        direct_violations += 1
                    if "y" in after_states[index].lower():
                        yellow_elapsed[index] += step
                    elif yellow_elapsed[index] > 0:
                        yellow_durations.append(yellow_elapsed[index])
                        yellow_elapsed[index] = 0.0
                rows.append({"time": float(world.eng.simulation.getTime()), "decision": decision,
                             "substep": substep, "requested_action_sha256": hashlib.sha256(requested.tobytes()).hexdigest(),
                             "engine_phase_indices": after_phases, "engine_signal_states": after_states,
                             "collision_ids": sorted(current_collision), "teleport_start_ids": sorted(current_teleport)})
            if (decision + 1) % 60 == 0:
                print(json.dumps({"event": "PROGRESS", "condition": condition, "seed": seed,
                                  "time": world.eng.simulation.getTime(), "collision_unique": len(collision_ids),
                                  "teleport_unique": len(teleport_ids)}), flush=True)
        yellow_durations += [value for value in yellow_elapsed if value > 0]
        trace_path = directory / "engine_trace.jsonl"
        with trace_path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        result = {"status": "COMPLETED", "condition": condition, "seed": seed,
                  "strict_signal_transition": world.strict_signal_transition,
                  "step_length": step, "physical_seconds": float(world.eng.simulation.getTime()),
                  "decision_interval_seconds": config["decision_interval_seconds"], "yellow_duration_target": config["yellow_duration_seconds"],
                  "direct_green_to_different_green_violations": direct_violations,
                  "yellow_runs": len(yellow_durations), "yellow_duration_min": min(yellow_durations) if yellow_durations else 0,
                  "yellow_duration_max": max(yellow_durations) if yellow_durations else 0,
                  "collision_event_steps": collision_steps, "collision_involved_sum": collision_involvements,
                  "unique_collision_ids": len(collision_ids), "collision_ids": sorted(collision_ids),
                  "teleport_event_steps": teleport_steps, "teleport_start_sum": teleport_starts,
                  "unique_teleport_ids": len(teleport_ids), "teleport_ids": sorted(teleport_ids),
                  "same_step_collision_teleport_unique_ids": len(overlap_ids),
                  "departed": departed, "arrived": arrived,
                  "pending_at_end": len(world.eng.simulation.getPendingVehicles()),
                  "teleport_unique_fraction_departed": len(teleport_ids) / departed if departed else None,
                  "loaded_profiles": loaded, "effective_seed": seed, "effective_scale": 1.0,
                  "action_schedule_sha256": hashlib.sha256(actions.tobytes()).hexdigest().upper(),
                  "engine_trace_sha256": digest(trace_path), "input_hashes": registered["inputs"],
                  "only_signal_control": True, "route_changed": False, "reward_changed": False,
                  "control_training": False, "completed_at": now()}
        write_json(directory / "result.json", result)
        print(json.dumps({k: result[k] for k in ("status", "condition", "seed", "unique_collision_ids", "unique_teleport_ids", "direct_green_to_different_green_violations")}), flush=True)
    finally:
        if opened:
            world.eng.close()


def summarize(config: dict[str, Any], root: Path) -> dict[str, Any]:
    results = [json.loads((root / f"{condition}_seed{seed}/result.json").read_text(encoding="utf-8"))
               for condition in config["conditions"] for seed in config["seeds"]]
    schedules = {}
    for row in results:
        schedules.setdefault(row["seed"], set()).add(row["action_schedule_sha256"])
    issues = []
    if any(len(values) != 1 for values in schedules.values()):
        issues.append("action schedules differ across conditions")
    if any(row["status"] != "COMPLETED" or row["physical_seconds"] != 3600 for row in results):
        issues.append("incomplete trajectory")
    if any(row["input_hashes"] != results[0]["input_hashes"] for row in results):
        issues.append("input mismatch")
    if any(row["direct_green_to_different_green_violations"] for row in results if row["strict_signal_transition"]):
        issues.append("strict transition has direct green violation")
    summaries = []
    for condition in config["conditions"]:
        group = [r for r in results if r["condition"] == condition]
        summaries.append({"condition": condition,
                          "strict": group[0]["strict_signal_transition"], "step_length": group[0]["step_length"],
                          "mean_unique_collision_ids": float(np.mean([r["unique_collision_ids"] for r in group])),
                          "max_unique_collision_ids": max(r["unique_collision_ids"] for r in group),
                          "mean_collision_event_steps": float(np.mean([r["collision_event_steps"] for r in group])),
                          "mean_unique_teleport_ids": float(np.mean([r["unique_teleport_ids"] for r in group])),
                          "mean_teleport_fraction_departed": float(np.mean([r["teleport_unique_fraction_departed"] for r in group])),
                          "direct_green_violations_sum": sum(r["direct_green_to_different_green_violations"] for r in group),
                          "collision_requirement_pass": all(r["unique_collision_ids"] == 0 and r["collision_event_steps"] == 0 for r in group)})
    eligible = [r["condition"] for r in summaries if r["collision_requirement_pass"] and
                (not r["strict"] or r["direct_green_violations_sum"] == 0)]
    preferred = "NONE"
    if "strict_step1p0" in eligible:
        preferred = "strict_step1p0"
    elif "strict_step0p5" in eligible:
        preferred = "strict_step0p5"
    decision = "PASS" if preferred != "NONE" and not issues else ("INCONCLUSIVE" if issues else "FAIL")
    write_csv(root / "trajectory_results.csv", [{k: v for k, v in r.items() if k not in ("collision_ids", "teleport_ids", "loaded_profiles", "input_hashes")} for r in results])
    write_csv(root / "condition_summary.csv", summaries)
    report = ["# S1 signal-execution and simulator-step safety results", "", f"Decision: **{decision}**", f"Preferred collision-safe strict condition: **{preferred}**", "",
              "This is a random-controller safety diagnostic, not an RL performance comparison.", "",
              "| Condition | Step (s) | Strict yellow | Mean unique collision IDs | Max unique collision IDs | Mean unique teleport IDs | Mean teleport/departed | Direct green violations | Collision requirement |",
              "|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for row in summaries:
        report.append(f"| {row['condition']} | {row['step_length']:.1f} | {row['strict']} | {row['mean_unique_collision_ids']:.2f} | {row['max_unique_collision_ids']} | {row['mean_unique_teleport_ids']:.2f} | {100*row['mean_teleport_fraction_departed']:.3f}% | {row['direct_green_violations_sum']} | {row['collision_requirement_pass']} |")
    report += ["", "All conditions use identical action schedules within each seed, fixed OD/routes/vTypes and demand=1.0.",
               "Collision and teleport counts are separated into event steps, summed vehicle involvements and unique IDs.",
               "A PASS only selects a candidate environment for a separately registered PPO smoke; it is not paper evidence.",
               "Any nonzero teleport still blocks formal baselines until a control-representative run is below 1% per seed and its cause is audited.", ""]
    if issues:
        report += ["Data/audit issues: " + "; ".join(issues), ""]
    (root / "summary_report.md").write_text("\n".join(report), encoding="utf-8")
    result = {"status": decision, "preferred_condition": preferred, "eligible_conditions": eligible,
              "issues": issues, "conditions": summaries, "completed_runs": len(results),
              "control_training_authorized": False, "old_environment_comparison_authorized": False,
              "completed_at": now()}
    write_json(root / "decision.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--condition", choices=tuple(settings()["conditions"]), help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    config = settings()
    root = ROOT / config["output_root"]
    if args.condition:
        if not args.execute or args.seed not in config["seeds"]:
            raise ValueError("unregistered S1 run")
        run_one(config, root, args.condition, args.seed)
        return
    snapshot = implementation_snapshot(config)
    if not args.execute:
        print(json.dumps({"status": "PRE_RUN_PASS", "snapshot": snapshot}, sort_keys=True))
        return
    if sys.platform != "linux":
        raise RuntimeError("execute S1 in WSL")
    import fcntl
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / "controller.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if root.exists() and not args.resume:
            raise FileExistsError("S1 v1 exists; preserve it and use audited resume")
        root.mkdir(exist_ok=args.resume)
        registration = root / "registration.json"
        if registration.exists():
            if json.loads(registration.read_text(encoding="utf-8"))["snapshot"] != snapshot:
                raise ValueError("S1 resume snapshot mismatch")
        else:
            write_json(registration, {"registered_at": now(), "snapshot": snapshot, "results_seen": False})
        status = {"status": "RUNNING", "started_at": now(), "runs": [], "total": 12,
                  "completed": 0, "running": 0, "pending": 12, "failed": 0, "control_training": False}
        try:
            if (root / "decision.json").exists():
                print((root / "decision.json").read_text(encoding="utf-8"))
                return
            for condition in config["conditions"]:
                for seed in config["seeds"]:
                    row = {"condition": condition, "seed": seed, "status": "PENDING", "log": f"{condition}_seed{seed}.log"}
                    status["runs"].append(row)
                    result_path = root / f"{condition}_seed{seed}/result.json"
                    if result_path.exists():
                        if json.loads(result_path.read_text())["status"] != "COMPLETED":
                            raise ValueError("existing incomplete result")
                        row["status"] = "COMPLETED"
                        status["completed"] += 1
                        status["pending"] -= 1
                        continue
                    row.update(status="RUNNING", start_time=now())
                    status["running"] = 1
                    status["pending"] -= 1
                    write_json(root / "run_status.json", status)
                    with (root / row["log"]).open("x", encoding="utf-8") as log:
                        child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--execute",
                                                  "--condition", condition, "--seed", str(seed)], cwd=ROOT,
                                                 stdout=log, stderr=subprocess.STDOUT)
                        row["pid"] = child.pid
                        write_json(root / "run_status.json", status)
                        code = child.wait(timeout=config["run_timeout_seconds"])
                    row.update(status="COMPLETED" if code == 0 else "FAILED", exit_code=code, end_time=now())
                    status["running"] = 0
                    status["completed" if code == 0 else "failed"] += 1
                    write_json(root / "run_status.json", status)
                    if code:
                        raise RuntimeError(f"S1 run failed: {condition} seed {seed}")
                    print(json.dumps(row), flush=True)
            if implementation_snapshot(config) != snapshot:
                raise ValueError("S1 source changed during execution")
            decision = summarize(config, root)
            status.update(status="COMPLETED", decision=decision["status"])
        except Exception:
            status.update(status="FAILED", failure=traceback.format_exc())
            for row in status["runs"]:
                if row["status"] == "RUNNING":
                    row.update(status="FAILED", end_time=now())
                    status["running"] = 0
                    status["failed"] += 1
            raise
        finally:
            status["ended_at"] = now()
            write_json(root / "run_status.json", status)
        print(json.dumps({"status": status["status"], "decision": status.get("decision")}), flush=True)


if __name__ == "__main__":
    main()
