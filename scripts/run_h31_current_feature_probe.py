"""Exclusive fresh reference-only H31B1 probe; no traffic learner or snapshot."""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp

SETTINGS = ROOT / "experiments/h31-reference-constrained-variational/current_feature_probe_settings_v1.json"


def atomic_status(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.flush(); os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)


def check_hashes(reg: dict) -> None:
    for p, h in reg["hashes"].items():
        if digest(ROOT / p) != h: raise RuntimeError(f"source/input hash changed: {p}")
    for p, h in {**reg["runtime_hashes"], **reg["library_hashes"]}.items():
        if digest(Path(p)) != h: raise RuntimeError(f"runtime/library hash changed: {p}")


def prepare() -> dict:
    import yaml
    cfg = json.loads(SETTINGS.read_text())
    if any(cfg[k] for k in ("policy_training_authorized", "teacher_training_data_authorized", "screen_authorized", "formal_authorized")):
        raise ValueError("this probe only authorizes reference engineering")
    out, runtime = ROOT / cfg["output_root"], Path(cfg["runtime_root"])
    out.mkdir(parents=True, exist_ok=False); runtime.mkdir(parents=True, exist_ok=False)
    inputs = runtime / "inputs"; inputs.mkdir()
    for field, filename in (("network_file", "network.net.xml"), ("route_file", "traffic.rou.xml")):
        shutil.copy2(ROOT / cfg[field], inputs / filename)
        if digest(ROOT / cfg[field]) != digest(inputs / filename): raise RuntimeError("input copy hash mismatch")
    reference = yaml.safe_load((ROOT / cfg["reference_config"]).read_text())
    planner = json.loads((ROOT / cfg["neutral_planner_settings"]).read_text())["planner"]
    flags = dict(reference["world"])
    flags.update(seed=cfg["seed"], only_signal_control=True, disable_route_guidance=True,
                 disable_reroute=True, disable_dynamic_assignment=True, disable_emv_injection=True,
                 disable_emv_preemption=True, strict_signal_transition=True,
                 strict_yellow_duration_seconds=cfg["yellow_seconds"], safety_diagnostics_enabled=True,
                 behavior_data={"enabled": False}, behavior_state={"enabled": False},
                 behavior_reward={"enabled": False}, emv_preemption="none")
    xml = ET.Element("configuration"); input_xml = ET.SubElement(xml, "input")
    ET.SubElement(input_xml, "net-file", value=str(inputs / "network.net.xml"))
    ET.SubElement(input_xml, "route-files", value=str(inputs / "traffic.rou.xml"))
    ET.SubElement(ET.SubElement(xml, "time"), "step-length", value=str(cfg["step_seconds"]))
    ET.SubElement(ET.SubElement(xml, "random_number"), "seed", value=str(cfg["seed"]))
    ET.SubElement(ET.SubElement(xml, "processing"), "scale", value="1.0")
    ET.ElementTree(xml).write(runtime / "runtime.sumocfg", encoding="utf-8", xml_declaration=True)
    sim = json.loads((ROOT / cfg["reference_sim"]).read_text())
    sim.update(seed=cfg["seed"], name="h31b1_s31100", interval=cfg["step_seconds"],
               combined_file=str(runtime / "runtime.sumocfg"), dir=str(ROOT / "data"), scale=1., demand_scale=1.)
    save_new(runtime / "sim.json", sim); save_new(runtime / "world_flags.json", flags)
    save_new(runtime / "native_settings.json", {"planner": planner})
    protected: dict[str, bool] = {}
    for ref in cfg["protected_registrations"]:
        old = json.loads((ROOT / ref).read_text())
        for p, h in {**old["hashes"], **old.get("library_hashes", {})}.items():
            protected[ref + ":" + p] = digest(Path(p) if Path(p).is_absolute() else ROOT / p) == h
    sources = [SETTINGS, ROOT / cfg["protocol"], Path(__file__), ROOT / "scripts/audit_h31_current_feature_probe.py",
               ROOT / "tests/test_h31_current_features.py", ROOT / "scripts/run_h29_matched_harness.py",
               ROOT / "scripts/run_h29_movement_competition_smoke.py", ROOT / "scripts/check_h30_architecture.py",
               ROOT / "tests/test_h31_numerical_recovery2.py", ROOT / "tests/test_h31_numerical_recovery1.py",
               ROOT / "tests/test_h31_reference_constrained_variational.py",
               ROOT / cfg["network_file"], ROOT / cfg["route_file"], ROOT / cfg["reference_config"],
               ROOT / cfg["reference_sim"], ROOT / cfg["neutral_planner_settings"], ROOT / "environment.py"]
    for folder in ("utils/traffic", "agent", "world", "generator", "common", "trainer"):
        sources.extend((ROOT / folder).rglob("*.py"))
    modules = [importlib.import_module(n) for n in ("numpy", "torch", "scipy", "libsumo", "libsumo._libsumo", "traci")]
    libraries = {m.__file__: digest(Path(m.__file__)) for m in modules}
    banned = {"setRoute", "setRouteID", "rerouteTraveltime", "rerouteEffort", "changeTarget", "setSpeed",
              "slowDown", "setAcceleration", "changeLane", "saveState", "loadState"}
    guard = []
    for path in (Path(__file__), ROOT / "utils/traffic/h31_current_features.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in banned or ("features" in path.name and node.func.attr in {"getRoute", "getRouteID"}):
                    guard.append({"source": str(path.relative_to(ROOT)), "line": node.lineno, "call": node.func.attr})
    reg = {"registered_utc": stamp(), "settings": cfg,
           "hashes": {str(p.relative_to(ROOT)): digest(p) for p in set(sources)},
           "runtime_hashes": {str(p): digest(p) for p in runtime.rglob("*") if p.is_file()},
           "library_hashes": libraries, "protected_checks": protected, "source_guard_violations": guard,
           "simulation_scope": cfg["traffic_scope"], "traffic_policy_training_authorized": False}
    save_new(out / "registration.json", reg)
    if not all(protected.values()) or guard:
        atomic_status(runtime / "status.json", {"status": "FAIL_PRECONDITION", "pid": None})
        raise RuntimeError("protected hash/source guard failure; no simulation")
    test = subprocess.run([sys.executable, "-m", "unittest", "tests.test_h31_current_features",
                           "tests.test_h31_numerical_recovery2", "-v"], cwd=ROOT,
                          capture_output=True, text=True, timeout=cfg["fixture_timeout_seconds"])
    with (out / "software_tests.log").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(test.stdout + test.stderr)
    check_hashes(reg)
    status = "READY" if test.returncode == 0 else "FAIL_SOFTWARE"
    atomic_status(runtime / "status.json", {"status": status, "pid": None, "registered_utc": reg["registered_utc"]})
    save_new(out / "preparation.json", {"status": status, "returncode": test.returncode,
             "source_count": len(reg["hashes"]), "protected_checks": len(protected),
             "finished_utc": stamp(), "traffic_started": False})
    if test.returncode: raise RuntimeError("software fixtures failed; logs retained")
    return reg


def child(reg: dict) -> None:
    import numpy as np
    import torch
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from scripts.run_h29_matched_harness import tick_record
    from scripts.run_h29_movement_competition_smoke import weight_hash
    from utils.traffic.h29_baseline_adapters import NeutralNetworkAdapter
    from utils.traffic.h29_common_interval import NativeIntervalRewards
    from utils.traffic.h31_current_features import collect_node
    from utils.traffic.reference_constrained_variational import PhaseVariationalModel
    from world.world_sumo import World
    check_hashes(reg); cfg = reg["settings"]; runtime = Path(cfg["runtime_root"])
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.set_num_threads(1)
    flags = json.loads((runtime / "world_flags.json").read_text())
    Registry.mapping["world_mapping"]["yaml_setting"] = SimpleNamespace(param=flags)
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(runtime))
    world = World(str(runtime / "sim.json"), interface="libsumo")
    result = {"status": "RUNNING", "seed": cfg["seed"], "actual_ticks": 0, "complete_intervals": 0,
              "colliding_vehicle_ids": 0, "teleport_start_ids": 0, "route_type_errors": 0,
              "learning_updates": 0, "scope": "REFERENCE_ONLY_NOT_STUDENT_SAFETY_OR_EFFICACY"}
    static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
              for v in ET.parse(runtime / "inputs/traffic.rou.xml").getroot().findall("vehicle")}
    start = time.monotonic()
    try:
        world.reset(); world.subscribe(["lane_count", "lane_waiting_count", "lane_delay", "pressure"]); world._update_infos()
        if len(world.intersections) != cfg["intersections"]: raise ValueError("native node count changed")
        if not (world.only_signal_control and world.disable_route_guidance and not world.ev_enable
                and world.emv_preemption is None and not world.is_behavior_reward_enabled()):
            raise ValueError("signal-only boundary failed")
        adapter = NeutralNetworkAdapter(world, json.loads((runtime / "native_settings.json").read_text())["planner"])
        adapter.reset(False)
        torch.manual_seed(cfg["seed"]); neutral = PhaseVariationalModel(behavior_enabled=False)
        torch.manual_seed(cfg["seed"]); behavior = PhaseVariationalModel(behavior_enabled=True)
        initial = [weight_hash(m) for m in (neutral, behavior)]
        if initial[0] != initial[1]: raise ValueError("initial model bytes unequal")
        result["initial_weight_hashes"] = initial
        result["boundaries"] = {"only_signal_control": world.only_signal_control,
             "disable_guidance": world.disable_route_guidance, "disable_reroute": flags["disable_reroute"],
             "disable_dynamic_assignment": flags["disable_dynamic_assignment"], "behavior_reward_disabled": not world.is_behavior_reward_enabled()}
        generators = [CustomRewardGenerator(world, i, "scheme_a") for i in world.intersections]
        with (runtime / "observations.jsonl").open("x", encoding="utf-8") as obslog, \
                (runtime / "ticks.jsonl").open("x", encoding="utf-8") as ticklog:
            for decision in range(int(cfg["seconds"] / cfg["step_seconds"] / cfg["action_ticks"])):
                raw = [collect_node(world.eng, i, cfg["style_types"], cfg["storage_vehicle_metres"]) for i in world.intersections]
                x = torch.tensor([r["common"] for r in raw], dtype=torch.float32)
                b = torch.tensor([r["style"] for r in raw], dtype=torch.float32)
                mask = torch.tensor([r["label_available"] for r in raw], dtype=torch.bool)
                with torch.no_grad():
                    n = neutral(x); h = behavior(x, b, mask)
                if not all(torch.equal(a, c) for a, c in zip(n, h)): raise ValueError("initial live outputs differ")
                actions, context = adapter.act()
                if len(actions) != 16 or any(a not in i.phases for a, i in zip(actions, world.intersections)):
                    raise ValueError("illegal native action")
                accumulator = NativeIntervalRewards(16, cfg["action_ticks"])
                for tick in range(cfg["action_ticks"]):
                    world.step(actions)
                    row = tick_record(world, generators)
                    row.update(decision=decision, interval_tick=tick,
                        phases_after={i.id: {"state": world.eng.trafficlight.getRedYellowGreenState(i.id),
                          "target": i._strict_transition_target, "green": i._strict_green_action,
                          "age": i.current_phase_time} for i in world.intersections})
                    row["collisions"] = list(world.eng.simulation.getCollidingVehiclesIDList())
                    row["teleports"] = list(world.eng.simulation.getStartingTeleportIDList())
                    row["route_type_guards"] = {v: {"edges": list(world.eng.vehicle.getRoute(v)), "type": world.eng.vehicle.getTypeID(v)}
                                                for v in world.eng.vehicle.getIDList()}
                    errors = sum((v not in static or item["edges"] != static[v][0] or item["type"] != static[v][1])
                                 for v, item in row["route_type_guards"].items())
                    result["route_type_errors"] += errors
                    result["colliding_vehicle_ids"] += len(row["collisions"]); result["teleport_start_ids"] += len(row["teleports"])
                    accumulator.add([r["actual_reward"] for r in row["reward_raw"]])
                    ticklog.write(json.dumps(row, allow_nan=False) + "\n"); ticklog.flush()
                    result["actual_ticks"] += 1
                    if errors or row["collisions"] or row["teleports"]:
                        raise RuntimeError("necessary safety/route/type gate failed; no retry")
                interval = accumulator.mean().tolist()
                obslog.write(json.dumps({"decision": decision, "raw": raw, "actions": actions,
                    "reference_context": context, "interval_mean_reward": interval,
                    "initial_logits": n[0].tolist(), "initial_returns": n[1].tolist(),
                    "initial_outputs_identical": True, "weight_hashes": initial,
                    "learning_updates": 0}, allow_nan=False) + "\n"); obslog.flush()
                result["complete_intervals"] += 1
                atomic_status(runtime / "status.json", {"status": "RUNNING", "pid": os.getpid(), "last_decision": decision + 1, "time": row["time"]})
                print(f"[{stamp()}] h31b1_s31100 decision={decision+1} time={row['time']} updates=0", flush=True)
        result["final_weight_hashes"] = [weight_hash(m) for m in (neutral, behavior)]
        if result["final_weight_hashes"] != initial: raise ValueError("reference probe changed learned weights")
        result.update(status="RAW_COMPLETED_AUDIT_PENDING", finished_utc=stamp(),
            native_phase_states={i.id: [p.state for p in i.green_phases] for i in world.intersections},
            completed_trips=len(world.vehicles), unfinished_vehicle_ids=list(world.eng.vehicle.getIDList()),
            travel_time_completed_only=float(np.mean(list(world.vehicles.values()))) if world.vehicles else None,
            wall_seconds=time.monotonic() - start)
        save_new(runtime / "result.json", result)
    except BaseException as exc:
        result.update(status="FAILED_ENGINEERING", exception_type=type(exc).__name__, exception=str(exc),
                      finished_utc=stamp(), wall_seconds=time.monotonic() - start)
        save_new(runtime / "partial_result.json", result)
        raise
    finally:
        world.eng.close()


def run(reg: dict) -> dict:
    import fcntl
    check_hashes(reg); cfg = reg["settings"]; runtime, out = Path(cfg["runtime_root"]), ROOT / cfg["output_root"]
    with (runtime / ".controller.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = json.loads((runtime / "status.json").read_text())
        if status["status"] != "READY": raise RuntimeError("already claimed/failed/raw complete; no duplicate simulation")
        atomic_status(runtime / "status.json", {"status": "CLAIMED", "controller_pid": os.getpid(), "start_time": stamp()})
        with (runtime / "run.log").open("x", encoding="utf-8") as log:
            process = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--child"], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, timeout=cfg["wall_timeout_seconds"],
                       env=dict(os.environ, SUMO_HOME="/usr/share/sumo"))
        synchronized = {}
        for source in runtime.rglob("*"):
            if not source.is_file() or source.name == ".controller.lock": continue
            destination = out / "runtime_receipts" / source.relative_to(runtime)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists(): raise RuntimeError("exclusive output receipt already exists")
            shutil.copy2(source, destination)
            synchronized[str(destination.relative_to(ROOT))] = digest(destination)
            if digest(destination) != digest(source): raise RuntimeError("output copy hash mismatch")
        save_new(out / "sync_manifest.json", {"finished_utc": stamp(), "hashes": synchronized, "child_returncode": process.returncode})
        check_hashes(reg)
        audit = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/audit_h31_current_feature_probe.py")], cwd=ROOT, text=True, capture_output=True)
        with (out / "audit.log").open("x", encoding="utf-8") as stream: stream.write(audit.stdout + audit.stderr)
        result = {"child_returncode": process.returncode, "audit_returncode": audit.returncode,
                  "status": "COMPLETED" if process.returncode == 0 and audit.returncode == 0 else "FAILED",
                  "finished_utc": stamp(), "policy_training_started": False}
        atomic_status(runtime / "status.json", result); save_new(out / "controller_result.json", result)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true"); mode.add_argument("--run", action="store_true"); mode.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.prepare: result = prepare(); print(json.dumps({"registered_utc": result["registered_utc"], "scope": result["simulation_scope"]}))
    else:
        cfg = json.loads(SETTINGS.read_text()); reg = json.loads((ROOT / cfg["output_root"] / "registration.json").read_text())
        if args.child: child(reg)
        else:
            result = run(reg); print(json.dumps(result))
            if result["status"] != "COMPLETED": raise SystemExit(1)


if __name__ == "__main__": main()
