"""Registered single fresh all16 evaluation interface probe; no fitting."""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import fcntl
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h32_architecture import digest, save_new, stamp, verify
from scripts.run_h31_current_feature_probe import atomic_status

SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_native_probe_v1.json"


def serial(value: object) -> object:
    if isinstance(value, dict): return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [serial(v) for v in value]
    if hasattr(value, "detach"): return value.detach().cpu().tolist()
    if hasattr(value, "tolist"): return value.tolist()
    return value


def frozen(reg: dict) -> None:
    verify(reg)
    for path, expected in reg["runtime_hashes"].items():
        if digest(Path(path)) != expected: raise RuntimeError("actual runtime/input changed: " + path)


def actual_configuration(cfg: dict, reference: dict, runtime: Path) -> tuple[dict, dict, dict]:
    if (cfg["seed"] != 32101 or (cfg["seconds"], cfg["step_seconds"], cfg["action_ticks"]) != (300, .5, 20)
            or cfg["max_parallel"] != 1 or cfg["execution_device"] != "cpu"
            or any(cfg[k] for k in ("policy_training_authorized", "screen_authorized", "formal_authorized"))):
        raise ValueError("fresh engineering-only budget changed")
    if (reference["model"]["update_interval"], reference["model"]["batch_size"], reference["model"]["ppo_epochs"]) != (1024, 64, 4):
        raise ValueError("native PPO budget changed")
    flags = deepcopy(reference["world"])
    flags.update(seed=cfg["seed"], only_signal_control=True, disable_route_guidance=True,
        disable_reroute=True, disable_dynamic_assignment=True, disable_emv_injection=True,
        disable_emv_preemption=True, strict_signal_transition=True,
        strict_yellow_duration_seconds=cfg["yellow_seconds"], safety_diagnostics_enabled=True,
        behavior_data={"enabled": False}, behavior_state={"enabled": False},
        behavior_reward={"enabled": False}, emv_preemption="none")
    sim = json.loads((ROOT / cfg["reference_sim"]).read_text())
    sim.update(seed=cfg["seed"], name="h32b2_s32101", interval=.5, dir=str(ROOT / "data"),
               combined_file=str(runtime / "runtime.sumocfg"), scale=1., demand_scale=1.)
    return flags, sim, {"model": reference["model"], "trainer": reference["trainer"]}


def prepare() -> dict:
    import numpy as np
    import torch
    import yaml
    cfg = json.loads(SETTINGS.read_text())
    software = json.loads((ROOT / cfg["software_review"]).read_text())
    if software["status"] != "SOURCE_INTERFACE_PASS" or software["checks_failed"]:
        raise RuntimeError("source interface gate not passed")
    prior = json.loads((ROOT / cfg["software_registration"]).read_text()); verify(prior)
    out, runtime = ROOT / cfg["output_root"], Path(cfg["runtime_root"])
    out.mkdir(parents=True, exist_ok=False); runtime.mkdir(parents=True, exist_ok=False)
    inputs = runtime / "inputs"; inputs.mkdir()
    for key, name in (("network_file", "network.net.xml"), ("route_file", "traffic.rou.xml")):
        shutil.copy2(ROOT / cfg[key], inputs / name)
        if digest(ROOT / cfg[key]) != digest(inputs / name): raise RuntimeError("copied input SHA mismatch")
    reference = yaml.safe_load((ROOT / cfg["reference_config"]).read_text())
    flags, sim, native = actual_configuration(cfg, reference, runtime)
    xml = ET.Element("configuration"); data = ET.SubElement(xml, "input")
    ET.SubElement(data, "net-file", value=str(inputs / "network.net.xml"))
    ET.SubElement(data, "route-files", value=str(inputs / "traffic.rou.xml"))
    ET.SubElement(ET.SubElement(xml, "time"), "step-length", value="0.5")
    ET.SubElement(ET.SubElement(xml, "random_number"), "seed", value=str(cfg["seed"]))
    ET.SubElement(ET.SubElement(xml, "processing"), "scale", value="1.0")
    ET.ElementTree(xml).write(runtime / "runtime.sumocfg", encoding="utf-8", xml_declaration=True)
    for name, value in (("sim.json", sim), ("world_flags.json", flags), ("native_settings.json", native)):
        save_new(runtime / name, value)
    names = [SETTINGS, Path(__file__), ROOT / cfg["protocol"], ROOT / cfg["software_review"],
             ROOT / cfg["learner_settings"], ROOT / cfg["reference_config"], ROOT / cfg["reference_sim"],
             ROOT / cfg["network_file"], ROOT / cfg["route_file"], ROOT / "scripts/audit_h32_native_probe.py",
             ROOT / "tests/test_h32_native_probe_configuration.py", ROOT / "scripts/audit_h31_current_feature_probe.py",
             ROOT / "scripts/run_h29_matched_harness.py", ROOT / "scripts/run_h31_current_feature_probe.py",
             ROOT / "environment.py"]
    for folder in ("utils/traffic", "agent", "world", "generator", "common", "trainer"):
        names.extend((ROOT / folder).rglob("*.py"))
    banned = {"setRoute", "setRouteID", "rerouteTraveltime", "rerouteEffort", "changeTarget", "setSpeed",
              "setAcceleration", "slowDown", "changeLane", "saveState", "loadState"}
    for path in (Path(__file__), ROOT / "utils/traffic/h32_on_policy_interface.py", ROOT / "utils/traffic/h31_current_features.py"):
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in banned
               for n in ast.walk(ast.parse(path.read_text()))): raise RuntimeError("forbidden mutation")
    modules = [importlib.import_module(n) for n in ("numpy", "torch", "yaml", "libsumo", "libsumo._libsumo", "traci")]
    reg = {"registered_utc": stamp(), "settings": cfg,
           "hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in set(names)},
           "protected_hashes": {**prior["protected_hashes"], **prior["hashes"], **prior["library_hashes"]},
           "library_hashes": {m.__file__: digest(Path(m.__file__)) for m in modules},
           "runtime_hashes": {str(p): digest(p) for p in runtime.rglob("*") if p.is_file()},
           "traffic_ticks_budget": 600, "traffic_updates_budget": 0}
    frozen(reg); save_new(out / "registration.json", reg)
    test = subprocess.run([sys.executable, "-m", "unittest", "tests.test_h32_native_probe_configuration", "-v"],
                          cwd=ROOT, capture_output=True, text=True, timeout=cfg["fixture_timeout_seconds"])
    with (out / "configuration_tests.log").open("x", encoding="utf-8") as stream: stream.write(test.stdout + test.stderr)
    frozen(reg)
    atomic_status(runtime / "status.json", {"status": "READY" if not test.returncode else "FAIL_SOURCE", "pid": None})
    save_new(out / "preparation.json", {"returncode": test.returncode, "finished_utc": stamp(), "traffic_started": False})
    if test.returncode: raise RuntimeError("native configuration source gate failed")
    return reg


def child(reg: dict) -> None:
    import numpy as np
    import torch
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from scripts.run_h29_matched_harness import tick_record
    from utils.traffic.h29_baseline_adapters import configure_registry
    from utils.traffic.h32_native_ppo_boundary import BoundaryAwareNativePPO
    from utils.traffic.h32_on_policy_interface import (NativeDimensionNetwork, OnPolicyNativeAdapter,
        initialize_from_native, model_hash, phase_style_view)
    from world.world_sumo import World
    frozen(reg); cfg = reg["settings"]; runtime = Path(cfg["runtime_root"])
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"]); torch.set_num_threads(1)
    flags = json.loads((runtime / "world_flags.json").read_text())
    Registry.mapping["world_mapping"]["yaml_setting"] = SimpleNamespace(param=flags)
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(runtime))
    native = json.loads((runtime / "native_settings.json").read_text()); configure_registry(native["model"], native["trainer"])
    world = World(str(runtime / "sim.json"), interface="libsumo")
    result = {"status": "RUNNING", "seed": cfg["seed"], "actual_ticks": 0, "complete_intervals": 0,
              "traffic_updates": 0, "scope": "UNTRAINED_EVALUATION_INTERFACE_NOT_CONTROL_BENEFIT"}
    static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
              for v in ET.parse(runtime / "inputs/traffic.rou.xml").getroot().findall("vehicle")}
    started = time.monotonic()
    try:
        world.reset(); world.subscribe(["lane_count", "lane_waiting_count", "lane_delay", "pressure"]); world._update_infos()
        agents = [BoundaryAwareNativePPO(world, i) for i in range(16)]
        for a in agents:
            a.device = torch.device("cpu"); a.actor.cpu(); a.critic.cpu()
            if a.stay_bonus != 0 or a.reward_scale != 1: raise ValueError("native reward changed")
        dims = [a.ob_length for a in agents]
        neutral = NativeDimensionNetwork(dims); initialize_from_native(neutral, agents)
        behavior = NativeDimensionNetwork(dims, behavior_enabled=True); behavior.load_state_dict(neutral.state_dict())
        permutation = NativeDimensionNetwork(dims, behavior_enabled=True); permutation.load_state_dict(neutral.state_dict())
        initial = [model_hash(m) for m in (neutral, behavior, permutation)]
        if len(set(initial)) != 1: raise ValueError("initial candidate model bytes differ")
        torch.save(neutral.state_dict(), runtime / "initial_candidate.pt")
        torch.save([{"actor": a.actor.state_dict(), "critic": a.critic.state_dict()} for a in agents], runtime / "initial_native.pt")
        result.update(dimensions=dims, initial_weight_hashes=initial,
            native_phase_states={i.id: [p.state for p in i.green_phases] for i in world.intersections},
            boundaries={"signal_only": world.only_signal_control, "no_guidance": world.disable_route_guidance,
                "no_reroute": flags["disable_reroute"], "no_assignment": flags["disable_dynamic_assignment"],
                "no_ev": not world.ev_enable and world.emv_preemption is None,
                "no_behavior_reward": not world.is_behavior_reward_enabled()})
        if not all(result["boundaries"].values()): raise ValueError("only-signal boundary failed")
        learner_cfg = json.loads((ROOT / cfg["learner_settings"]).read_text())
        adapter = OnPolicyNativeAdapter(world, agents, neutral, learner_cfg, cfg["style_types"],
                                        update_generator=torch.Generator().manual_seed(cfg["seed"]))
        permutation_rng = torch.Generator().manual_seed(cfg["seed"])
        adapter.reset(training=False, episode=0)
        generators = [CustomRewardGenerator(world, i, "scheme_a") for i in world.intersections]
        def snapshot() -> dict:
            frame = deepcopy(adapter.frame)
            frame["native_lane_order"] = [deepcopy(a.ob_generator.lanes) for a in agents]
            frame["detector_counts"] = {lane: i.full_observation[lane]["lane_count"]
                for i in world.intersections for road in i.in_roads for lane in i.road_lane_mapping[road]}
            ps, pm, labels = phase_style_view(frame["raw_behavior"], permutation_generator=permutation_rng)
            with torch.no_grad():
                pa = neutral(frame["physical"], frame["shares"], frame["available"])
                bh = behavior(frame["physical"], frame["shares"], frame["available"])
                perm = permutation(frame["physical"], ps, pm)
            if not all(torch.equal(x, y) for x, y in zip(pa, bh)) or not all(torch.equal(x, y) for x, y in zip(pa, perm)):
                raise ValueError("initial live outputs differ")
            frame.update(logits=pa[0], values=pa[1], permutation_shares=ps,
                         permutation_available=pm, permutation_manifest=labels)
            return frame
        current = snapshot()
        with (runtime / "frames.jsonl").open("x", encoding="utf-8") as frames, \
                (runtime / "intervals.jsonl").open("x", encoding="utf-8") as intervals, \
                (runtime / "ticks.jsonl").open("x", encoding="utf-8") as ticks:
            frames.write(json.dumps(serial(current), allow_nan=False) + "\n")
            for decision in range(30):
                actions = adapter.act().tolist()
                native_actions = [int(a.get_action(a.get_ob(), a.get_phase(), test=True)[0]) for a in agents]
                if actions != native_actions: raise ValueError("native initialization/action mapping mismatch")
                rows = []
                for tick in range(20):
                    world.step(actions); row = tick_record(world, generators)
                    row["native_agent_rewards"] = [float(np.asarray(a.get_reward()).reshape(-1)[0]) for a in agents]
                    row.update(decision=decision, interval_tick=tick,
                        phases_after={i.id: {"state": world.eng.trafficlight.getRedYellowGreenState(i.id),
                            "target": i._strict_transition_target, "green": i._strict_green_action,
                            "age": i.current_phase_time} for i in world.intersections},
                        collisions=list(world.eng.simulation.getCollidingVehiclesIDList()),
                        teleports=list(world.eng.simulation.getStartingTeleportIDList()),
                        route_type_guards={v: {"edges": list(world.eng.vehicle.getRoute(v)), "type": world.eng.vehicle.getTypeID(v)}
                                           for v in world.eng.vehicle.getIDList()})
                    ticks.write(json.dumps(row, allow_nan=False) + "\n"); ticks.flush(); rows.append(row); result["actual_ticks"] += 1
                    if row["collisions"] or row["teleports"] or any(v not in static or (g["edges"], g["type"]) != static[v]
                            for v, g in row["route_type_guards"].items()): raise RuntimeError("LIVE_SAFETY_ROUTE_TYPE_FAILURE")
                receipt = adapter.observe(rows, truncated=decision == 29)
                nxt = snapshot()
                intervals.write(json.dumps({"decision": decision, "actions": actions, "native_actions": native_actions,
                    "receipt": receipt, "source_weight_sha": initial[0], "next_values": serial(nxt["values"])}, allow_nan=False) + "\n")
                intervals.flush(); frames.write(json.dumps(serial(nxt), allow_nan=False) + "\n"); frames.flush()
                current = nxt; result["complete_intervals"] += 1
                atomic_status(runtime / "status.json", {"status": "RUNNING", "pid": os.getpid(), "decision": decision + 1, "time": rows[-1]["time"]})
                print(f"[{stamp()}] h32b2_s32101 decision={decision+1}/30 time={rows[-1]['time']} updates=0", flush=True)
        result.update(status="RAW_COMPLETED_AUDIT_PENDING", finished_utc=stamp(), wall_seconds=time.monotonic() - started,
            final_weight_hashes=[model_hash(m) for m in (neutral, behavior, permutation)],
            optimizer_state_entries=[len(adapter.actor.state), len(adapter.critic.state)], buffer_rows=len(adapter.buffer.records),
            completed_trips=len(world.vehicles), unfinished_vehicle_ids=list(world.eng.vehicle.getIDList()),
            travel_time_completed_only=float(np.mean(list(world.vehicles.values()))) if world.vehicles else None)
        save_new(runtime / "result.json", result)
    except BaseException as exc:
        result.update(status="FAILED", exception_type=type(exc).__name__, exception=str(exc),
                      finished_utc=stamp(), wall_seconds=time.monotonic() - started)
        save_new(runtime / "partial_result.json", result); raise
    finally:
        world.eng.close()


def run(reg: dict) -> dict:
    frozen(reg); cfg = reg["settings"]; runtime, out = Path(cfg["runtime_root"]), ROOT / cfg["output_root"]
    with (runtime / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if json.loads((runtime / "status.json").read_text())["status"] != "READY": raise RuntimeError("already claimed/failed; no duplicate launch")
        atomic_status(runtime / "status.json", {"status": "CLAIMED", "controller_pid": os.getpid(), "started_utc": stamp()})
        with (runtime / "run.log").open("x", encoding="utf-8") as log:
            try:
                process = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--child"], cwd=ROOT, stdout=log,
                    stderr=subprocess.STDOUT, timeout=cfg["wall_timeout_seconds"],
                    env=dict(os.environ, SUMO_HOME="/usr/share/sumo", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            except subprocess.TimeoutExpired as exc:
                save_new(runtime / "controller_exception.json", {"type": type(exc).__name__, "finished_utc": stamp()})
                process = SimpleNamespace(returncode=124)
        synced = {}
        for path in runtime.rglob("*"):
            if not path.is_file() or path.name == "controller.lock": continue
            destination = out / "runtime_receipts" / path.relative_to(runtime); destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists(): raise RuntimeError("output already exists")
            shutil.copy2(path, destination)
            if digest(path) != digest(destination): raise RuntimeError("synchronized output SHA mismatch")
            synced[destination.relative_to(ROOT).as_posix()] = digest(destination)
        save_new(out / "sync_manifest.json", {"hashes": synced, "child_returncode": process.returncode, "finished_utc": stamp()})
        frozen(reg)
        audit = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/audit_h32_native_probe.py"), "--audit"],
            cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, SUMO_HOME="/usr/share/sumo"), timeout=300)
        with (out / "audit.log").open("x", encoding="utf-8") as log: log.write(audit.stdout + audit.stderr)
        result = {"status": "COMPLETED" if process.returncode == audit.returncode == 0 else "FAILED",
                  "child_returncode": process.returncode, "audit_returncode": audit.returncode, "finished_utc": stamp()}
        atomic_status(runtime / "status.json", result); save_new(out / "controller_result.json", result); return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("prepare", "run", "child"): mode.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.prepare:
        reg = prepare(); print(json.dumps({"registered_utc": reg["registered_utc"], "traffic_started": False}))
    else:
        cfg = json.loads(SETTINGS.read_text()); reg = json.loads((ROOT / cfg["output_root"] / "registration.json").read_text())
        if args.child: child(reg)
        else:
            receipt = run(reg); print(json.dumps(receipt))
            if receipt["status"] != "COMPLETED": raise SystemExit(1)
