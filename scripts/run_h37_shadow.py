"""Registered fresh current-response shadow measurement; native signals only."""
from __future__ import annotations

import argparse
import ast
import fcntl
import gzip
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
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h33_live_gate import atomic_status, digest, save_new, serial, stamp, verify, weights


def prepare(stage: str) -> dict[str, Any]:
    import yaml
    settings = ROOT / f"experiments/h37-individual-response-exclusion/settings_{stage}_v1.json"
    cfg = json.loads(settings.read_text())
    expected = ([37100], 300) if stage == "live_smoke" else ([37101, 37102], 1800)
    if (cfg["seeds"], cfg["seconds"]) != expected or (cfg["step_seconds"], cfg["action_ticks"], cfg["max_parallel"]) != (.5, 20, 1):
        raise ValueError("actual registered budget changed")
    if any(cfg[k] for k in ("rl_training_authorized", "fit_authorized", "closed_loop_authorized", "formal_authorized")):
        raise ValueError("only measurement authorized")
    source = ROOT / cfg["source_output"]
    if json.loads((source / "source_result.json").read_text())["status"] != "SOURCE_PASS":
        raise ValueError("H37 source gate required")
    previous = json.loads((source / "registration.json").read_text())
    protected = dict(previous["protected_hashes"])
    protected.update(previous["source_hashes"])
    protected.update(previous["library_hashes"])
    for name in ("source_result.json", "registration.json"):
        protected[str((source / name).relative_to(ROOT))] = digest(source / name)
    if stage == "validation":
        prior = ROOT / "outputs/behavior_signal_summary/dbh_h37/live_smoke_v1/controller_result.json"
        if json.loads(prior.read_text())["status"] != "SHADOW_SMOKE_PASS":
            raise ValueError("complete independently qualified fresh smoke required")
        protected[str(prior.relative_to(ROOT))] = digest(prior)
        prior_reg = json.loads(prior.with_name("registration.json").read_text())
        for group in ("hashes", "protected_hashes", "library_hashes"):
            protected.update(prior_reg[group])
    for name, sha in protected.items():
        if digest(Path(name) if name.startswith("/") else ROOT / name) != sha:
            raise RuntimeError("protected input changed:" + name)
    output, runtime = ROOT / cfg["output_root"], Path(cfg["runtime_root"])
    output.mkdir(parents=True, exist_ok=False)
    runtime.mkdir(parents=True, exist_ok=False)
    reference = yaml.safe_load((ROOT / cfg["reference_config"]).read_text())
    collector = yaml.safe_load((ROOT / cfg["native_collector_config"]).read_text())
    if collector["model"]["t_fixed"] != 30:
        raise ValueError("native collector settings changed")
    for seed in cfg["seeds"]:
        folder = runtime / str(seed)
        folder.mkdir()
        (folder / "inputs").mkdir()
        for key, target in (("network_file", "network.net.xml"), ("route_file", "traffic.rou.xml")):
            shutil.copy2(ROOT / cfg[key], folder / "inputs" / target)
            if digest(ROOT / cfg[key]) != digest(folder / "inputs" / target):
                raise RuntimeError("input synchronization hash mismatch")
        xml = ET.Element("configuration")
        inputs = ET.SubElement(xml, "input")
        ET.SubElement(inputs, "net-file", value=str(folder / "inputs/network.net.xml"))
        ET.SubElement(inputs, "route-files", value=str(folder / "inputs/traffic.rou.xml"))
        ET.SubElement(ET.SubElement(xml, "time"), "step-length", value="0.5")
        ET.SubElement(ET.SubElement(xml, "random_number"), "seed", value=str(seed))
        ET.SubElement(ET.SubElement(xml, "processing"), "scale", value="1.0")
        ET.ElementTree(xml).write(folder / "runtime.sumocfg", encoding="utf-8", xml_declaration=True)
        flags = dict(reference["world"])
        flags.update(seed=seed, only_signal_control=True, disable_route_guidance=True, disable_reroute=True,
            disable_dynamic_assignment=True, disable_emv_injection=True, disable_emv_preemption=True,
            strict_signal_transition=True, strict_yellow_duration_seconds=3., safety_diagnostics_enabled=True,
            no_warning=False, behavior_data={"enabled": False}, behavior_state={"enabled": False},
            behavior_reward={"enabled": False}, emv_preemption="none")
        sim = json.loads((ROOT / cfg["reference_sim"]).read_text())
        sim.update(seed=seed, name=f"h37_shadow_{seed}", interval=.5, dir=str(ROOT / "data"),
                   combined_file=str(folder / "runtime.sumocfg"), scale=1., demand_scale=1., no_warning=False)
        save_new(folder / "flags.json", flags)
        save_new(folder / "sim.json", sim)
        save_new(folder / "native.json", {"model": dict(reference["model"], t_min=10, t_fixed=30), "trainer": reference["trainer"]})
    files = [settings, Path(__file__), ROOT / cfg["protocol"], ROOT / cfg["network_file"], ROOT / cfg["route_file"],
             ROOT / cfg["reference_config"], ROOT / cfg["reference_sim"], ROOT / cfg["native_collector_config"],
             ROOT / "scripts/audit_h37_shadow.py", ROOT / "tests/test_individual_response_exclusion.py", ROOT / "tests/test_h37_shadow.py",
             ROOT / "scripts/run_h33_live_gate.py", ROOT / "scripts/audit_h33_live_gate.py",
             ROOT / "scripts/audit_h36_live_smoke.py", ROOT / "environment.py"]
    for folder in ("utils/traffic", "agent", "world", "common", "generator", "trainer"):
        files.extend((ROOT / folder).rglob("*.py"))
    banned = {"setRoute", "setRouteID", "rerouteTraveltime", "rerouteEffort", "changeTarget", "setSpeed", "setAcceleration",
              "changeLane", "saveState", "loadState", "getLoadedIDList", "getFollowSpeed", "getStopSpeed"}
    for path in (Path(__file__), ROOT / "utils/traffic/individual_response_exclusion.py"):
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in banned for n in ast.walk(ast.parse(path.read_text()))):
            raise RuntimeError("forbidden mutation or simulator oracle")
    modules = [importlib.import_module(n) for n in ("numpy", "torch", "yaml", "libsumo", "libsumo._libsumo", "traci")]
    reg = {"registered_utc": stamp(), "stage": stage, "settings": cfg,
           "hashes": {str(p.relative_to(ROOT)): digest(p) for p in set(files)},
           "protected_hashes": protected, "library_hashes": {m.__file__: digest(Path(m.__file__)) for m in modules},
           "runtime_hashes": {str(p): digest(p) for p in runtime.rglob("*") if p.is_file()},
           "traffic_tick_budget": len(cfg["seeds"]) * cfg["seconds"] * 2, "fit_and_rl_update_budget": 0}
    save_new(output / "registration.json", reg)
    verify(reg)
    tests = subprocess.run([sys.executable, "-m", "unittest", "tests.test_individual_response_exclusion", "tests.test_h37_shadow", "-v"],
                           cwd=ROOT, capture_output=True, text=True, timeout=180)
    (output / "source_tests.log").write_text(tests.stdout + tests.stderr)
    save_new(output / "preparation.json", {"test_code": tests.returncode, "traffic_started": False, "finished_utc": stamp()})
    verify(reg)
    atomic_status(runtime / "status.json", {"status": "READY" if not tests.returncode else "SOURCE_FAIL"})
    if tests.returncode:
        raise RuntimeError("source tests failed; traffic not started")
    return reg


def current_tick(world: Any, layout: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    from utils.traffic.h33_causal_telemetry import NativeMovement, collect_tick
    typed = [NativeMovement(**dict(m, service=tuple(m["service"]), protected=tuple(m["protected"]))) for m in layout]
    tick = collect_tick(world.eng, typed, cfg["style_types"], world.intersections)
    for vehicle, r in tick["vehicles"].items():
        r["response"] = {"accel": float(world.eng.vehicle.getAccel(vehicle)),
                         "max_speed": float(world.eng.vehicle.getMaxSpeed(vehicle))}
        r["speed_factor"] = float(world.eng.vehicle.getSpeedFactor(vehicle))
        r["allowed_speed"] = float(world.eng.vehicle.getAllowedSpeed(vehicle))
    return tick


def child(reg: dict[str, Any], seed: int) -> None:
    import numpy as np
    import torch
    from agent.ppo import PPOAgent
    from common.registry import Registry
    from utils.traffic.individual_collection_fixedtime import NativeFixedTimeCollector
    from utils.traffic.h33_causal_telemetry import incoming_metrics, runtime_layout
    from utils.traffic.individual_response_exclusion import observed_crossings, shadow_rows
    from world.world_sumo import World
    cfg = reg["settings"]
    runtime = Path(cfg["runtime_root"]) / str(seed)
    claim = json.loads((runtime / "status.json").read_text())
    if claim["status"] != "CLAIMED" or claim["controller_pid"] != os.getppid():
        raise RuntimeError("no exclusive registered claim")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    Registry.mapping["world_mapping"]["yaml_setting"] = SimpleNamespace(param=json.loads((runtime / "flags.json").read_text()))
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(runtime))
    native = json.loads((runtime / "native.json").read_text())
    result = {"status": "RUNNING", "seed": seed, "ticks": 0, "complete_windows": 0, "rl_updates": 0, "fit_updates": 0}
    atomic_status(runtime / "status.json", dict(result, pid=os.getpid(), started_utc=stamp()))
    started, world = time.monotonic(), None
    try:
        world = World(str(runtime / "sim.json"), interface="libsumo")
        world.reset()
        world.subscribe(["lane_count", "lane_waiting_count", "pressure"])
        controller = NativeFixedTimeCollector(world, native["model"], native["trainer"])
        controller.reset(False)
        observers = [PPOAgent(world, i) for i in range(16)]
        world._update_infos()
        if not world.only_signal_control or world.is_behavior_reward_enabled() or any(a.reward_scale != 1 or a.stay_bonus != 0 for a in observers):
            raise RuntimeError("native signal/reward boundary changed")
        original = [weights(a.actor) + weights(a.critic) for a in observers]
        layout = serial(runtime_layout(world.eng, world.intersections))
        nodes = [i.id for i in world.intersections]
        greens = {i.id: [p.state for p in i.green_phases] for i in world.intersections}
        roads = {i.id: [i.road_lane_mapping[r] for r in i.in_roads] for i in world.intersections}
        out = {i.id: [i.road_lane_mapping[r] for r in i.out_roads] for i in world.intersections}
        save_new(runtime / "metadata.json", {"layout": layout, "node_order": nodes, "greens": greens, "roads": roads,
                  "out_roads": out, "initial_reward_observer_shas": original, "profile_scope": "PRIVILEGED_CONTROLLED_INPUT"})
        # Route/type records are guards only and never enter the shadow features.
        static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
                  for v in ET.parse(runtime / "inputs/traffic.rou.xml").getroot().findall("vehicle")}
        current = current_tick(world, layout, cfg)
        save_new(runtime / "initial_tick.json", current)
        with gzip.open(runtime / "raw.jsonl.gz", "xt", compresslevel=3) as raw, \
                gzip.open(runtime / "windows.jsonl.gz", "xt", compresslevel=3) as windows, \
                gzip.open(runtime / "window_results.jsonl.gz", "xt", compresslevel=3) as labels:
            for decision in range(cfg["seconds"] // 10):
                actions, _ = controller.act()
                frozen = shadow_rows(current, layout, nodes, greens, actions, seed, decision)
                windows.write(json.dumps(frozen, allow_nan=False) + "\n")
                windows.flush()
                events, rewards = [], []
                for tick in range(20):
                    before = current
                    world.step(actions)
                    current = current_tick(world, layout, cfg)
                    observed = observed_crossings(before, current, layout)
                    current.update(decision=decision, interval_tick=tick, actions=actions,
                        metrics=incoming_metrics(current, roads), detector_count=world.get_info("lane_count"),
                        detector_queue=world.get_info("lane_waiting_count"),
                        rewards=[float(np.asarray(a.get_reward()).reshape(-1)[0]) for a in observers],
                        collisions=list(world.eng.simulation.getCollidingVehiclesIDList()),
                        teleports=list(world.eng.simulation.getStartingTeleportIDList()),
                        departed=list(world.eng.simulation.getDepartedIDList()), arrived=list(world.eng.simulation.getArrivedIDList()),
                        route_type={v: {"route": list(world.eng.vehicle.getRoute(v)), "type": world.eng.vehicle.getTypeID(v)}
                                    for v in current["vehicles"]}, crossings=observed)
                    raw.write(json.dumps(current, allow_nan=False) + "\n")
                    raw.flush()
                    result["ticks"] += 1
                    events.extend(dict(e, time=current["time"]) for e in observed)
                    rewards.append(current["rewards"])
                    if current["collisions"] or current["teleports"] or any(v not in static or (r["route"], r["type"]) != static[v]
                                                                             for v, r in current["route_type"].items()):
                        raise RuntimeError("NATIVE_SAFETY_ROUTE_TYPE_FAILURE")
                labels.write(json.dumps({"decision": decision, "time": current["time"], "crossings": events,
                    "native20tick_rewards": np.asarray(rewards, np.float32).mean(axis=0).tolist()}, allow_nan=False) + "\n")
                labels.flush()
                result["complete_windows"] += 1
                atomic_status(runtime / "status.json", dict(result, pid=os.getpid(), time=current["time"]))
                if decision % 30 == 0:
                    print(f"[{stamp()}] H37 seed{seed} time={current['time']}/{cfg['seconds']} windows={result['complete_windows']} updates=0", flush=True)
        result["status"] = "RAW_COMPLETED_AUDIT_PENDING"
    except BaseException as exc:
        result.update(status="FAILED", exception_type=type(exc).__name__, exception=str(exc))
        print(f"[{stamp()}] H37 STOP {type(exc).__name__}: {exc}", flush=True)
    finally:
        result.update(finished_utc=stamp(), wall_seconds=time.monotonic() - started)
        if world is not None and "observers" in locals() and "original" in locals():
            result.update(unfinished_ids=list(world.eng.vehicle.getIDList()), completed_trips=len(world.vehicles),
                completed_only_travel_time=float(np.mean(list(world.vehicles.values()))) if world.vehicles else None,
                reward_observer_weights_unchanged=[weights(a.actor) + weights(a.critic) for a in observers] == original,
                optimizer_entries=[len(a.actor_opt.state) + len(a.critic_opt.state) for a in observers],
                buffer_rows=[len(a.buffer) for a in observers])
        if world is not None:
            world.eng.close()
        save_new(runtime / "result.json", result)
    raise SystemExit(0 if result["status"] == "RAW_COMPLETED_AUDIT_PENDING" else 1)


def run(reg: dict[str, Any]) -> None:
    cfg = reg["settings"]
    runtime, output = Path(cfg["runtime_root"]), ROOT / cfg["output_root"]
    with (runtime / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if json.loads((runtime / "status.json").read_text())["status"] != "READY":
            raise RuntimeError("already claimed/completed/failed; no retry")
        atomic_status(runtime / "status.json", {"status": "RUNNING", "controller_pid": os.getpid(), "started_utc": stamp()})
        env = dict(os.environ, SUMO_HOME="/usr/share/sumo", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
        reports = []
        for seed in cfg["seeds"]:
            folder = runtime / str(seed)
            atomic_status(folder / "status.json", {"status": "CLAIMED", "controller_pid": os.getpid(), "started_utc": stamp()})
            with (folder / "run.log").open("x") as log:
                result = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--stage", reg["stage"], "--child", str(seed)],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=cfg["run_timeout_seconds"])
            sync = {}
            for path in folder.rglob("*"):
                if path.is_file():
                    target = output / "runtime_receipts" / str(seed) / path.relative_to(folder)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
                    if digest(path) != digest(target):
                        raise RuntimeError("output synchronization SHA mismatch")
                    sync[str(target.relative_to(ROOT))] = digest(target)
            save_new(output / f"sync_manifest_{seed}.json", {"hashes": sync, "child_code": result.returncode})
            audit = subprocess.run([sys.executable, "scripts/audit_h37_shadow.py", "--stage", reg["stage"], "--seed", str(seed)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=cfg["audit_timeout_seconds"])
            (output / f"audit_{seed}.log").write_text(audit.stdout + audit.stderr)
            path = output / f"independent_audit_{seed}.json"
            report = json.loads(path.read_text()) if path.exists() else {"status": "AUDIT_ENGINEERING_ERROR"}
            reports.append(report)
            verify(reg)
            if result.returncode or audit.returncode or report["status"] != "PASS":
                break
        complete = len(reports) == len(cfg["seeds"]) and all(r["status"] == "PASS" for r in reports)
        gate = complete and all(r["individual_additional_correct"] >= 10 and r["additional_nodes"] >= 4
                               and r["individual_additional_correct"] > r["permutation_additional_correct"] for r in reports)
        status = "SHADOW_SMOKE_PASS" if complete and reg["stage"] == "live_smoke" else \
                 "SHADOW_LEVERAGE_PASS_REQUIRES_SEPARATE_ACTION_VALUE_REGISTRATION" if gate else \
                 "FAIL_REGISTERED_ACTION_LEVERAGE_GATE" if complete else "STOPPED_SHADOW_QUALIFICATION_FAILURE"
        final = {"status": status, "finished_utc": stamp(), "completed_audits": len(reports), "planned": len(cfg["seeds"]),
                 "seeds": cfg["seeds"], "summaries": reports, "control_gain_established": False, "fit_or_rl_updates": 0}
        save_new(output / "controller_result.json", final)
        atomic_status(runtime / "status.json", {k: v for k, v in final.items() if k != "summaries"})
        print(json.dumps({k: v for k, v in final.items() if k != "summaries"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("live_smoke", "validation"), default="live_smoke")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--child", type=int)
    args = parser.parse_args()
    if args.run == (args.child is not None):
        raise ValueError("choose new registered run or exclusively claimed child")
    if args.child is not None:
        cfg = json.loads((ROOT / f"experiments/h37-individual-response-exclusion/settings_{args.stage}_v1.json").read_text())
        child(json.loads((ROOT / cfg["output_root"] / "registration.json").read_text()), args.child)
    else:
        run(prepare(args.stage))
