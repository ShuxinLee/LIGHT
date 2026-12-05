"""H35 single bounded native FixedTime measurement; predictor protocol unchanged."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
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
sys.path.insert(0,str(ROOT))
from scripts.run_h33_live_gate import atomic_status, digest, save_new, serial, stamp, verify, weights

SETTINGS = ROOT / "experiments/h35-individual-arrival-release/settings_fixedtime_v1.json"


def actual_flags(cfg: dict[str, Any], reference: dict[str, Any], seed: int) -> dict[str, Any]:
    registered = [cfg["smoke_seed"],*cfg["train_seeds"],*cfg["calibration_seeds"],*cfg["holdout_seeds"]]
    if seed not in registered or cfg["collector"] != "native_fixedtime" or cfg["t_fixed"] != 30:
        raise ValueError("unregistered seed/collector")
    if (cfg["step_seconds"],cfg["action_ticks"],cfg["window_seconds"],cfg["intersections"],cfg["actions"],cfg["yellow_seconds"],cfg["t_min"],cfg["max_parallel"]) != (.5,20,10,16,4,3,10,2):
        raise ValueError("registered native budget changed")
    if any(cfg[k] for k in ("closed_loop_authorized","rl_training_authorized","formal_authorized")):
        raise ValueError("predictive protocol does not authorize policy fitting")
    flags = dict(reference["world"])
    flags.update(seed=seed,only_signal_control=True,disable_route_guidance=True,disable_reroute=True,
        disable_dynamic_assignment=True,disable_emv_injection=True,disable_emv_preemption=True,
        strict_signal_transition=True,strict_yellow_duration_seconds=3.,safety_diagnostics_enabled=True,
        no_warning=False,behavior_data={"enabled":False},behavior_state={"enabled":False},
        behavior_reward={"enabled":False},emv_preemption="none")
    return flags


def prepare() -> dict[str, Any]:
    import yaml
    cfg = json.loads(SETTINGS.read_text())
    output,runtime = ROOT/cfg["output_root"],Path(cfg["runtime_root"])
    source = ROOT/cfg["source_output"]
    if json.loads((source/"source_result.json").read_text())["status"] != "SOURCE_PASS":
        raise RuntimeError("causal source gate not passed")
    prior = json.loads((ROOT/cfg["prior_registration"]).read_text())
    verify(prior)
    source_reg = json.loads((source/"registration.json").read_text())
    protected = {name:sha for key in ("hashes","protected_hashes","library_hashes","runtime_hashes") for name,sha in prior[key].items()}
    protected.update(source_reg["source_hashes"])
    protected.update(source_reg["library_hashes"])
    failed = json.loads((ROOT/cfg["failed_registration"]).read_text())
    verify(failed)
    for key in ("hashes","protected_hashes","library_hashes","runtime_hashes"):
        protected.update(failed[key])
    disqualified = json.loads((ROOT/cfg["disqualified_collector_registration"]).read_text())
    verify(disqualified)
    for key in ("hashes","protected_hashes","library_hashes","runtime_hashes"):
        protected.update(disqualified[key])
    old_output=ROOT/disqualified["settings"]["output_root"]
    for path in [ROOT/cfg["disqualified_collector_registration"],old_output/"controller_result.json",*old_output.glob("s*/independent_audit.json"),*old_output.glob("s*/run_decision.json")]:
        protected[str(path.relative_to(ROOT))]=digest(path)
    for name in (cfg["failed_registration"],"outputs/behavior_signal_summary/dbh_h35/prediction_v1/controller_result.json",
                 "outputs/behavior_signal_summary/dbh_h35/prediction_v1/s35100/runtime_receipts/result.json",
                 "outputs/behavior_signal_summary/dbh_h35/prediction_v1/s35100/audit.log"):
        protected[name] = digest(ROOT/name)
    output.mkdir(parents=True,exist_ok=False)
    runtime.mkdir(parents=True,exist_ok=False)
    reference = yaml.safe_load((ROOT/cfg["reference_config"]).read_text())
    native_collector=yaml.safe_load((ROOT/cfg["native_collector_config"]).read_text())
    if native_collector["model"]["t_fixed"] != cfg["t_fixed"]:
        raise ValueError("native FixedTime setting changed")
    seeds = [cfg["smoke_seed"],*cfg["train_seeds"],*cfg["calibration_seeds"],*cfg["holdout_seeds"]]
    for seed in seeds:
        run = runtime/f"s{seed}"
        (run/"inputs").mkdir(parents=True)
        for key,name in (("network_file","network.net.xml"),("route_file","traffic.rou.xml")):
            shutil.copy2(ROOT/cfg[key],run/"inputs"/name)
            if digest(ROOT/cfg[key]) != digest(run/"inputs"/name):
                raise RuntimeError("immutable input copy mismatch")
        xml = ET.Element("configuration")
        data = ET.SubElement(xml,"input")
        ET.SubElement(data,"net-file",value=str(run/"inputs/network.net.xml"))
        ET.SubElement(data,"route-files",value=str(run/"inputs/traffic.rou.xml"))
        ET.SubElement(ET.SubElement(xml,"time"),"step-length",value="0.5")
        ET.SubElement(ET.SubElement(xml,"random_number"),"seed",value=str(seed))
        ET.SubElement(ET.SubElement(xml,"processing"),"scale",value="1.0")
        ET.ElementTree(xml).write(run/"runtime.sumocfg",encoding="utf-8",xml_declaration=True)
        sim = json.loads((ROOT/cfg["reference_sim"]).read_text())
        sim.update(seed=seed,name=f"h35_s{seed}",interval=.5,dir=str(ROOT/"data"),combined_file=str(run/"runtime.sumocfg"),scale=1.,demand_scale=1.,no_warning=False)
        save_new(run/"sim.json",sim)
        save_new(run/"flags.json",actual_flags(cfg,reference,seed))
        save_new(run/"native.json",{"model":dict(reference["model"],t_min=cfg["t_min"],t_fixed=cfg["t_fixed"]),"trainer":reference["trainer"]})
    files = [SETTINGS,Path(__file__),ROOT/cfg["protocol"],ROOT/cfg["design"],ROOT/cfg["reference_config"],
        ROOT/cfg["reference_sim"],ROOT/cfg["network_file"],ROOT/cfg["route_file"],
        ROOT/"scripts/audit_h35_prediction_fixedtime_v1.py",ROOT/"scripts/fit_h35_prediction_fixedtime_v1.py",ROOT/"scripts/audit_h33_live_gate.py",
        ROOT/"scripts/run_h33_live_gate.py",ROOT/"tests/test_h35_runtime_fixedtime_v1.py",ROOT/cfg["native_collector_config"],ROOT/"environment.py",source/"source_result.json",source/"source_independent_review.json"]
    for folder in ("utils/traffic","agent","world","common","generator","trainer"):
        files.extend((ROOT/folder).rglob("*.py"))
    banned = {"setRoute","setRouteID","rerouteTraveltime","rerouteEffort","changeTarget","setSpeed","setAcceleration","changeLane","saveState","loadState"}
    for path in (Path(__file__),ROOT/"utils/traffic/individual_arrival_release.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in banned:
                raise RuntimeError("forbidden simulator mutation")
    modules = [importlib.import_module(name) for name in ("numpy","torch","yaml","libsumo","libsumo._libsumo","traci","sklearn","sklearn.ensemble._hist_gradient_boosting.gradient_boosting","joblib")]
    libraries = {m.__file__:digest(Path(m.__file__)) for m in modules}
    hgb = Path(modules[-2].__file__).parent
    libraries.update({str(p):digest(p) for p in hgb.glob("*.so")})
    reg = {"registered_utc":stamp(),"settings":cfg,"hashes":{str(p.relative_to(ROOT)):digest(p) for p in set(files)},
        "protected_hashes":protected,"library_hashes":libraries,
        "runtime_hashes":{str(p):digest(p) for p in runtime.rglob("*") if p.is_file()},
        "traffic_tick_budget":18600,"rl_update_budget":0}
    save_new(output/"registration.json",reg)
    verify(reg)
    test = subprocess.run([sys.executable,"-m","unittest","tests.test_h35_runtime_fixedtime_v1","-v"],cwd=ROOT,capture_output=True,text=True,timeout=cfg["source_timeout_seconds"])
    (output/"runtime_tests.log").write_text(test.stdout+test.stderr)
    save_new(output/"preparation.json",{"test_code":test.returncode,"traffic_started":False,"finished_utc":stamp()})
    verify(reg)
    atomic_status(runtime/"status.json",{"status":"READY" if not test.returncode else "SOURCE_FAIL"})
    for seed in seeds:
        atomic_status(runtime/f"s{seed}"/"status.json",{"status":"READY"})
    if test.returncode:
        raise RuntimeError("runtime source fixtures failed; traffic not started")
    return reg


def snapshot(world: Any, layout: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    from utils.traffic.h33_causal_telemetry import collect_tick, NativeMovement
    typed_layout = [m if isinstance(m,NativeMovement) else NativeMovement(**m) for m in layout]
    raw = collect_tick(world.eng,typed_layout,cfg["style_types"],world.intersections)
    for vehicle,row in raw["vehicles"].items():
        row["acceleration"] = float(world.eng.vehicle.getAcceleration(vehicle))
        leader = world.eng.vehicle.getLeader(vehicle,cfg["feature_radius_m"])
        row["leader"] = {"id":leader[0],"gap":float(leader[1]),"speed":float(world.eng.vehicle.getSpeed(leader[0]))} if leader and leader[0] else None
    return raw


def child(reg: dict[str, Any], seed: int) -> None:
    import numpy as np
    import torch
    from agent.ppo import PPOAgent
    from common.registry import Registry
    from utils.traffic.individual_collection_fixedtime import NativeFixedTimeCollector
    from utils.traffic.h33_causal_telemetry import incoming_metrics, runtime_layout
    from utils.traffic.individual_arrival_release import current_rows, permuted_styles, FixedWindowLabels
    from world.world_sumo import World
    cfg = reg["settings"]
    runtime = Path(cfg["runtime_root"])/f"s{seed}"
    claim = json.loads((runtime/"status.json").read_text())
    if claim["status"] != "CLAIMED" or claim["controller_pid"] != os.getppid():
        raise RuntimeError("child lacks registered actual claim")
    if seed in cfg["holdout_seeds"]:
        profile = json.loads((ROOT/cfg["output_root"]/"model_manifest.json").read_text())
        if digest(ROOT/cfg["output_root"]/"predictors.joblib") != profile["model_sha"]:
            raise RuntimeError("holdout requires already frozen trained profile")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    Registry.mapping["world_mapping"]["yaml_setting"] = SimpleNamespace(param=json.loads((runtime/"flags.json").read_text()))
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(runtime))
    native = json.loads((runtime/"native.json").read_text())
    result = {"status":"RUNNING","seed":seed,"ticks":0,"complete_windows":0,"sample_rows":0,"rl_updates":0}
    atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"started_utc":stamp()})
    started,world = time.monotonic(),None
    try:
        world = World(str(runtime/"sim.json"),interface="libsumo")
        world.reset()
        world.subscribe(["lane_count","lane_waiting_count","pressure"])
        controller = NativeFixedTimeCollector(world,native["model"],native["trainer"])
        controller.reset(False)
        observers = [PPOAgent(world,i) for i in range(16)]
        world._update_infos()
        if any(a.reward_scale != 1 or a.stay_bonus != 0 for a in observers) or not world.only_signal_control or world.is_behavior_reward_enabled():
            raise RuntimeError("native SchemeA/signal boundary changed")
        reward_weights = [weights(a.actor)+weights(a.critic) for a in observers]
        layout = serial(runtime_layout(world.eng,world.intersections))
        nodes = [i.id for i in world.intersections]
        greens = {i.id:[p.state for p in i.green_phases] for i in world.intersections}
        roads = {i.id:[i.road_lane_mapping[r] for r in i.in_roads] for i in world.intersections}
        out = {i.id:[i.road_lane_mapping[r] for r in i.out_roads] for i in world.intersections}
        save_new(runtime/"metadata.json",{"layout":layout,"node_order":nodes,"greens":greens,"roads":roads,"out_roads":out,
            "initial_reward_observer_shas":reward_weights,"behavior_label_scope":"PRIVILEGED_CONTROLLED_SYNTHETIC_INPUT"})
        static = {v.attrib["id"]:(v.find("route").attrib["edges"].split(),v.attrib.get("type")) for v in ET.parse(runtime/"inputs/traffic.rou.xml").getroot().findall("vehicle")}
        current = snapshot(world,layout,cfg)
        current["detector_count"] = world.get_info("lane_count")
        save_new(runtime/"initial_tick.json",current)
        horizon = cfg["smoke_seconds"] if seed == cfg["smoke_seed"] else cfg["seconds"]
        with gzip.open(runtime/"raw.jsonl.gz","xt",compresslevel=3) as raw, gzip.open(runtime/"windows.jsonl.gz","xt",compresslevel=3) as windows, gzip.open(runtime/"labels.jsonl.gz","xt",compresslevel=3) as labels_file:
            for decision in range(horizon//cfg["window_seconds"]):
                actions,receipt = controller.act()
                rows = current_rows(current,layout,nodes,greens,actions,cfg,seed,decision)
                shuffled = permuted_styles(rows,cfg["permutation_seed"])
                for row,style in zip(rows,shuffled):
                    row["permuted_style"] = style
                labels = FixedWindowLabels(rows,current,layout,cfg)
                windows.write(json.dumps({"decision":decision,"time":current["time"],"actions":actions,"receipt":serial(receipt),"samples":rows},allow_nan=False)+"\n")
                windows.flush()
                rewards = []
                for tick in range(cfg["action_ticks"]):
                    world.step(actions)
                    current = snapshot(world,layout,cfg)
                    current.update(decision=decision,interval_tick=tick,actions=actions,metrics=incoming_metrics(current,roads),
                        detector_count=world.get_info("lane_count"),detector_queue=world.get_info("lane_waiting_count"),
                        rewards=[float(np.asarray(a.get_reward()).reshape(-1)[0]) for a in observers],
                        collisions=list(world.eng.simulation.getCollidingVehiclesIDList()),teleports=list(world.eng.simulation.getStartingTeleportIDList()),
                        departed=list(world.eng.simulation.getDepartedIDList()),arrived=list(world.eng.simulation.getArrivedIDList()),
                        route_type={v:{"route":list(world.eng.vehicle.getRoute(v)),"type":world.eng.vehicle.getTypeID(v)} for v in current["vehicles"]})
                    raw.write(json.dumps(current,allow_nan=False)+"\n")
                    raw.flush()
                    result["ticks"] += 1
                    if current["collisions"] or current["teleports"] or any(v not in static or (row["route"],row["type"]) != static[v] for v,row in current["route_type"].items()):
                        save_new(runtime/"partial_window.json",{"decision":decision,"samples":rows,"actual_ticks":tick+1,"complete_labels_available":False})
                        raise RuntimeError("NATIVE_SAFETY_ROUTE_TYPE_FAILURE")
                    labels.tick(current)
                    rewards.append(current["rewards"])
                completed = labels.finish()
                labels_file.write(json.dumps({"decision":decision,"time":current["time"],"rows":completed,
                    "native20tick_rewards":np.asarray(rewards,np.float32).mean(axis=0).tolist()},allow_nan=False)+"\n")
                labels_file.flush()
                result["complete_windows"] += 1
                result["sample_rows"] += len(completed)
                atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"time":current["time"],"windows":decision+1})
                if decision % 12 == 0:
                    print(f"[{stamp()}] H35 seed={seed} time={current['time']}/{horizon} samples={result['sample_rows']} RLupdates=0",flush=True)
        result["status"] = "RAW_COMPLETED_AUDIT_PENDING"
    except BaseException as exc:
        result.update(status="FAILED",exception_type=type(exc).__name__,exception=str(exc))
        print(f"[{stamp()}] H35 STOP seed={seed} {type(exc).__name__}: {exc}",flush=True)
    finally:
        result.update(finished_utc=stamp(),wall_seconds=time.monotonic()-started)
        if world is not None:
            result.update(unfinished_ids=list(world.eng.vehicle.getIDList()),completed_trips=len(world.vehicles),
                completed_only_travel_time=float(np.mean(list(world.vehicles.values()))) if world.vehicles else None)
            if "observers" in locals():
                result.update(reward_observer_weights_unchanged=[weights(a.actor)+weights(a.critic) for a in observers]==reward_weights,
                    optimizer_entries=[len(a.actor_opt.state)+len(a.critic_opt.state) for a in observers],buffer_rows=[len(a.buffer) for a in observers])
            world.eng.close()
        save_new(runtime/"result.json",result)
    raise SystemExit(0 if result["status"] == "RAW_COMPLETED_AUDIT_PENDING" else 1)


def execute_seed(reg: dict[str,Any],seed: int) -> dict[str,Any]:
    cfg = reg["settings"]
    runtime = Path(cfg["runtime_root"])/f"s{seed}"
    output = ROOT/cfg["output_root"]/f"s{seed}"
    output.mkdir(exist_ok=False)
    if json.loads((runtime/"status.json").read_text())["status"] != "READY":
        raise RuntimeError("seed already claimed/completed/failed; no retry")
    atomic_status(runtime/"status.json",{"status":"CLAIMED","controller_pid":os.getpid()})
    env = dict(os.environ,SUMO_HOME="/usr/share/sumo",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="",PYTHONPATH=str(ROOT))
    with (runtime/"run.log").open("x") as log:
        run = subprocess.run([sys.executable,"-u",str(Path(__file__)),"--child","--seed",str(seed)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=cfg["run_timeout_seconds"])
    atomic_status(runtime/"status.json",{"status":"AUDIT_PENDING","child_code":run.returncode})
    manifest = {}
    for path in runtime.rglob("*"):
        if path.is_file():
            target = output/"runtime_receipts"/path.relative_to(runtime)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
            if digest(path) != digest(target):
                raise RuntimeError("output sync SHA mismatch")
            manifest[str(target.relative_to(ROOT))] = digest(target)
    save_new(output/"sync_manifest.json",{"hashes":manifest,"child_code":run.returncode})
    audit = subprocess.run([sys.executable,"scripts/audit_h35_prediction_fixedtime_v1.py","--seed",str(seed)],cwd=ROOT,env=env,capture_output=True,text=True,timeout=cfg["audit_timeout_seconds"])
    (output/"audit.log").write_text(audit.stdout+audit.stderr)
    path = output/"independent_audit.json"
    report = json.loads(path.read_text()) if path.exists() else {"status":"AUDIT_ENGINEERING_ERROR"}
    status = {"status":"COMPLETED" if not run.returncode and not audit.returncode and report["status"]=="PASS" else "FAILED",
        "seed":seed,"child_code":run.returncode,"audit_code":audit.returncode,"audit_status":report["status"],"finished_utc":stamp()}
    save_new(output/"run_decision.json",status)
    atomic_status(runtime/"status.json",status)
    return status


def run(reg: dict[str,Any]) -> None:
    cfg = reg["settings"]
    output,runtime = ROOT/cfg["output_root"],Path(cfg["runtime_root"])
    with (runtime/"controller.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if json.loads((runtime/"status.json").read_text())["status"] != "READY":
            raise RuntimeError("already claimed/completed/failed")
        atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"stage":"SMOKE"})
        outcomes = [execute_seed(reg,cfg["smoke_seed"])]
        if outcomes[-1]["status"] != "COMPLETED":
            final = {"status":"STOPPED_SMOKE_FAILURE","outcomes":outcomes,"fit_executed":False,"closed_loop_authorized":False}
        else:
            atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"stage":"TRAIN_CALIBRATION_COLLECTION"})
            with ThreadPoolExecutor(max_workers=cfg["max_parallel"]) as pool:
                outcomes += list(pool.map(lambda seed:execute_seed(reg,seed),[*cfg["train_seeds"],*cfg["calibration_seeds"]]))
            if any(row["status"] != "COMPLETED" for row in outcomes):
                final = {"status":"STOPPED_COLLECTION_FAILURE","outcomes":outcomes,"fit_executed":False,"closed_loop_authorized":False}
            else:
                verify(reg)
                atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"stage":"FITTING_ONCE"})
                fit = subprocess.run([sys.executable,"scripts/fit_h35_prediction_fixedtime_v1.py","--fit"],cwd=ROOT,capture_output=True,text=True,timeout=cfg["fit_timeout_seconds"])
                (output/"fit.log").write_text(fit.stdout+fit.stderr)
                if fit.returncode:
                    final = {"status":"STOPPED_FIT_OR_COVERAGE_FAILURE","outcomes":outcomes,"fit_code":fit.returncode,"closed_loop_authorized":False}
                else:
                    atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"stage":"FRESH_HELDOUT_COLLECTION"})
                    with ThreadPoolExecutor(max_workers=cfg["max_parallel"]) as pool:
                        outcomes += list(pool.map(lambda seed:execute_seed(reg,seed),cfg["holdout_seeds"]))
                    if any(row["status"] != "COMPLETED" for row in outcomes):
                        final = {"status":"STOPPED_HELDOUT_COLLECTION_FAILURE","outcomes":outcomes,"closed_loop_authorized":False}
                    else:
                        analyze = subprocess.run([sys.executable,"scripts/fit_h35_prediction_fixedtime_v1.py","--evaluate"],cwd=ROOT,capture_output=True,text=True,timeout=cfg["fit_timeout_seconds"])
                        (output/"evaluation.log").write_text(analyze.stdout+analyze.stderr)
                        decision = json.loads((output/"prediction_decision.json").read_text())
                        final = {"status":decision["status"],"outcomes":outcomes,"evaluation_code":analyze.returncode,
                            "closed_loop_authorized":False,"next_requires_separate_registration":True}
        verify(reg)
        final["finished_utc"] = stamp()
        save_new(output/"controller_result.json",final)
        atomic_status(runtime/"status.json",final)
        print(json.dumps(final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--child",action="store_true")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.run == args.child:
        raise ValueError("choose registered new run or claimed child")
    if args.child:
        cfg = json.loads(SETTINGS.read_text())
        child(json.loads((ROOT/cfg["output_root"]/"registration.json").read_text()),args.seed)
    else:
        run(prepare())
