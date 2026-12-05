"""Four bounded fresh H32B3 arms; source and actual registration precede traffic."""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
from copy import deepcopy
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
from scripts.check_h32_architecture import digest, save_new, stamp, verify
from scripts.run_h31_current_feature_probe import atomic_status
from scripts.run_h32_native_probe import serial

SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_genuine_update_probe_v1.json"
ENV = dict(os.environ, SUMO_HOME="/usr/share/sumo", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def cfg_read() -> dict[str, Any]:
    return json.loads(SETTINGS.read_text())


def freeze_check(reg: dict[str, Any]) -> None:
    verify(reg)
    for p, h in reg.get("runtime_hashes", {}).items():
        if digest(Path(p)) != h: raise RuntimeError("runtime/config/init hash changed: " + p)


def source_check() -> None:
    import numpy as np
    import torch
    cfg = cfg_read(); out = ROOT / cfg["source_output_root"]
    out.mkdir(parents=True, exist_ok=False)
    prior = json.loads((ROOT / cfg["prior_registration"]).read_text()); verify(prior)
    files = [SETTINGS, Path(__file__), ROOT / cfg["protocol"],
        ROOT / "utils/traffic/h32_update_recording.py", ROOT / "tests/test_h32_update_recording.py",
        ROOT / "scripts/audit_h32_genuine_update_probe.py"]
    protected = {**prior["protected_hashes"], **prior["hashes"], **prior["library_hashes"]}
    banned = {"setRoute", "setRouteID", "rerouteTraveltime", "rerouteEffort", "changeTarget",
              "setSpeed", "setAcceleration", "slowDown", "changeLane", "saveState", "loadState"}
    for p in files:
        if p.suffix == ".py" and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr in banned for n in ast.walk(ast.parse(p.read_text()))):
            raise RuntimeError("forbidden mutation")
    reg = {"registered_utc": stamp(), "settings": cfg,
        "hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        "protected_hashes": protected, "library_hashes": {m.__file__: digest(Path(m.__file__)) for m in (np, torch)},
        "simulation_ticks": 0}
    save_new(out / "registration.json", reg); freeze_check(reg)
    start = time.monotonic()
    p = subprocess.run([sys.executable, "-m", "unittest", "tests.test_h32_update_recording", "-v"],
        cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=cfg["fixture_timeout_seconds"])
    (out / "software.log").write_text(p.stdout + p.stderr)
    freeze_check(reg)
    save_new(out / "software_result.json", {"returncode": p.returncode, "finished_utc": stamp(),
        "wall_seconds": time.monotonic()-start, "traffic_ticks": 0})
    if p.returncode: raise RuntimeError("preserve source failure; no traffic")
    review = subprocess.run([sys.executable, str(ROOT / "scripts/audit_h32_genuine_update_probe.py"), "--source-review"],
        cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=cfg["fixture_timeout_seconds"])
    (out / "review.log").write_text(review.stdout + review.stderr)
    if review.returncode: raise RuntimeError("independent source review failed")
    print(review.stdout)


def make_initialization(runtime: Path, seed: int) -> dict[str, Any]:
    import torch
    from agent.ppo import PPOActor, PPOCritic
    from utils.traffic.h32_on_policy_interface import NativeDimensionNetwork, initialize_from_native, model_hash
    from utils.traffic.h32_update_recording import state_digest
    torch.manual_seed(seed); torch.set_num_threads(1)
    templates = [SimpleNamespace(actor=PPOActor(16, 4), critic=PPOCritic(16)) for _ in range(16)]
    model = NativeDimensionNetwork([16]*16); initialize_from_native(model, templates)
    native = [{"actor": a.actor.state_dict(), "critic": a.critic.state_dict()} for a in templates]
    torch.save(native, runtime / "registered_native_init.pt")
    torch.save(model.state_dict(), runtime / "registered_candidate_init.pt")
    return {"native_state_sha": state_digest(native), "candidate_state_sha": model_hash(model),
            "dimensions": [16]*16, "untrained": True, "seed": seed}


def prepare() -> None:
    import yaml
    from utils.traffic.h32_update_recording import training_budget
    cfg = cfg_read(); budget = training_budget(cfg)
    source = ROOT / cfg["source_output_root"]
    review = json.loads((source / "independent_review.json").read_text())
    if review["checks_failed"] or review["status"] != "SOURCE_RECORDING_PASS": raise RuntimeError("source gate")
    prior = json.loads((source / "registration.json").read_text()); verify(prior)
    old = json.loads((ROOT / cfg["prior_review"]).read_text())
    if old["status"] != "NATIVE_EVAL_INTERFACE_PASS" or old["checks_failed"]: raise RuntimeError("B2 gate")
    runtime, out = Path(cfg["runtime_root"]), ROOT / cfg["output_root"]
    runtime.mkdir(parents=True, exist_ok=False); out.mkdir(parents=True, exist_ok=False)
    inputs = runtime / "inputs"; inputs.mkdir()
    for key, name in (("network_file", "network.net.xml"), ("route_file", "traffic.rou.xml")):
        shutil.copy2(ROOT / cfg[key], inputs / name)
        if digest(inputs / name) != digest(ROOT / cfg[key]): raise RuntimeError("input copy SHA")
    reference = yaml.safe_load((ROOT / cfg["reference_config"]).read_text())
    native = {"model": reference["model"], "trainer": reference["trainer"]}
    if (native["model"]["update_interval"], native["model"]["batch_size"], native["model"]["ppo_epochs"]) != (1024,64,4):
        raise ValueError("native PPO budget drift")
    flags = deepcopy(reference["world"])
    flags.update(seed=cfg["seed"], only_signal_control=True, disable_route_guidance=True,
        disable_reroute=True, disable_dynamic_assignment=True, disable_emv_injection=True,
        disable_emv_preemption=True, strict_signal_transition=True, strict_yellow_duration_seconds=3,
        safety_diagnostics_enabled=True, behavior_data={"enabled": False}, behavior_state={"enabled": False},
        behavior_reward={"enabled": False}, emv_preemption="none")
    for arm in cfg["arms"]:
        d = runtime / arm; d.mkdir()
        xml = ET.Element("configuration"); x = ET.SubElement(xml, "input")
        ET.SubElement(x, "net-file", value=str(inputs / "network.net.xml"))
        ET.SubElement(x, "route-files", value=str(inputs / "traffic.rou.xml"))
        ET.SubElement(ET.SubElement(xml, "time"), "step-length", value="0.5")
        ET.SubElement(ET.SubElement(xml, "random_number"), "seed", value=str(cfg["seed"]))
        ET.SubElement(ET.SubElement(xml, "processing"), "scale", value="1.0")
        ET.ElementTree(xml).write(d / "runtime.sumocfg", encoding="utf-8", xml_declaration=True)
        sim = json.loads((ROOT / cfg["reference_sim"]).read_text())
        sim.update(seed=cfg["seed"], name="h32b3_"+arm, interval=.5, dir=str(ROOT/"data"),
                   combined_file=str(d/"runtime.sumocfg"), scale=1., demand_scale=1.)
        for name, value in (("sim.json",sim), ("world_flags.json",flags), ("native_settings.json",native)):
            save_new(d/name, value)
        atomic_status(d/"status.json", {"status":"PENDING", "pid":None})
    initial = make_initialization(runtime, cfg["seed"])
    files = [SETTINGS, Path(__file__), ROOT/cfg["protocol"], ROOT/cfg["learner_settings"],
             ROOT/cfg["reference_config"], ROOT/cfg["reference_sim"], ROOT/"scripts/audit_h32_genuine_update_probe.py"]
    for folder in ("utils/traffic", "agent", "world", "generator", "common", "trainer"):
        files.extend((ROOT/folder).rglob("*.py"))
    modules = [importlib.import_module(n) for n in ("numpy","torch","yaml","libsumo","libsumo._libsumo","traci")]
    reg = {"registered_utc":stamp(), "settings":cfg, "budget":budget, "initialization":initial,
        "hashes":{p.relative_to(ROOT).as_posix():digest(p) for p in set(files)},
        "protected_hashes":{**prior["protected_hashes"],**prior["hashes"],**prior["library_hashes"]},
        "library_hashes":{m.__file__:digest(Path(m.__file__)) for m in modules},
        "runtime_hashes":{str(p):digest(p) for p in runtime.rglob("*") if p.is_file() and p.name != "status.json"}}
    freeze_check(reg); save_new(out/"registration.json",reg)
    print(json.dumps({"registered_utc":reg["registered_utc"],"traffic_started":False,"budget":budget}))


def child(reg: dict[str, Any], arm: str) -> None:
    import numpy as np
    import torch
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from scripts.run_h29_matched_harness import tick_record
    from utils.traffic.h29_baseline_adapters import configure_registry
    from utils.traffic.h32_on_policy_interface import (NativeDimensionNetwork, OnPolicyNativeAdapter,
        collect_native_frame, initialize_from_native, model_hash, native_interval_signals)
    from utils.traffic.h32_update_recording import RecordedNativePPO, record_candidate_updates, state_digest, PhaseClock
    from world.world_sumo import World
    freeze_check(reg); cfg=reg["settings"]; root=Path(cfg["runtime_root"]); d=root/arm
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"]); torch.set_num_threads(1)
    flags=json.loads((d/"world_flags.json").read_text()); native=json.loads((d/"native_settings.json").read_text())
    Registry.mapping["world_mapping"]["yaml_setting"]=SimpleNamespace(param=flags)
    Registry.mapping["logger_mapping"]["path"]=SimpleNamespace(path=str(d))
    configure_registry(native["model"],native["trainer"])
    world=World(str(d/"sim.json"),interface="libsumo")
    static={v.attrib["id"]:(v.find("route").attrib["edges"].split(),v.attrib.get("type"))
            for v in ET.parse(root/"inputs/traffic.rou.xml").getroot().findall("vehicle")}
    result={"status":"RUNNING","arm":arm,"seed":cfg["seed"],"actual_ticks":0,"complete_intervals":0,
            "traffic_updates":0,"episodes":[],"scope":"ENGINEERING_NOT_CONTROL_GAIN"}
    started=time.monotonic()
    try:
        world.reset(); world.subscribe(["lane_count","lane_waiting_count","lane_delay","pressure"]); world._update_infos()
        agents=[RecordedNativePPO(world,i) for i in range(16)]
        for a in agents:
            a.device=torch.device("cpu"); a.actor.cpu(); a.critic.cpu()
            if a.stay_bonus != 0 or a.reward_scale != 1: raise ValueError("native reward drift")
        model=NativeDimensionNetwork([a.ob_length for a in agents],behavior_enabled=arm in ("bh","permutation"))
        initialize_from_native(model,agents)
        native_state=lambda:[{"actor":a.actor.state_dict(),"critic":a.critic.state_dict()} for a in agents]
        if (model_hash(model)!=reg["initialization"]["candidate_state_sha"] or
                state_digest(native_state())!=reg["initialization"]["native_state_sha"]): raise RuntimeError("registered NEW initialization mismatch")
        settings=json.loads((ROOT/cfg["learner_settings"]).read_text())
        learner=OnPolicyNativeAdapter(world,agents,model,settings,cfg["style_types"],
            label_generator=torch.Generator().manual_seed(cfg["seed"]) if arm=="permutation" else None,
            update_generator=torch.Generator().manual_seed(cfg["seed"]))
        learner_hash=lambda:state_digest(native_state()) if arm=="native_ppo" else model_hash(model)
        optimizers=lambda:[o.state_dict() for a in agents for o in (a.actor_opt,a.critic_opt)] if arm=="native_ppo" else [learner.actor.state_dict(),learner.critic.state_dict()]
        result.update(initial_weight_sha=learner_hash(),dimensions=[a.ob_length for a in agents],
            native_phase_states={i.id:[p.state for p in i.green_phases] for i in world.intersections},
            boundaries={"signal_only":world.only_signal_control,"no_guidance":world.disable_route_guidance,
                "no_reroute":flags["disable_reroute"],"no_assignment":flags["disable_dynamic_assignment"],
                "no_ev":not world.ev_enable and world.emv_preemption is None,"no_behavior_reward":not world.is_behavior_reward_enabled()})
        if not all(result["boundaries"].values()): raise RuntimeError("only-signal boundary")
        with ExitStack() as stack:
            streams={k:stack.enter_context(gzip.open(d/(k+".jsonl.gz"),"xt",encoding="utf-8",compresslevel=1))
                     for k in ("ticks","frames","intervals","transactions","rollout","native_targets")}
            def write(k: str, value: Any) -> None:
                streams[k].write(json.dumps(serial(value),allow_nan=False)+"\n"); streams[k].flush()
            def rollout_writer(records: list[Any]) -> None:
                for r in records: write("rollout",r.__dict__)
            observer=stack.enter_context(record_candidate_updates(lambda r:write("transactions",r),rollout_writer))
            def snapshot(frame: dict[str,Any]) -> dict[str,Any]:
                raw=deepcopy(frame)
                if arm=="native_ppo":
                    with torch.no_grad():
                        logits=torch.stack([a.actor(p) for a,p in zip(agents,raw["physical"])],1)
                        values=torch.stack([a.critic(p).reshape(-1) for a,p in zip(agents,raw["physical"])],1)
                else:
                    with torch.no_grad(): logits,values=model(raw["physical"],raw["shares"],raw["available"])
                raw.update(logits=logits,values=values,weight_sha=learner_hash(),
                    native_lane_order=[deepcopy(a.ob_generator.lanes) for a in agents],
                    detector_counts={l:i.full_observation[l]["lane_count"] for i in world.intersections
                                     for road in i.in_roads for l in i.road_lane_mapping[road]})
                return raw
            global_decision=0
            for episode in range(7):
                training=episode<6; decisions=180 if training else 30
                clock=PhaseClock()
                if episode:
                    world.reset()
                    for a in agents: a.reset()
                    world._update_infos()
                generators=[CustomRewardGenerator(world,i,"scheme_a") for i in world.intersections]
                if arm=="native_ppo": frame=collect_native_frame(world,agents,cfg["style_types"])
                else:
                    learner.reset(training=training,episode=episode); frame=learner.frame
                current=snapshot(frame); write("frames",dict(serial(current),episode=episode,decision=0,training=training))
                eval_before=(learner_hash(),state_digest(optimizers()),len(agents[0].buffer) if arm=="native_ppo" else len(learner.buffer.records))
                for decision in range(decisions):
                    if arm=="native_ppo":
                        actions=[int(a.get_action(np.array(r["ob"],np.float32),np.array(r["phase"]),test=not training)[0]) for a,r in zip(agents,current["raw_native"])]
                        probabilities=[a.get_action_prob(np.array(r["ob"],np.float32),np.array(r["phase"])) for a,r in zip(agents,current["raw_native"])]
                    else: actions=learner.act().tolist()
                    if len(actions)!=16 or any(not 0<=a<4 for a in actions): raise RuntimeError("ILLEGAL_ACTION")
                    rows=[]
                    for tick in range(20):
                        world.step(actions); row=tick_record(world,generators)
                        row.update(episode=episode,training=training,decision=decision,interval_tick=tick,
                            native_agent_rewards=[float(np.asarray(a.get_reward()).reshape(-1)[0]) for a in agents],
                            phases_after={i.id:{"state":world.eng.trafficlight.getRedYellowGreenState(i.id),
                                "target":i._strict_transition_target,"green":i._strict_green_action,"age":i.current_phase_time} for i in world.intersections},
                            collisions=list(world.eng.simulation.getCollidingVehiclesIDList()),
                            teleports=list(world.eng.simulation.getStartingTeleportIDList()),
                            route_type_guards={v:{"edges":list(world.eng.vehicle.getRoute(v)),"type":world.eng.vehicle.getTypeID(v)} for v in world.eng.vehicle.getIDList()})
                        write("ticks",row); result["actual_ticks"]+=1; rows.append(row)
                        clock.observe(row["phases_after"],result["native_phase_states"])
                        if row["collisions"] or row["teleports"] or any(v not in static or (g["edges"],g["type"])!=static[v] for v,g in row["route_type_guards"].items()):
                            result["safety_failure"]={"episode":episode,"decision":decision,"time":row["time"],"collisions":row["collisions"],"teleports":row["teleports"],"updates_before_failure":result["traffic_updates"]}
                            raise RuntimeError("FIRST_NATIVE_SAFETY_FAILURE")
                    if arm=="native_ppo":
                        frame=collect_native_frame(world,agents,cfg["style_types"])
                        endpoint=snapshot(frame); signals=native_interval_signals(rows,[i.id for i in world.intersections])
                        update=None
                        if training:
                            for i,a in enumerate(agents):
                                last,nxt=current["raw_native"][i],frame["raw_native"][i]
                                a.remember_boundary(np.array(last["ob"],np.float32),np.array(last["phase"]),actions[i],probabilities[i],float(signals[i,0]),np.array(nxt["ob"],np.float32),np.array(nxt["phase"]),terminal=False,truncated=decision==decisions-1)
                            if agents[0].buffer.ready():
                                for i,a in enumerate(agents):
                                    buffer=deepcopy(a.buffer.__dict__); loss=a.train()
                                    write("native_targets",{"node":i,"buffer":buffer,"actual":a.actual_targets,"loss":loss,"step_counts":a.step_counts})
                                result["traffic_updates"]+=1
                                update={"native_step_counts":[a.step_counts for a in agents]}
                        receipt={"signals":signals.tolist(),"update":update,"training":training}
                        oldlog=[float(np.log(max(float(p[0,ac]),1e-8))) for p,ac in zip(probabilities,actions)]
                    else:
                        pending=deepcopy(learner.pending)
                        # Capture/permutation ONCE, and pass that same causal frame into observe.
                        endpoint_frame=learner._capture(); endpoint=snapshot(endpoint_frame)
                        capture=learner._capture; learner._capture=lambda:deepcopy(endpoint_frame)
                        try: receipt=learner.observe(rows,truncated=decision==decisions-1)
                        finally: learner._capture=capture
                        frame=learner.frame; oldlog=pending["old_logp"].tolist()
                        if receipt["update"]:
                            save_new(d/"candidate_update.json",receipt["update"]); result["traffic_updates"]+=1
                            receipt=dict(receipt,update={k:v for k,v in receipt["update"].items() if k not in ("receipts","targets","advantages")})
                    nxt=snapshot(frame)
                    write("intervals",{"episode":episode,"decision":decision,"global_decision":global_decision,
                        "actions":actions,"old_logp":oldlog,"current_values":serial(current["values"]),
                        "frozen_next_values":serial(endpoint["values"]),"source_weight_sha":current["weight_sha"],
                        "next_weight_sha":nxt["weight_sha"],"terminal":False,"truncated":decision==decisions-1,
                        "receipt":receipt})
                    write("frames",dict(serial(nxt),episode=episode,decision=decision+1,training=training))
                    current=nxt; global_decision+=1; result["complete_intervals"]+=1
                    if decision%30==29 or receipt["update"]:
                        atomic_status(d/"status.json",{"status":"RUNNING","pid":os.getpid(),"episode":episode,"decision":decision+1,"updates":result["traffic_updates"],"time":rows[-1]["time"]})
                        print(f"[{stamp()}] {arm} episode={episode} decision={decision+1}/{decisions} updates={result['traffic_updates']}",flush=True)
                eval_after=(learner_hash(),state_digest(optimizers()),len(agents[0].buffer) if arm=="native_ppo" else len(learner.buffer.records))
                if not training and eval_before!=eval_after: raise RuntimeError("EVALUATION_MUTATION")
                result["episodes"].append({"episode":episode,"training":training,"completed":len(world.vehicles),
                    "unfinished_ids":list(world.eng.vehicle.getIDList()),"travel_time_completed_only":float(np.mean(list(world.vehicles.values()))) if world.vehicles else None,
                    "eval_before":eval_before if not training else None,"eval_after":eval_after if not training else None})
            result.update(status="RAW_COMPLETED_AUDIT_PENDING",final_weight_sha=learner_hash(),
                residual_buffer_rows=len(agents[0].buffer) if arm=="native_ppo" else len(learner.buffer.records),
                optimizer_entries=[len(o["state"]) for o in optimizers()],
                native_step_counts=[a.step_counts for a in agents],candidate_observer=observer.__dict__ | {"writer":None},
                finished_utc=stamp(),wall_seconds=time.monotonic()-started)
            torch.save(native_state() if arm=="native_ppo" else model.state_dict(),d/"final_model.pt")
            save_new(d/"result.json",result)
    except BaseException as exc:
        result.update(status="FAILED",exception_type=type(exc).__name__,exception=str(exc),finished_utc=stamp(),wall_seconds=time.monotonic()-started)
        save_new(d/"partial_result.json",result); raise
    finally: world.eng.close()


def run(reg: dict[str,Any]) -> None:
    freeze_check(reg); cfg=reg["settings"]; root=Path(cfg["runtime_root"]); out=ROOT/cfg["output_root"]
    with (root/"controller.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/"controller_result.json").exists(): raise RuntimeError("already finished; no duplicate")
        active:dict[str,Any]={}; queue=cfg["arms"].copy(); results={}
        while queue or active:
            while queue and len(active)<2:
                arm=queue.pop(0); d=root/arm
                if json.loads((d/"status.json").read_text())["status"]!="PENDING": raise RuntimeError("stale/claimed requires evidence review")
                atomic_status(d/"status.json",{"status":"CLAIMED","controller_pid":os.getpid(),"started_utc":stamp()})
                log=(d/"run.log").open("x")
                p=subprocess.Popen([sys.executable,"-u",str(Path(__file__)),"--child",arm],cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
                active[arm]=(p,log,time.monotonic())
            for arm,(p,log,started) in list(active.items()):
                if p.poll() is None and time.monotonic()-started>cfg["wall_timeout_seconds"]:
                    p.kill(); p.wait(); save_new(root/arm/"timeout.json",{"finished_utc":stamp()})
                if p.poll() is not None:
                    log.close(); results[arm]=p.returncode
                    atomic_status(root/arm/"status.json",{"status":"RAW_COMPLETED_AUDIT_PENDING" if p.returncode==0 else "FAILED","returncode":p.returncode})
                    del active[arm]
            if active: time.sleep(2)
        synced={}
        for p in root.rglob("*"):
            if not p.is_file() or p.name=="controller.lock": continue
            dest=out/"runtime_receipts"/p.relative_to(root); dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists(): raise RuntimeError("duplicate output")
            shutil.copy2(p,dest)
            if digest(p)!=digest(dest): raise RuntimeError("sync SHA")
            synced[dest.relative_to(ROOT).as_posix()]=digest(dest)
        save_new(out/"sync_manifest.json",{"hashes":synced,"child_returncodes":results,"finished_utc":stamp()})
        freeze_check(reg)
        a=subprocess.run([sys.executable,"-u",str(ROOT/"scripts/audit_h32_genuine_update_probe.py"),"--audit"],cwd=ROOT,env=ENV,capture_output=True,text=True,timeout=cfg["audit_timeout_seconds"])
        (out/"audit.log").write_text(a.stdout+a.stderr)
        save_new(out/"controller_result.json",{"status":"COMPLETED" if not a.returncode and not any(results.values()) else "FAILED","child_returncodes":results,"audit_returncode":a.returncode,"finished_utc":stamp()})
        print((out/"controller_result.json").read_text())


if __name__=="__main__":
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    for flag in ("source-check","prepare","run"): g.add_argument("--"+flag,action="store_true")
    g.add_argument("--child",choices=["native_ppo","pa","bh","permutation"])
    args=p.parse_args()
    if args.source_check: source_check()
    elif args.prepare: prepare()
    else:
        cfg=cfg_read(); reg=json.loads((ROOT/cfg["output_root"]/"registration.json").read_text())
        if args.child: child(reg,args.child)
        else: run(reg)
