"""Separately frozen H36 full collection/one-fit/fresh-heldout study, not control."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h33_live_gate import atomic_status, digest, save_new, serial, stamp, verify, weights

SETTINGS=ROOT/"experiments/h36-source-scaled-long-arrival/settings_prediction_v1.json"


def validate_settings(cfg:dict[str,Any]) -> list[int]:
    seeds=[*cfg["train_seeds"],*cfg["calibration_seeds"],*cfg["holdout_seeds"]]
    if seeds!=[36101,36102,36103,36201,36202] or (cfg["seconds"],cfg["step_seconds"],cfg["action_ticks"],cfg["window_seconds"],cfg["cohort_cadence_seconds"],cfg["max_parallel"],cfg["t_fixed"],cfg["feature_radius_m"])!=(1800,.5,20,80,20,2,30,200):
        raise ValueError("registered seeds/native horizon/budget changed")
    if any(cfg[k] for k in ("rl_training_authorized","closed_loop_authorized","formal_authorized")) or not all(cfg[k] for k in ("training_collection_authorized","prediction_fit_authorized","heldout_authorized_only_after_model_freeze")):
        raise ValueError("prediction-only authorization boundary")
    if (cfg["train_row_limit"],cfg["permutation_seed"],cfg["gate"]["arrival_mae_mean_improvement_percent"],cfg["gate"]["false_arrival_cost_pp_max"])!=(100000,36104,5,2):
        raise ValueError("frozen sample/permutation/gates changed")
    expected={"loss":"squared_error","max_iter":80,"learning_rate":.05,"max_leaf_nodes":8,"max_depth":3,"min_samples_leaf":100,"l2_regularization":1.,"max_bins":64,"early_stopping":False,"random_state":36199}
    if cfg["predictor"]!=expected or (cfg["threads"],cfg["intersections"],cfg["actions"],cfg["yellow_seconds"],cfg["arrival_radius_m"],cfg["stopped_threshold"],cfg["gate"]["training_cell_rows_min"],cfg["gate"]["training_cell_arrival_positives_min"],cfg["gate"]["training_style_rows_min"])!=(1,16,4,3,20,.1,100,5,200):
        raise ValueError("registered exact model/native/coverage settings changed")
    return seeds


def prepare() -> dict[str,Any]:
    import yaml
    cfg=json.loads(SETTINGS.read_text())
    seeds=validate_settings(cfg)
    prior=json.loads((ROOT/cfg["prior_registration"]).read_text())
    verify(prior)
    if json.loads((ROOT/cfg["prior_gate"]).read_text())["status"]!="LIVE_SMOKE_PASS_REQUIRES_SEPARATE_FIT_COLLECTION_REGISTRATION" or json.loads((ROOT/cfg["prior_closure"]).read_text())["status"]!="PASS":
        raise RuntimeError("independently verified consumed live smoke prerequisite required")
    protected={name:sha for group in ("hashes","protected_hashes","library_hashes","runtime_hashes") for name,sha in prior[group].items()}
    for key in ("prior_registration","prior_gate","prior_closure"):
        protected[cfg[key]]=digest(ROOT/cfg[key])
    smoke=ROOT/prior["settings"]["output_root"]
    for path in (smoke/"independent_audit.json",smoke/"sync_manifest.json"):
        protected[str(path.relative_to(ROOT))]=digest(path)
    output,runtime=ROOT/cfg["output_root"],Path(cfg["runtime_root"])
    output.mkdir(parents=True,exist_ok=False)
    runtime.mkdir(parents=True,exist_ok=False)
    reference=yaml.safe_load((ROOT/cfg["reference_config"]).read_text())
    if yaml.safe_load((ROOT/cfg["native_collector_config"]).read_text())["model"]["t_fixed"]!=30:
        raise RuntimeError("native FixedTime setting changed")
    for seed in seeds:
        run=runtime/f"s{seed}"
        inputs=run/"inputs"
        inputs.mkdir(parents=True)
        for key,name in (("network_file","network.net.xml"),("route_file","traffic.rou.xml")):
            shutil.copy2(ROOT/cfg[key],inputs/name)
            if digest(ROOT/cfg[key])!=digest(inputs/name):
                raise RuntimeError("immutable input copy SHA mismatch")
        xml=ET.Element("configuration")
        data=ET.SubElement(xml,"input")
        ET.SubElement(data,"net-file",value=str(inputs/"network.net.xml"))
        ET.SubElement(data,"route-files",value=str(inputs/"traffic.rou.xml"))
        ET.SubElement(ET.SubElement(xml,"time"),"step-length",value="0.5")
        ET.SubElement(ET.SubElement(xml,"random_number"),"seed",value=str(seed))
        ET.SubElement(ET.SubElement(xml,"processing"),"scale",value="1.0")
        ET.ElementTree(xml).write(run/"runtime.sumocfg",encoding="utf-8",xml_declaration=True)
        flags=dict(reference["world"])
        flags.update(seed=seed,only_signal_control=True,disable_route_guidance=True,disable_reroute=True,
            disable_dynamic_assignment=True,disable_emv_injection=True,disable_emv_preemption=True,
            strict_signal_transition=True,strict_yellow_duration_seconds=3.,safety_diagnostics_enabled=True,
            no_warning=False,behavior_data={"enabled":False},behavior_state={"enabled":False},behavior_reward={"enabled":False},emv_preemption="none")
        sim=json.loads((ROOT/cfg["reference_sim"]).read_text())
        sim.update(seed=seed,name=f"h36_prediction_s{seed}",interval=.5,dir=str(ROOT/"data"),combined_file=str(run/"runtime.sumocfg"),scale=1.,demand_scale=1.,no_warning=False)
        save_new(run/"flags.json",flags)
        save_new(run/"sim.json",sim)
        save_new(run/"native.json",{"model":dict(reference["model"],t_min=10,t_fixed=30),"trainer":reference["trainer"]})
    files=[SETTINGS,Path(__file__),ROOT/cfg["protocol"],ROOT/cfg["reference_config"],ROOT/cfg["reference_sim"],ROOT/cfg["network_file"],ROOT/cfg["route_file"],ROOT/cfg["native_collector_config"],
        ROOT/"scripts/audit_h36_prediction.py",ROOT/"scripts/fit_h36_prediction.py",ROOT/"scripts/review_h36_prediction.py",
        ROOT/"scripts/audit_h33_live_gate.py",ROOT/"scripts/run_h33_live_gate.py",ROOT/"scripts/run_h35_prediction_fixedtime_v1.py",
        ROOT/"tests/test_h36_prediction.py",ROOT/"environment.py"]
    for folder in ("utils/traffic","agent","world","common","generator","trainer"):
        files.extend((ROOT/folder).rglob("*.py"))
    banned={"setRoute","setRouteID","rerouteTraveltime","rerouteEffort","changeTarget","setSpeed","setAcceleration","changeLane","saveState","loadState"}
    for path in (Path(__file__),ROOT/"utils/traffic/long_arrival_telemetry.py",ROOT/"utils/traffic/source_scaled_long_arrival.py"):
        if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in banned for n in ast.walk(ast.parse(path.read_text()))):
            raise RuntimeError("forbidden simulator mutation")
    modules=[importlib.import_module(n) for n in ("numpy","torch","yaml","libsumo","libsumo._libsumo","traci","sklearn","sklearn.ensemble._hist_gradient_boosting.gradient_boosting","joblib")]
    libraries={m.__file__:digest(Path(m.__file__)) for m in modules}
    libraries.update({str(p):digest(p) for p in Path(modules[-2].__file__).parent.glob("*.so")})
    reg={"registered_utc":stamp(),"settings":cfg,"hashes":{str(p.relative_to(ROOT)):digest(p) for p in set(files)},"protected_hashes":protected,"library_hashes":libraries,
         "runtime_hashes":{str(p):digest(p) for p in runtime.rglob("*") if p.is_file()},"traffic_tick_budget":18000,"rl_update_budget":0,"prediction_fit_budget":6}
    save_new(output/"registration.json",reg)
    verify(reg)
    tests=subprocess.run([sys.executable,"-m","unittest","tests.test_h36_prediction","-v"],cwd=ROOT,capture_output=True,text=True,timeout=cfg["source_timeout_seconds"])
    (output/"runtime_tests.log").write_text(tests.stdout+tests.stderr)
    save_new(output/"preparation.json",{"test_code":tests.returncode,"traffic_started":False,"finished_utc":stamp()})
    verify(reg)
    atomic_status(runtime/"status.json",{"status":"READY" if not tests.returncode else "SOURCE_FAIL"})
    for seed in seeds:
        atomic_status(runtime/f"s{seed}"/"status.json",{"status":"READY"})
    if tests.returncode:
        raise RuntimeError("source gate failed, no traffic started")
    return reg


def child(reg:dict[str,Any],seed:int) -> None:
    import numpy as np
    import torch
    from agent.ppo import PPOAgent
    from common.registry import Registry
    from scripts.run_h35_prediction_fixedtime_v1 import snapshot
    from utils.traffic.individual_collection_fixedtime import NativeFixedTimeCollector
    from utils.traffic.h33_causal_telemetry import incoming_metrics,runtime_layout
    from utils.traffic.long_arrival_telemetry import LongArrivalLabels,cohort_starts,long_current_rows
    from world.world_sumo import World
    cfg=reg["settings"]
    if seed not in validate_settings(cfg):
        raise ValueError("unregistered seed")
    runtime=Path(cfg["runtime_root"])/f"s{seed}"
    claim=json.loads((runtime/"status.json").read_text())
    if claim["status"]!="CLAIMED" or claim["controller_pid"]!=os.getppid():
        raise RuntimeError("no registered controller claim")
    if seed in cfg["holdout_seeds"]:
        output=ROOT/cfg["output_root"]
        profile=json.loads((output/"model_manifest.json").read_text())
        authorization=json.loads((output/"holdout_authorization.json").read_text())
        if authorization["model_sha"]!=profile["model_sha"] or digest(output/"predictors.joblib")!=profile["model_sha"]:
            raise RuntimeError("fresh heldout requires previous frozen model SHA")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    Registry.mapping["world_mapping"]["yaml_setting"]=SimpleNamespace(param=json.loads((runtime/"flags.json").read_text()))
    Registry.mapping["logger_mapping"]["path"]=SimpleNamespace(path=str(runtime))
    native=json.loads((runtime/"native.json").read_text())
    result={"status":"RUNNING","seed":seed,"ticks":0,"complete_cohorts":0,"sample_rows":0,"rl_updates":0,"prediction_fit_updates":0}
    atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"started_utc":stamp()})
    started,world=time.monotonic(),None
    active=[]
    try:
        world=World(str(runtime/"sim.json"),interface="libsumo")
        world.reset()
        world.subscribe(["lane_count","lane_waiting_count","pressure"])
        controller=NativeFixedTimeCollector(world,native["model"],native["trainer"])
        controller.reset(False)
        observers=[PPOAgent(world,i) for i in range(16)]
        world._update_infos()
        if any(a.reward_scale!=1 or a.stay_bonus!=0 for a in observers) or not world.only_signal_control or world.is_behavior_reward_enabled():
            raise RuntimeError("native reward/signal-only boundary changed")
        initial_weights=[weights(a.actor)+weights(a.critic) for a in observers]
        layout=serial(runtime_layout(world.eng,world.intersections))
        nodes=[i.id for i in world.intersections]
        greens={i.id:[p.state for p in i.green_phases] for i in world.intersections}
        roads={i.id:[i.road_lane_mapping[r] for r in i.in_roads] for i in world.intersections}
        out={i.id:[i.road_lane_mapping[r] for r in i.out_roads] for i in world.intersections}
        save_new(runtime/"metadata.json",{"layout":layout,"node_order":nodes,"greens":greens,"roads":roads,"out_roads":out,"initial_reward_observer_shas":initial_weights,"behavior_label_scope":"PRIVILEGED_CONTROLLED_SYNTHETIC_INPUT"})
        static={v.attrib["id"]:(v.find("route").attrib["edges"].split(),v.attrib.get("type")) for v in ET.parse(runtime/"inputs/traffic.rou.xml").getroot().findall("vehicle")}
        current=snapshot(world,layout,cfg)
        current["detector_count"]=world.get_info("lane_count")
        save_new(runtime/"initial_tick.json",current)
        starts=cohort_starts(cfg["seconds"])
        with gzip.open(runtime/"raw.jsonl.gz","xt",compresslevel=3) as raw_file,gzip.open(runtime/"cohorts.jsonl.gz","xt",compresslevel=3) as cohorts,gzip.open(runtime/"labels.jsonl.gz","xt",compresslevel=3) as labels_file,gzip.open(runtime/"interval_rewards.jsonl.gz","xt",compresslevel=3) as rewards_file:
            for decision in range(cfg["seconds"]//10):
                actions,receipt=controller.act()
                if decision*10 in starts:
                    rows,plans=long_current_rows(current,layout,nodes,greens,actions,cfg,seed,decision)
                    for row in rows:
                        row["current_phase"]=current["phases"][row["node"]]["green"]
                    frozen={"decision":decision,"time":current["time"],"actions":actions,"receipt":serial(receipt),"samples":rows,"known_plans":plans}
                    cohorts.write(json.dumps(frozen,allow_nan=False)+"\n")
                    cohorts.flush()
                    active.append((frozen,LongArrivalLabels(rows,current,layout)))
                rewards=[]
                for tick in range(20):
                    world.step(actions)
                    current=snapshot(world,layout,cfg)
                    current.update(decision=decision,interval_tick=tick,actions=actions,metrics=incoming_metrics(current,roads),
                        detector_count=world.get_info("lane_count"),detector_queue=world.get_info("lane_waiting_count"),
                        rewards=[float(np.asarray(a.get_reward()).reshape(-1)[0]) for a in observers],
                        collisions=list(world.eng.simulation.getCollidingVehiclesIDList()),teleports=list(world.eng.simulation.getStartingTeleportIDList()),
                        departed=list(world.eng.simulation.getDepartedIDList()),arrived=list(world.eng.simulation.getArrivedIDList()),
                        route_type={v:{"route":list(world.eng.vehicle.getRoute(v)),"type":world.eng.vehicle.getTypeID(v)} for v in current["vehicles"]})
                    raw_file.write(json.dumps(current,allow_nan=False)+"\n")
                    raw_file.flush()
                    result["ticks"]+=1
                    if current["collisions"] or current["teleports"] or any(v not in static or (r["route"],r["type"])!=static[v] for v,r in current["route_type"].items()):
                        raise RuntimeError("NATIVE_SAFETY_ROUTE_TYPE_FAILURE")
                    completed=[]
                    for frozen,labels in active:
                        elapsed=int(round((current["time"]-frozen["time"])/.5))
                        for node,index in zip(nodes,range(16)):
                            frame=frozen["known_plans"][node][elapsed-1]
                            if frame["phase"]!=current["phases"][node] or frame["action"]!=actions[index]:
                                raise RuntimeError("CAUSAL_KNOWN_PLAN_LIVE_CLOCK_MISMATCH")
                        labels.tick(current)
                        if elapsed==160:
                            rows=labels.finish()
                            labels_file.write(json.dumps({"decision":frozen["decision"],"start_time":frozen["time"],"time":current["time"],"rows":rows},allow_nan=False)+"\n")
                            labels_file.flush()
                            result["complete_cohorts"]+=1
                            result["sample_rows"]+=len(rows)
                            completed.append(frozen["decision"])
                    active=[pair for pair in active if pair[0]["decision"] not in completed]
                    rewards.append(current["rewards"])
                rewards_file.write(json.dumps({"decision":decision,"time":current["time"],"native20tick_rewards":np.asarray(rewards,np.float32).mean(axis=0).tolist()},allow_nan=False)+"\n")
                rewards_file.flush()
                atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"time":current["time"],"cohorts":result["complete_cohorts"]})
                if decision%6==0:
                    print(f"[{stamp()}] H36 seed={seed} time={current['time']}/{cfg['seconds']} complete={result['complete_cohorts']} rows={result['sample_rows']} updates=0",flush=True)
        if active or result["complete_cohorts"]!=len(starts):
            raise RuntimeError("incomplete preplanned cohorts")
        result["status"]="RAW_COMPLETED_AUDIT_PENDING"
    except BaseException as exc:
        result.update(status="FAILED",exception_type=type(exc).__name__,exception=str(exc))
        print(f"[{stamp()}] H36 STOP {type(exc).__name__}: {exc}",flush=True)
    finally:
        if active:
            save_new(runtime/"partial_cohorts.json",[{"decision":f["decision"],"time":f["time"],"samples":f["samples"],"recorded_ticks":labels.ticks,"complete_labels_available":False} for f,labels in active])
        result.update(finished_utc=stamp(),wall_seconds=time.monotonic()-started)
        if world is not None:
            result.update(unfinished_ids=list(world.eng.vehicle.getIDList()),completed_trips=len(world.vehicles),completed_only_travel_time=float(np.mean(list(world.vehicles.values()))) if world.vehicles else None)
            if "observers" in locals():
                result.update(reward_observer_weights_unchanged=[weights(a.actor)+weights(a.critic) for a in observers]==initial_weights,optimizer_entries=[len(a.actor_opt.state)+len(a.critic_opt.state) for a in observers],buffer_rows=[len(a.buffer) for a in observers])
            world.eng.close()
        save_new(runtime/"result.json",result)
    raise SystemExit(0 if result["status"]=="RAW_COMPLETED_AUDIT_PENDING" else 1)


def execute_seed(reg:dict[str,Any],seed:int) -> dict[str,Any]:
    cfg=reg["settings"]
    runtime=Path(cfg["runtime_root"])/f"s{seed}"
    output=ROOT/cfg["output_root"]/f"s{seed}"
    verify(reg)
    output.mkdir(exist_ok=False)
    if json.loads((runtime/"status.json").read_text())["status"]!="READY":
        raise RuntimeError("already claimed/completed/failed; no retry")
    atomic_status(runtime/"status.json",{"status":"CLAIMED","controller_pid":os.getpid(),"started_utc":stamp()})
    env=dict(os.environ,SUMO_HOME="/usr/share/sumo",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="",PYTHONPATH=str(ROOT))
    with (runtime/"run.log").open("x") as log:
        try:
            outcome=subprocess.run([sys.executable,"-u",str(Path(__file__)),"--child","--seed",str(seed)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=cfg["run_timeout_seconds"])
            child_code=outcome.returncode
        except subprocess.TimeoutExpired:
            child_code=-9
            save_new(runtime/"supervisor_failure.json",{"reason":"REGISTERED_RUN_TIMEOUT","finished_utc":stamp(),"seed":seed})
    atomic_status(runtime/"status.json",{"status":"AUDIT_PENDING","child_code":child_code})
    hashes={}
    for path in runtime.rglob("*"):
        if path.is_file():
            target=output/"runtime_receipts"/path.relative_to(runtime)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
            if digest(path)!=digest(target):
                raise RuntimeError("runtime output sync SHA mismatch")
            hashes[str(target.relative_to(ROOT))]=digest(target)
    save_new(output/"sync_manifest.json",{"hashes":hashes,"child_code":child_code})
    audit=subprocess.run([sys.executable,"scripts/audit_h36_prediction.py","--seed",str(seed)],cwd=ROOT,env=env,capture_output=True,text=True,timeout=cfg["audit_timeout_seconds"])
    (output/"audit.log").write_text(audit.stdout+audit.stderr)
    report=json.loads((output/"independent_audit.json").read_text()) if (output/"independent_audit.json").exists() else {"status":"AUDIT_ENGINEERING_ERROR"}
    status={"status":"COMPLETED" if not child_code and not audit.returncode and report["status"]=="PASS" else "FAILED",
            "seed":seed,"child_code":child_code,"audit_code":audit.returncode,"audit_status":report["status"],"finished_utc":stamp()}
    save_new(output/"run_decision.json",status)
    atomic_status(runtime/"status.json",status)
    return status


def collect_batch(reg:dict[str,Any],seeds:list[int]) -> list[dict[str,Any]]:
    results=[]
    waiting=list(seeds)
    with ThreadPoolExecutor(max_workers=reg["settings"]["max_parallel"]) as pool:
        active={}
        for _ in range(min(len(waiting),reg["settings"]["max_parallel"])):
            seed=waiting.pop(0)
            active[pool.submit(execute_seed,reg,seed)]=seed
        failed=False
        while active:
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                seed=active.pop(future)
                try:
                    row=future.result()
                except BaseException as exc:
                    row={"status":"FAILED","seed":seed,"exception_type":type(exc).__name__,"exception":str(exc),"failure_scope":"CONTROLLER_ENGINEERING","finished_utc":stamp()}
                    save_new(ROOT/reg["settings"]["output_root"]/f"controller_failure_s{seed}.json",row)
                results.append(row)
                failed|=row["status"]!="COMPLETED"
            while waiting and not failed and len(active)<reg["settings"]["max_parallel"]:
                seed=waiting.pop(0)
                active[pool.submit(execute_seed,reg,seed)]=seed
    results.extend({"status":"NOT_STARTED_AFTER_FAILURE","seed":s} for s in waiting)
    return results


def run(reg:dict[str,Any]) -> None:
    cfg=reg["settings"]
    runtime,output=Path(cfg["runtime_root"]),ROOT/cfg["output_root"]
    with (runtime/"controller.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if json.loads((runtime/"status.json").read_text())["status"]!="READY":
            raise RuntimeError("controller already claimed/completed/failed")
        atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"stage":"TRAIN_CALIBRATION_COLLECTION"})
        outcomes=collect_batch(reg,[*cfg["train_seeds"],*cfg["calibration_seeds"]])
        final={"status":"STOPPED_COLLECTION_FAILURE","outcomes":outcomes,"fit_executed":False,"closed_loop_authorized":False}
        if all(r["status"]=="COMPLETED" for r in outcomes):
            verify(reg)
            atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"stage":"ONCE_FIT"})
            fit=subprocess.run([sys.executable,"scripts/fit_h36_prediction.py","--fit"],cwd=ROOT,capture_output=True,text=True,timeout=cfg["fit_timeout_seconds"])
            (output/"fit.log").write_text(fit.stdout+fit.stderr)
            final={"status":"STOPPED_FIT_OR_SELECTED_COVERAGE_FAILURE","outcomes":outcomes,"fit_code":fit.returncode,"closed_loop_authorized":False}
            if not fit.returncode:
                profile=json.loads((output/"model_manifest.json").read_text())
                save_new(output/"holdout_authorization.json",{"authorized_utc":stamp(),"seeds":cfg["holdout_seeds"],"model_sha":profile["model_sha"],"manifest_sha":digest(output/"model_manifest.json")})
                atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"stage":"FRESH_HELDOUT_COLLECTION"})
                outcomes+=collect_batch(reg,cfg["holdout_seeds"])
                final={"status":"STOPPED_HELDOUT_COLLECTION_FAILURE","outcomes":outcomes,"closed_loop_authorized":False}
                if all(r["status"]=="COMPLETED" for r in outcomes):
                    atomic_status(runtime/"status.json",{"status":"RUNNING","pid":os.getpid(),"stage":"EVALUATE_AND_INDEPENDENT_REVIEW"})
                    evaluate=subprocess.run([sys.executable,"scripts/fit_h36_prediction.py","--evaluate"],cwd=ROOT,capture_output=True,text=True,timeout=cfg["fit_timeout_seconds"])
                    (output/"evaluation.log").write_text(evaluate.stdout+evaluate.stderr)
                    final={"status":"STOPPED_EVALUATION_ENGINEERING_FAILURE","outcomes":outcomes,"evaluation_code":evaluate.returncode,"closed_loop_authorized":False}
                    if not evaluate.returncode:
                        decision=json.loads((output/"prediction_decision.json").read_text())
                        review=subprocess.run([sys.executable,"scripts/review_h36_prediction.py","--review"],cwd=ROOT,capture_output=True,text=True,timeout=cfg["review_timeout_seconds"])
                        (output/"outcome_review.log").write_text(review.stdout+review.stderr)
                        final={"status":decision["status"] if not review.returncode else "STOPPED_OUTCOME_REVIEW_FAILURE","outcomes":outcomes,"evaluation_code":evaluate.returncode,"review_code":review.returncode,"closed_loop_authorized":False,"next_requires_separate_registration":True}
        verify(reg)
        final["finished_utc"]=stamp()
        save_new(output/"controller_result.json",final)
        atomic_status(runtime/"status.json",final)
        print(json.dumps(final))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--child",action="store_true")
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    if args.run==args.child:
        raise ValueError("choose new registered full experiment or already claimed child")
    cfg=json.loads(SETTINGS.read_text())
    if args.child:
        child(json.loads((ROOT/cfg["output_root"]/"registration.json").read_text()),args.seed)
    else:
        run(prepare())
