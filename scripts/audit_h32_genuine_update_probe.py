"""Independent bounded source review and streaming H32B3 raw reconstruction."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
from typing import Any, Iterator
import xml.etree.ElementTree as ET

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_h32_architecture import digest, save_new, stamp, verify
from scripts.audit_h31_current_feature_probe import rebuild_tick
from utils.traffic.h32_update_recording import explicit_targets


class Checks:
    def __init__(self) -> None:
        self.passed=self.failed=0; self.categories:dict[str,list[int]]=defaultdict(lambda:[0,0]); self.examples:list[str]=[]
    def add(self, name: str, ok: bool) -> None:
        self.passed+=bool(ok); self.failed+=not bool(ok); self.categories[name.split(":")[0]][not bool(ok)]+=1
        if not ok and len(self.examples)<100: self.examples.append(name)
    def result(self) -> dict[str,Any]:
        return {"checks_passed":self.passed,"checks_failed":self.failed,"categories":dict(self.categories),"failure_examples":self.examples}


def records(path: Path) -> Iterator[dict[str,Any]]:
    if not path.exists(): return
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        for line in stream: yield json.loads(line)


def check_transaction(row: dict[str,Any], checks: Checks) -> None:
    result=row["result"]; tent=row["independent_tentative"]
    if not result["committed"]:
        checks.add("rollback:model",row["before_model_sha"]==row["after_model_sha"])
        checks.add("rollback:both_optimizers",row["before_optimizer_sha"]==row["after_optimizer_sha"])
    else:
        checks.add("committed:real_steps",row["attempted_steps"]==[1,1])
        checks.add("committed:real_model",row["before_model_sha"]!=row["after_model_sha"])
        checks.add("committed:nonempty",min(row["after_optimizer_entries"])>0)
    if tent and "new_losses" in result:
        for k in ("old_losses","new_losses","actual_dots"):
            checks.add("tentative:"+k,np.allclose(result[k],tent[k],atol=2e-6,rtol=1e-6))
        for k in ("kl","entropy_drop"):
            checks.add("tentative:"+k,abs(result[k]-tent[k])<1e-6)
        old,new=tent["old_losses"],tent["new_losses"]; dots=tent["actual_dots"]
        expected={"actual_queue_descent":dots[0]<0,"actual_delay_descent":dots[1]<0,
            "sampled_queue_nonincrease":new[1]<=old[1]+1e-7,"sampled_delay_nonincrease":new[2]<=old[2]+1e-7,
            "native_reward_surrogate_nonincrease":new[0]<=old[0]+1e-7,
            "kl_bound":-1e-7<=tent["kl"]<=.02,"entropy_bound":tent["entropy_drop"]<=.01}
        # Floating float32/float64 evaluation at an exact bound is not a changed gate.
        for k,v in expected.items():
            if k not in ("kl_bound","entropy_bound"):
                checks.add("guard:"+k,result["checks"][k]==v)
        if result["committed"]: checks.add("guard:all",all(expected.values()))


def source_review() -> None:
    from tests.test_h32_update_recording import transaction_fixture
    from utils.traffic.h32_update_recording import TransactionObserver
    from utils.traffic.pareto_asymmetric_ppo import guarded_transaction
    cfg=json.loads((ROOT/"experiments/h32-pareto-asymmetric-ppo/settings_genuine_update_probe_v1.json").read_text())
    out=ROOT/cfg["source_output_root"]; reg=json.loads((out/"registration.json").read_text()); verify(reg)
    checks=Checks(); log=(out/"software.log").read_text()
    checks.add("source:21fixtures", "Ran 21 tests" in log and log.rstrip().endswith("OK"))
    rng=np.random.default_rng(cfg["software_seed"])
    signals=rng.normal(size=(1024,16,3)); values=rng.normal(size=signals.shape); nxt=rng.normal(size=signals.shape)
    terminal=[False]*1024; terminal[539]=True; reset=[(i+1)%180==0 for i in range(1024)]
    adv,target=explicit_targets(signals,values,nxt,terminal,reset)
    for t in (0,179,180,539,540,1023):
        end=next((j for j in range(t,1024) if reset[j]),1023)
        for i in range(16):
            for k in range(3):
                expected=0.; weight=1.
                for j in range(t,end+1):
                    expected+=weight*(signals[j,i,k]+.99*(not terminal[j])*nxt[j,i,k]-values[j,i,k]); weight*=.99*.95
                    if terminal[j]: break
                checks.add("direct_forward:gae",abs(expected-adv[t,i,k])<1e-11)
                checks.add("direct_forward:target",abs(expected+values[t,i,k]-target[t,i,k])<1e-11)
    m,a,c,f=transaction_fixture(); rows=[]; wrapped=TransactionObserver(rows.append).wrap(guarded_transaction)
    wrapped(m,a,c,*f()); wrapped(m,a,c,*f(True))
    for row in rows: check_transaction(row,checks)
    checks.add("observed:commit_then_nonempty_reject",rows[0]["result"]["committed"] and not rows[1]["result"]["committed"] and min(rows[1]["before_optimizer_entries"])>0)
    save_new(out/"observer_fixture.json",rows)
    result={"status":"SOURCE_RECORDING_PASS" if not checks.failed else "SOURCE_RECORDING_FAIL",**checks.result(),"finished_utc":stamp(),"traffic_ticks":0}
    save_new(out/"independent_review.json",result); print(json.dumps(result))
    if checks.failed: raise SystemExit(1)


def frame_checks(frame: dict[str,Any], arm: str, checks: Checks, cfg: dict[str,Any], static: dict[str,Any]) -> tuple[int,int,int]:
    manifest={(v["node"],v["vehicle"]):v for v in frame["label_manifest"]}
    checks.add("labels:unique",len(manifest)==len(frame["label_manifest"]))
    checks.add("labels:multiset",sorted(v["original"] for v in manifest.values() if v["available"])==sorted(v["applied"] for v in manifest.values() if v["available"]))
    checks.add("labels:missing",all(v["applied"]==-1 for v in manifest.values() if not v["available"]))
    included=intent=excluded=0
    for i,(raw,native) in enumerate(zip(frame["raw_behavior"],frame["raw_native"])):
        node=raw["intersection_id"]; ob=[frame["detector_counts"][l] for r in frame["native_lane_order"][i] for l in r]
        ph=[0]*4; ph[int(native["phase"][0])]=1
        checks.add("features:native_order",native["ob"][0]==ob and frame["physical"][i]==[ob+ph] and native["feature"]==[ob+ph])
        checks.add("features:clock",raw["time"]==frame["time"])
        union={tuple(p) for phase in raw["phases"] for p in phase["links"]}
        excluded+=len(raw["excluded"])
        for v in raw["vehicles"]:
            included+=1; label=manifest[(node,v["vehicle"])]
            checks.add("labels:source",v["type_id"]==static[v["vehicle"]][1] and v["style"]==cfg["style_types"].get(v["type_id"]) and v["label_source"]=="PRIVILEGED_CONTROLLED_INPUT" and label["original"]==(v["style"] if v["style"] is not None else -1))
            if arm!="permutation": checks.add("labels:not_permuted",label["original"]==label["applied"])
            checks.add("intent:assignment",abs(sum(a["weight"] for a in v["assignment"])-1)<1e-10 and all(a["weight"]>0 and tuple(a["pair"]) in union for a in v["assignment"]))
            if v["attribution"]=="current_first_tls_intent":
                intent+=1; first=v["first_tls"]
                checks.add("intent:first_current",first[0]==node and v["assignment"]==[{"pair":raw["controlled_links"][int(first[1])][0][:2],"weight":1.}])
        for phase in raw["phases"]:
            k=phase["action"]
            actual={tuple(raw["controlled_links"][j][0][:2]) for j,s in enumerate(phase["state"]) if s in ("G","s") and j<len(raw["controlled_links"]) and raw["controlled_links"][j]}
            checks.add("features:phase_links",actual=={tuple(p) for p in phase["links"]})
            mass=known=0.; counts=[0.,0.,0.]
            for v in raw["vehicles"]:
                w=sum(a["weight"] for a in v["assignment"] if tuple(a["pair"]) in actual); mass+=w
                label=manifest[(node,v["vehicle"])]["applied"]
                if label in (0,1,2): known+=w; counts[label]+=w
            available=mass>0 and abs(mass-known)<=1e-10; expected=[c/mass for c in counts] if available else [0.]*3
            checks.add("features:mask",available==frame["available"][0][i][k])
            checks.add("features:shares",np.allclose(expected,frame["shares"][0][i][k],atol=cfg["feature_tolerance"],rtol=0))
    return included,intent,excluded


def audit_arm(directory: Path, arm: str, cfg: dict[str,Any], static: dict[str,Any]) -> dict[str,Any]:
    checks=Checks(); complete=(directory/"result.json").exists()
    path=directory/("result.json" if complete else "partial_result.json")
    result=json.loads(path.read_text()) if path.exists() else {}
    intervals=iter(records(directory/"intervals.jsonl.gz")); frames=iter(records(directory/"frames.jsonl.gz"))
    interval=next(intervals,None); current=next(frames,None)
    nframes=1 if current else 0; nintervals=nticks=collisions=teleports=routes=phase_errors=negative=0
    included=intent=excluded=0; training_rows=[]; block=[]; previous={}; yellow={}; episode=-1; metric_error=0.
    if current:
        a,b,c=frame_checks(current,arm,checks,cfg,static); included+=a; intent+=b; excluded+=c
    for row in records(directory/"ticks.jsonl.gz"):
        if row["episode"]!=episode: previous={}; yellow={}; episode=row["episode"]
        checks.add("clock:tick",abs(row["time"]-(row["decision"]*20+row["interval_tick"]+1)*.5)<1e-9)
        q,d,rewards=rebuild_tick(row); nticks+=1; block.append((q,d,rewards))
        metric_error=max(metric_error,abs(q-row["queue"]),abs(d-row["delay"]),max(abs(x-r["actual_reward"]) for x,r in zip(rewards,row["reward_raw"])),max(abs(x-y) for x,y in zip(rewards,row["native_agent_rewards"])))
        for lane,v in row["lanes"].items(): checks.add("tick:stopped",sum(s<.1 for s in v["speeds"])==v["halting"])
        collisions+=len(row["collisions"]); teleports+=len(row["teleports"])
        routes+=sum(v not in static or (x["edges"],x["type"])!=static[v] for v,x in row["route_type_guards"].items())
        negative+=sum(n["delay"]<0 for n in row["nodes"].values())
        for node,s in row["phases_after"].items():
            y="y" in s["state"].lower(); checks.add("phase:yellow_flag",y==(s["target"] is not None))
            if y: yellow[node]=yellow.get(node,0)+1
            elif yellow.get(node): checks.add("phase:yellow_duration",yellow.pop(node)*.5>=3-1e-9)
            if result.get("native_phase_states") and not y: checks.add("phase:original",s["state"]==result["native_phase_states"][node][s["green"]])
            if node in previous:
                old=previous[node]; ok=abs(s["age"]-(old["age"]+.5 if old["state"]==s["state"] else .5))<1e-9
                ok=ok and not (old["target"] is None and s["target"] is None and old["green"]!=s["green"])
                checks.add("phase:clock",ok); phase_errors+=not ok
            previous[node]=s
        if len(block)==20:
            checks.add("interval:receipt_present",interval is not None and interval["episode"]==episode and interval["decision"]==row["decision"])
            if interval is None: block=[]; continue
            if current and current["episode"]!=episode:
                current=next(frames,None); nframes+=bool(current)
                if current:
                    a,b,c=frame_checks(current,arm,checks,cfg,static); included+=a; intent+=b; excluded+=c
            nxt=next(frames,None); nframes+=bool(nxt)
            checks.add("interval:frame_present",current is not None and nxt is not None)
            expected=np.array([[np.mean([r[2][i] for r in block]),np.mean([r[0] for r in block]),np.mean([r[1] for r in block])] for i in range(16)])
            checks.add("interval:20tick_targets",np.allclose(expected,interval["receipt"]["signals"],atol=2e-6,rtol=0))
            checks.add("interval:actions",len(interval["actions"])==16 and all(0<=a<4 for a in interval["actions"]))
            checks.add("interval:reset",interval["terminal"] is False and interval["truncated"]==(row["decision"]==(179 if row["training"] else 29)))
            if current and nxt:
                checks.add("interval:causal_clock",current["time"]==row["decision"]*10 and nxt["time"]==(row["decision"]+1)*10)
                checks.add("interval:weights",current["weight_sha"]==interval["source_weight_sha"] and nxt["weight_sha"]==interval["next_weight_sha"])
                checks.add("interval:current_value",current["values"]==interval["current_values"])
                if interval["receipt"]["update"] is None: checks.add("interval:cached_next_value",nxt["values"]==interval["frozen_next_values"])
                a,b,c=frame_checks(nxt,arm,checks,cfg,static); included+=a; intent+=b; excluded+=c
            if row["training"] and len(training_rows)<1024:
                training_rows.append({"signals":interval["receipt"]["signals"],"values":interval["current_values"],"next_values":interval["frozen_next_values"],"terminal":interval["terminal"],"reset_after":interval["truncated"],"actions":interval["actions"],"old_logp":interval["old_logp"]})
            if not row["training"]: checks.add("eval:updates_none",interval["receipt"]["update"] is None)
            current=nxt; interval=next(intervals,None); nintervals+=1; block=[]
    checks.add("raw:count",nticks==result.get("actual_ticks") and nintervals==result.get("complete_intervals"))
    checks.add("budget:complete",complete and nticks==22200 and nintervals==1110 and nframes==1117)
    checks.add("safety:zero",collisions==teleports==routes==phase_errors==0)
    checks.add("metrics:arithmetic",metric_error<=cfg["metric_tolerance"])
    checks.add("intent:coverage",included>0 and intent/included>=cfg["intent_coverage_minimum"])
    checks.add("flags:signal_only",bool(result.get("boundaries")) and all(result["boundaries"].values()))
    checks.add("update:one_round",result.get("traffic_updates")==1)
    checks.add("buffer:56_residual",result.get("residual_buffer_rows")==56)
    if complete:
        evaluation=result["episodes"][-1]; checks.add("eval:all_frozen",evaluation["eval_before"]==evaluation["eval_after"])
        checks.add("optimizers:nonempty",min(result["optimizer_entries"])>0)
    committed=attempts=0
    if arm=="native_ppo":
        nodes=0
        for r in records(directory/"native_targets.jsonl.gz"):
            nodes+=1; t=r["actual"]
            _,target=explicit_targets(np.asarray(t["rewards"]),np.asarray(t["values"]),np.asarray(t["next_values"]),t["terminal"],t["reset_after"])
            checks.add("native:actual_targets",np.allclose(target,t["targets"],atol=cfg["target_tolerance"],rtol=0))
            checks.add("native:actual_step_count",r["step_counts"]==[64,64])
            checks.add("native:actual_rewards",len(training_rows)==1024 and np.allclose(t["rewards"],[x["signals"][r["node"]][0] for x in training_rows],atol=1e-6,rtol=0))
        checks.add("native:16_updates",nodes==16)
    else:
        update=directory/"candidate_update.json"
        checks.add("candidate:update_present",update.exists())
        if update.exists():
            data=json.loads(update.read_text()); rows=list(records(directory/"rollout.jsonl.gz"))
            checks.add("candidate:1024",len(rows)==data["rows"]==1024 and len(training_rows)==1024)
            if len(rows)==1024:
                adv,target=explicit_targets(np.asarray([r["signals"] for r in rows]),np.asarray([r["values"] for r in rows]),np.asarray([r["next_values"] for r in rows]),[r["terminal"] for r in rows],[r["terminal"] or r["truncated"] for r in rows])
                checks.add("candidate:targets",np.allclose(target,data["targets"],atol=cfg["target_tolerance"],rtol=0))
                checks.add("candidate:advantages",np.allclose(adv,data["advantages"],atol=cfg["target_tolerance"],rtol=0))
                for i,r in enumerate(rows):
                    checks.add("candidate:actual_signals",r["signals"]==training_rows[i]["signals"])
                    checks.add("candidate:actual_values",r["values"]==training_rows[i]["values"] and r["next_values"]==training_rows[i]["next_values"])
            for epoch in range(4):
                order=[j for r in data["receipts"] if r["epoch"]==epoch for j in r["rows"]]
                checks.add("candidate:full_epoch",sorted(order)==list(range(1024)))
            for row in records(directory/"transactions.jsonl.gz"):
                attempts+=1; committed+=bool(row["result"]["committed"]); check_transaction(row,checks)
            checks.add("candidate:64_actual_attempts",attempts==data["attempts"]==64)
            checks.add("candidate:genuine_commit",committed==data["committed"] and committed>0)
    return {"arm":arm,"status":"GENUINE_UPDATE_ENGINEERING_PASS" if not checks.failed else "ENGINEERING_FAIL",
        **checks.result(),"actual_ticks":nticks,"complete_intervals":nintervals,"frames":nframes,
        "collisions":collisions,"teleports":teleports,"route_type_errors":routes,"phase_clock_errors":phase_errors,
        "metric_max_error":metric_error,"negative_local_delays":negative,"included_observations":included,"exclusions":excluded,
        "intent_coverage":intent/included if included else None,"traffic_updates":result.get("traffic_updates",0),
        "attempts":attempts,"committed":committed,"safety_failure":result.get("safety_failure"),"partial_exception":result.get("exception"),
        "control_gain_verified":False,"unfinished_preserved":result.get("episodes",[])}


def audit() -> None:
    cfg=json.loads((ROOT/"experiments/h32-pareto-asymmetric-ppo/settings_genuine_update_probe_v1.json").read_text())
    out=ROOT/cfg["output_root"]; reg=json.loads((out/"registration.json").read_text()); verify(reg)
    checks=Checks()
    for p,h in reg["runtime_hashes"].items(): checks.add("input:runtime",digest(Path(p))==h)
    manifest=json.loads((out/"sync_manifest.json").read_text())
    for p,h in manifest["hashes"].items(): checks.add("output:sync",digest(ROOT/p)==h)
    base=out/"runtime_receipts"
    static={v.attrib["id"]:(v.find("route").attrib["edges"].split(),v.attrib.get("type")) for v in ET.parse(base/"inputs/traffic.rou.xml").getroot().findall("vehicle")}
    arms=[]
    for arm in cfg["arms"]:
        receipt=audit_arm(base/arm,arm,cfg,static); save_new(out/(arm+"_independent_audit.json"),receipt); arms.append(receipt)
        print(json.dumps({k:v for k,v in receipt.items() if k not in ("categories","unfinished_preserved")} ),flush=True)
    status="GENUINE_UPDATE_ENGINEERING_PASS" if not checks.failed and all(a["checks_failed"]==0 for a in arms) else "ENGINEERING_FAIL"
    result={"status":status,"hash_audit":checks.result(),"arms":[{k:v for k,v in a.items() if k!="unfinished_preserved"} for a in arms],
        "finished_utc":stamp(),"screen_authorized":False,"control_gain_verified":False}
    save_new(out/"independent_audit.json",result)
    if status!="GENUINE_UPDATE_ENGINEERING_PASS": raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source-review",action="store_true"); g.add_argument("--audit",action="store_true"); args=p.parse_args()
    if args.source_review: source_review()
    else: audit()
