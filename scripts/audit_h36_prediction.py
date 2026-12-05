"""Independent streaming H36 full current-cohort/native-safety reconstruction."""
from __future__ import annotations

from collections import Counter
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_h33_live_gate import Review,physical_metrics,scheme_a,digest


def expected_phase(before:dict,action:int,greens:list[str]) -> dict[str,Any]:
    target=before["yellow_target"]
    if target is not None:
        if before["phase_age"]<3.-1e-9:
            return dict(before,phase_age=before["phase_age"]+.5)
        return {"green":target,"yellow_target":None,"phase_age":.5,"state":greens[target]}
    if action==before["green"]:
        return dict(before,phase_age=before["phase_age"]+.5)
    state="".join("y" if a in "Gg" and b not in "Gg" else a for a,b in zip(greens[before["green"]],greens[action]))
    return {"green":before["green"],"yellow_target":action,"phase_age":.5,"state":state}


def reference_rows(raw:dict,layout:list,nodes:list,greens:dict,actions:list,cfg:dict,
                   seed:int,decision:int,plans:dict) -> list[dict]:
    links={f"{m['tls']}:{m['index']}":m for m in layout}
    edges={m["incoming_edge"] for m in layout}
    intents,queues={},Counter()
    for v,r in raw["vehicles"].items():
        if r["edge"] in edges:
            first=r["first_tls"]
            key=f"{first[0]}:{int(first[1])}" if first else ""
            if key not in links or links[key]["incoming_edge"]!=r["edge"]:
                raise ValueError("unmapped current incoming intent")
            intents[v]=key
            queues[key]+=r["speed"]<.1
    output=[]
    for v in sorted(intents):
        r=raw["vehicles"][v]
        lane=raw["lanes"][r["lane"]]
        distance=max(0.,lane["length"]-r["position"])
        if distance<=200.:
            continue
        if distance>lane["length"]+1e-9:
            raise ValueError("outside initial current geometry")
        link=links[intents[v]]
        node=link["tls"]
        p=raw["phases"][node]
        a=actions[nodes.index(node)]
        old,new=p["state"][link["index"]],greens[node][a][link["index"]]
        leader=r["leader"]
        recv=raw["lanes"][link["receiver"]]
        ahead=sum(raw["vehicles"][c]["speed"]<.1 and raw["vehicles"][c]["position"]>r["position"] for c in lane["ids"])
        vector=[distance,r["speed"],r["acceleration"],lane["speed_limit"],
            min(200.,max(0.,leader["gap"])) if leader else 200.,leader["speed"] if leader else lane["speed_limit"],float(leader is not None),
            float(ahead),recv["occupancy_percent"]/100.,float(len(recv["ids"])),float(queues[intents[v]]),p["phase_age"],3. if a!=p["green"] else 0.,
            *[float(old==c) for c in "rGgsy"],*[float(new==c) for c in "rGgs"],float(a!=p["green"])]
        index=link["index"]
        frames=plans[node]
        first=0. if old=="G" and frames[0]["phase"]["state"][index]=="G" else next((f["offset"] for f in frames if f["phase"]["state"][index]=="G"),80.)
        output.append({"seed":seed,"decision":decision,"time":raw["time"],"vehicle":v,"node":node,"movement":intents[v],
            "incoming_edge":link["incoming_edge"],"via":link["via"],"receiver":link["receiver"],"action":a,"physical":vector,"style":r["style"],"eligible":[True,False,False],
            "plan":[float(first),.5*sum(f["phase"]["state"][index]=="G" for f in frames)],"current_phase":p["green"]})
    for node in nodes:
        ids=[i for i,r in enumerate(output) if r["node"]==node and r["style"] is not None]
        key=f"{cfg['permutation_seed']}:{seed}:{decision}:{node}"
        rng=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little")
        shuffled=np.random.default_rng(rng).permutation([output[i]["style"] for i in ids]).tolist()
        for i,style in zip(ids,shuffled):
            output[i]["permuted_style"]=int(style)
    for r in output:
        r.setdefault("permuted_style",None)
    return output


def audit(seed:int) -> None:
    cfg=json.loads((ROOT/"experiments/h36-source-scaled-long-arrival/settings_prediction_v1.json").read_text())
    parent=ROOT/cfg["output_root"]
    output=parent/f"s{seed}"
    runtime=output/"runtime_receipts"
    result=json.loads((runtime/"result.json").read_text())
    meta=json.loads((runtime/"metadata.json").read_text())
    review,necessary=Review(),[]
    started=time.monotonic()
    reg=json.loads((parent/"registration.json").read_text())
    for group in ("hashes","protected_hashes","library_hashes","runtime_hashes"):
        for name,sha in reg[group].items():
            review.check("frozen_source_input_library_sha",digest(Path(name) if name.startswith("/") else ROOT/name)==sha,name)
    for name,sha in json.loads((output/"sync_manifest.json").read_text())["hashes"].items():
        review.check("output_sync_sha",digest(ROOT/name)==sha,name)
    nodes,layout,greens=meta["node_order"],meta["layout"],meta["greens"]
    net=ET.parse(runtime/"inputs/network.net.xml").getroot()
    source={(c.attrib["tl"],int(c.attrib["linkIndex"])):c.attrib for c in net.findall("connection") if "tl" in c.attrib}
    sourcegreens={l.attrib["id"]:[p.attrib["state"] for p in l.findall("phase") if "y" not in p.attrib["state"] and any(c in p.attrib["state"] for c in "Gg")] for l in net.findall("tlLogic")}
    review.check("all16_native4_source",len(nodes)==16 and len(layout)==192 and set(nodes)==set(sourcegreens))
    review.close("source_native_greens",greens,sourcegreens)
    for m in layout:
        c=source[(m["tls"],m["index"])]
        review.check("source_mapping",(m["incoming"],m["receiver"],m["via"],m["incoming_edge"])==(f"{c['from']}_{c['fromLane']}",f"{c['to']}_{c['toLane']}",c["via"],c["from"]))
    static={v.attrib["id"]:(v.find("route").attrib["edges"].split(),v.attrib.get("type")) for v in ET.parse(runtime/"inputs/traffic.rou.xml").getroot().findall("vehicle")}
    vias={m["via"]:f"{m['tls']}:{m['index']}" for m in layout}
    previous=json.loads((runtime/"initial_tick.json").read_text())
    departed={v:previous["time"] for v in previous["vehicles"]}
    trips={}
    ticks=windows=cohort_count=rows_total=negative=collisions=teleports=0
    queue_sum=delay_sum=0.
    style_rows=Counter()
    event_count=censored_count=lost_count=changed_count=0
    active=[]
    with gzip.open(runtime/"raw.jsonl.gz","rt") as raw_file,gzip.open(runtime/"cohorts.jsonl.gz","rt") as cohorts,gzip.open(runtime/"labels.jsonl.gz","rt") as labels,gzip.open(runtime/"interval_rewards.jsonl.gz","rt") as interval_rewards:
        actions=rewards=None
        for line in raw_file:
            raw=json.loads(line)
            if ticks%20==0:
                decision=ticks//20
                actions=[p["green"] if p["phase_age"]<30. else (p["green"]+1)%4 for p in [previous["phases"][n] for n in nodes]]
                rewards=[]
                if ticks%40==0 and ticks*.5<=cfg["seconds"]-80:
                    frozen=json.loads(cohorts.readline())
                    review.close("predefined_start",[frozen["decision"],frozen["time"]],[decision,previous["time"]])
                    review.close("cohort_native_current_actions",frozen["actions"],actions)
                    for i,node in enumerate(nodes):
                        current=previous["phases"][node]
                        action=actions[i]
                        frames=[]
                        for offset in range(160):
                            if offset%20==0:
                                action=current["green"] if current["phase_age"]<30. else (current["green"]+1)%4
                            current=expected_phase(current,action,greens[node])
                            frames.append({"offset":(offset+1)*.5,"action":action,"phase":current})
                        review.close("source_only_plan_rebuilt_before_labels",frozen["known_plans"][node],frames)
                    samples=reference_rows(previous,layout,nodes,greens,actions,cfg,seed,decision,frozen["known_plans"])
                    review.close("current_physical_scope_plan_label_permutation",frozen["samples"],samples)
                    active.append({"frozen":frozen,"samples":samples,"times":dict.fromkeys([r["vehicle"] for r in samples]),"lost":dict.fromkeys([r["vehicle"] for r in samples],False),"changed":dict.fromkeys([r["vehicle"] for r in samples],False)})
            review.close("continuous_clock",raw["time"],previous["time"]+.5)
            review.close("native_interval_action_alignment",[raw["decision"],raw["interval_tick"],raw["actions"]],[ticks//20,ticks%20,actions])
            metric=physical_metrics(raw,meta["roads"])
            review.close("stopped_sum_node_signed_delay",raw["metrics"],metric)
            queue_sum+=metric["queue"]
            delay_sum+=metric["delay"]
            negative+=sum(r["delay"]<0 for r in metric["nodes"].values())
            reward=[scheme_a(raw,meta["roads"][n],meta["out_roads"][n]) for n in nodes]
            review.close("native_scheme_a_pertick",raw["rewards"],reward)
            rewards.append(reward)
            for i,node in enumerate(nodes):
                before=previous["phases"][node]
                if before["yellow_target"] is not None:
                    review.check("committed_yellow_action_fixed",actions[i]==before["yellow_target"])
                review.close("original_native_phase_clock",raw["phases"][node],expected_phase(before,actions[i],greens[node]))
            collisions+=len(raw["collisions"])
            teleports+=len(raw["teleports"])
            for v,r in raw["vehicles"].items():
                review.check("observed_type_label",r["style"]==cfg["style_types"].get(r["type"]))
                guard=raw["route_type"][v]
                review.check("immutable_route_type",v in static and (guard["route"],guard["type"])==static[v])
                if r["leader"]:
                    leader=r["leader"]
                    review.check("observed_current_leader_speed",leader["id"] in raw["vehicles"] and abs(leader["speed"]-raw["vehicles"][leader["id"]]["speed"])<1e-9)
            for v in raw["departed"]:
                departed[v]=raw["time"]
            for v in raw["arrived"]:
                review.check("registered_arrived_departure",v in departed)
                if v in departed:
                    trips[v]=raw["time"]-departed[v]
            finished=[]
            for group in active:
                f=group["frozen"]
                elapsed=raw["time"]-f["time"]
                index=int(round(elapsed/.5))-1
                for i,node in enumerate(nodes):
                    frame=f["known_plans"][node][index]
                    review.close("frozen_known_plan_actual_frame",[frame["phase"],frame["action"]],[raw["phases"][node],actions[i]])
                for sample in group["samples"]:
                    v=sample["vehicle"]
                    now,before=raw["vehicles"].get(v),previous["vehicles"].get(v)
                    if now is None:
                        group["lost"][v]|=group["times"][v] is None
                        continue
                    hit=now["edge"]==sample["incoming_edge"] and raw["lanes"][now["lane"]]["length"]-now["position"]<=20.
                    if before and before["edge"]==sample["incoming_edge"]:
                        realized=vias.get(now["lane"])
                        hit|=bool(realized==sample["movement"] or (not realized and now["lane"]==sample["receiver"] and before["first_tls"] and f"{before['first_tls'][0]}:{int(before['first_tls'][1])}"==sample["movement"]))
                        group["changed"][v]|=bool(realized and realized!=sample["movement"])
                    if hit and group["times"][v] is None:
                        group["times"][v]=float(elapsed)
                if index==159 and not (raw["teleports"] or raw["collisions"]):
                    record=json.loads(labels.readline())
                    expected=[]
                    for s in group["samples"]:
                        t=group["times"][s["vehicle"]]
                        expected.append(dict(s,arrival_event=int(t is not None),arrival_restricted_time=float(t if t is not None else 80.),arrival_censored=t is None,
                            intent_realization_changed=group["changed"][s["vehicle"]],lost_without_observed_arrival=group["lost"][s["vehicle"]]))
                        event_count+=t is not None
                        censored_count+=t is None
                        lost_count+=group["lost"][s["vehicle"]]
                        changed_count+=group["changed"][s["vehicle"]]
                        style_rows[str(s["style"])]+=1
                    review.close("complete_initial_cohort_arrival_censor_labels",record["rows"],expected)
                    review.close("fixed80s_label_clock",[record["decision"],record["start_time"],record["time"]],[f["decision"],f["time"],f["time"]+80.])
                    cohort_count+=1
                    rows_total+=len(expected)
                    finished.append(f["decision"])
            active=[g for g in active if g["frozen"]["decision"] not in finished]
            ticks+=1
            if ticks%20==0 and not (raw["teleports"] or raw["collisions"]):
                target=json.loads(interval_rewards.readline())
                review.close("native20tick_reward_mean",target["native20tick_rewards"],np.asarray(rewards,np.float32).mean(axis=0).tolist())
                review.close("native20tick_reward_clock",[target["decision"],target["time"]],[ticks//20-1,raw["time"]])
                windows+=1
            previous=raw
        review.check("no_extra_cohorts_labels_rewards",not cohorts.readline() and not labels.readline() and not interval_rewards.readline())
    review.close("recorded_counts",[result["ticks"],result["complete_cohorts"],result["sample_rows"]],[ticks,cohort_count,rows_total])
    review.check("zero_actual_updates_weights_optimizers_buffers",result["rl_updates"]==result["prediction_fit_updates"]==0 and result["reward_observer_weights_unchanged"] and result["optimizer_entries"]==[0]*16 and result["buffer_rows"]==[0]*16)
    review.check("unfinished_retained",set(result["unfinished_ids"])==set(previous["vehicles"]))
    review.close("completed_trips",result["completed_trips"],len(trips))
    if trips:
        review.close("completed_only_tt",result["completed_only_travel_time"],float(np.mean(list(trips.values()))))
    if (ticks,windows,cohort_count)!=(3600,180,87) or result["status"]!="RAW_COMPLETED_AUDIT_PENDING" or active:
        necessary.append("INCOMPLETE_REGISTERED_FULL_HORIZON")
    review.check("registered_actual_seed",result["seed"]==seed and seed in [*cfg["train_seeds"],*cfg["calibration_seeds"],*cfg["holdout_seeds"]])
    if collisions or teleports:
        necessary.append(f"COLLISION_{collisions}_TELEPORT_{teleports}")
    report={"status":"ARITHMETIC_OR_SHA_FAIL" if review.fail_counts else "FAIL_NECESSARY_SMOKE_GATE" if necessary else "PASS",
        "seed":seed,"checks_passed":sum(review.pass_counts.values()),"checks_failed":sum(review.fail_counts.values()),"pass_categories":review.pass_counts,"fail_categories":review.fail_counts,
        "failures":review.failures,"necessary_failures":necessary,"ticks":ticks,"native_reward_windows":windows,"complete_cohorts":cohort_count,"sample_rows":rows_total,
        "event_rows":event_count,"censored_rows":censored_count,"lost_without_arrival":lost_count,"intent_change_rows":changed_count,"style_rows":style_rows,
        "collision_count":collisions,"teleport_count":teleports,"negative_signed_delay_rows":negative,"queue_accounting_only":queue_sum/ticks if ticks else None,
        "signed_delay_accounting_only":delay_sum/ticks if ticks else None,"completed_trips":len(trips),"unfinished_count":len(previous["vehicles"]),
        "control_or_prediction_gain_established":False,"wall_seconds":time.monotonic()-started}
    with (output/"independent_audit.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print(json.dumps({k:report[k] for k in ("status","checks_passed","checks_failed","ticks","complete_cohorts","sample_rows","necessary_failures")}))
    if report["status"]!="PASS":
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    audit(parser.parse_args().seed)
