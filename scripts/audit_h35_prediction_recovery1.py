"""Independent streaming current-feature/label/native-boundary reconstruction."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_h33_live_gate import Review, physical_metrics, scheme_a, digest


def reference_rows(raw: dict,layout: list,nodes: list,greens: dict,actions: list,cfg: dict,seed: int,decision: int) -> list[dict]:
    links = {f"{r['tls']}:{r['index']}":r for r in layout}
    edges = {r["incoming_edge"] for r in layout}
    intents,q = {},Counter()
    for vehicle,r in raw["vehicles"].items():
        if r["edge"] in edges:
            first = r["first_tls"]
            key = f"{first[0]}:{int(first[1])}" if first else ""
            if key not in links or links[key]["incoming_edge"] != r["edge"]:
                raise ValueError("unknown incoming intent reference")
            intents[vehicle] = key
            q[key] += r["speed"] < .1
    output = []
    for vehicle in sorted(intents):
        r = raw["vehicles"][vehicle]
        lane = raw["lanes"][r["lane"]]
        distance = max(0.,lane["length"]-r["position"])
        if distance > 200.:
            continue
        link = links[intents[vehicle]]
        node = link["tls"]
        phase = raw["phases"][node]
        action = actions[nodes.index(node)]
        old,new = phase["state"][link["index"]],greens[node][action][link["index"]]
        leader = r["leader"]
        recv = raw["lanes"][link["receiver"]]
        startdelay = max(0.,3.-phase["phase_age"]) if phase["yellow_target"] is not None else 3. if action != phase["green"] else 0.
        ahead = sum(raw["vehicles"][v]["position"]>r["position"] and raw["vehicles"][v]["speed"]<.1 for v in lane["ids"])
        vector = [distance,r["speed"],r["acceleration"],lane["speed_limit"],
            min(200.,max(0.,leader["gap"])) if leader else 200.,leader["speed"] if leader else lane["speed_limit"],float(leader is not None),
            float(ahead),recv["occupancy_percent"]/100.,float(len(recv["ids"])),float(q[intents[vehicle]]),phase["phase_age"],startdelay,
            *[float(old==s) for s in "rGgsy"],*[float(new==s) for s in "rGgs"],float(action!=phase["green"])]
        output.append({"seed":seed,"decision":decision,"time":raw["time"],"vehicle":vehicle,"node":node,"movement":intents[vehicle],
            "incoming_edge":link["incoming_edge"],"via":link["via"],"receiver":link["receiver"],"action":action,
            "physical":vector,"style":r["style"],"eligible":[distance>20.,True,r["speed"]<.1]})
    for node in nodes:
        indices = [i for i,r in enumerate(output) if r["node"]==node and r["style"] is not None]
        key = f"35104:{seed}:{decision}:{node}"
        number = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little")
        shuffled = np.random.default_rng(number).permutation([output[i]["style"] for i in indices]).tolist()
        for i,style in zip(indices,shuffled):
            output[i]["permuted_style"] = int(style)
    for row in output:
        row.setdefault("permuted_style",None)
    return output


def audit(seed: int) -> None:
    cfg = json.loads((ROOT/"experiments/h35-individual-arrival-release/settings_runtime_recovery1.json").read_text())
    parent = ROOT/cfg["output_root"]
    output = parent/f"s{seed}"
    runtime = output/"runtime_receipts"
    result = json.loads((runtime/"result.json").read_text())
    metadata = json.loads((runtime/"metadata.json").read_text())
    nodes,layout,greens = metadata["node_order"],metadata["layout"],metadata["greens"]
    review,necessary = Review(),[]
    started = time.monotonic()
    reg = json.loads((parent/"registration.json").read_text())
    for group in ("hashes","protected_hashes","library_hashes","runtime_hashes"):
        for name,sha in reg[group].items():
            path = Path(name) if name.startswith("/") else ROOT/name
            review.check("registered_sha",digest(path)==sha,name)
    for name,sha in json.loads((output/"sync_manifest.json").read_text())["hashes"].items():
        review.check("output_sync_sha",digest(ROOT/name)==sha,name)
    tree = ET.parse(runtime/"inputs/network.net.xml").getroot()
    source = {(c.attrib["tl"],int(c.attrib["linkIndex"])):c.attrib for c in tree.findall("connection") if "tl" in c.attrib}
    sourcegreens = {logic.attrib["id"]:[p.attrib["state"] for p in logic.findall("phase") if "y" not in p.attrib["state"] and any(c in p.attrib["state"] for c in "Gg")] for logic in tree.findall("tlLogic")}
    review.check("all16_four_native_phases",len(nodes)==16 and set(nodes)==set(sourcegreens) and len(layout)==192)
    review.close("native_phase_source",greens,sourcegreens)
    for m in layout:
        s = source[(m["tls"],m["index"])]
        review.check("native_link_source",(m["incoming"],m["receiver"],m["via"],m["incoming_edge"])==(f"{s['from']}_{s['fromLane']}",f"{s['to']}_{s['toLane']}",s["via"],s["from"]))
    static = {v.attrib["id"]:(v.find("route").attrib["edges"].split(),v.attrib.get("type")) for v in ET.parse(runtime/"inputs/traffic.rou.xml").getroot().findall("vehicle")}
    vias = {m["via"]:f"{m['tls']}:{m['index']}" for m in layout}
    previous = json.loads((runtime/"initial_tick.json").read_text())
    departed = {v:previous["time"] for v in previous["vehicles"]}
    completed = {}
    ticks=windows=rows_total=collisions=teleports=negative=unknowns=0
    queue_sum=delay_sum=0.
    yellow = dict.fromkeys(nodes,0.)
    styles,eligible_counts,event_counts,censored_counts = Counter(),[0]*3,[0]*3,[0]*3
    with gzip.open(runtime/"raw.jsonl.gz","rt") as raw_stream,gzip.open(runtime/"windows.jsonl.gz","rt") as windows_stream,gzip.open(runtime/"labels.jsonl.gz","rt") as labels_stream:
        window = samples = event_times = changed = lost = None
        for line in raw_stream:
            raw = json.loads(line)
            if ticks % 20 == 0:
                window = json.loads(windows_stream.readline())
                review.close("window_start_clock",window["time"],previous["time"])
                review.check("window_index",window["decision"]==ticks//20)
                expected_actions = []
                for node in nodes:
                    if previous["phases"][node]["phase_age"]<10.:
                        expected_actions.append(previous["phases"][node]["green"])
                    else:
                        pressures = [sum(previous["detector_count"][m["incoming"]]-previous["detector_count"][m["receiver"]] for m in layout if m["tls"]==node and greens[node][action][m["index"]] in "Gs") for action in range(4)]
                        expected_actions.append(int(np.argmax(pressures)))
                review.close("native_maxpressure_actual_action",window["actions"],expected_actions)
                samples = reference_rows(previous,layout,nodes,greens,window["actions"],cfg,seed,ticks//20)
                review.close("current_physical_style_permutation",window["samples"],samples)
                event_times = {r["vehicle"]:[None,None,None] for r in samples}
                changed = dict.fromkeys(event_times,False)
                lost = dict.fromkeys(event_times,False)
                rewards = []
            review.close("clock",raw["time"],previous["time"]+.5)
            review.check("tick_window_alignment",raw["decision"]==ticks//20 and raw["interval_tick"]==ticks%20 and raw["actions"]==window["actions"])
            metric = physical_metrics(raw,metadata["roads"])
            review.close("physical_stopped_queue_signed_delay",raw["metrics"],metric)
            queue_sum+=metric["queue"]
            delay_sum+=metric["delay"]
            negative+=sum(n["delay"]<0 for n in metric["nodes"].values())
            reward = [scheme_a(raw,metadata["roads"][n],metadata["out_roads"][n]) for n in nodes]
            review.close("native_float32_scheme_a",raw["rewards"],reward)
            rewards.append(reward)
            for i,node in enumerate(nodes):
                before,after,action = previous["phases"][node],raw["phases"][node],raw["actions"][i]
                target = before["yellow_target"]
                if target is not None:
                    review.check("yellow_target_fixed",action==target)
                    if yellow[node]<3.-1e-9:
                        predicted = {"green":before["green"],"yellow_target":target,"phase_age":before["phase_age"]+.5,"state":before["state"]}
                        yellow[node]+=.5
                    else:
                        predicted = {"green":target,"yellow_target":None,"phase_age":.5,"state":greens[node][target]}
                        review.close("minimum_yellow",yellow[node],3.)
                        yellow[node]=0.
                elif action==before["green"]:
                    predicted = {"green":action,"yellow_target":None,"phase_age":before["phase_age"]+.5,"state":greens[node][action]}
                else:
                    state = "".join("y" if a in "Gg" and b not in "Gg" else a for a,b in zip(greens[node][before["green"]],greens[node][action]))
                    predicted = {"green":before["green"],"yellow_target":action,"phase_age":.5,"state":state}
                    yellow[node]=.5
                review.close("actual_phase_clock",after,predicted)
            collisions+=len(raw["collisions"])
            teleports+=len(raw["teleports"])
            for v,r in raw["vehicles"].items():
                review.check("current_synthetic_type_label",r["style"]==cfg["style_types"].get(r["type"]))
                guard = raw["route_type"][v]
                review.check("immutable_route_type",v in static and (guard["route"],guard["type"])==static[v])
                if r["leader"]:
                    leader = r["leader"]
                    review.check("current_leader_speed",leader["id"] in raw["vehicles"] and abs(leader["speed"]-raw["vehicles"][leader["id"]]["speed"])<1e-9)
            for v in raw["departed"]:
                departed[v]=raw["time"]
            for v in raw["arrived"]:
                review.check("arrived_registered_departure",v in departed)
                if v in departed:
                    completed[v]=raw["time"]-departed[v]
            elapsed=raw["time"]-window["time"]
            for sample in samples:
                v=sample["vehicle"]
                now,before=raw["vehicles"].get(v),previous["vehicles"].get(v)
                times=event_times[v]
                if now is None:
                    lost[v] |= times[1] is None
                    continue
                if sample["eligible"][0] and times[0] is None and now["edge"]==sample["incoming_edge"] and raw["lanes"][now["lane"]]["length"]-now["position"]<=20.:
                    times[0]=elapsed
                if sample["eligible"][2] and times[2] is None and now["speed"]>=.5:
                    times[2]=elapsed
                if before and before["edge"]==sample["incoming_edge"]:
                    realized=vias.get(now["lane"])
                    match=realized==sample["movement"] or (not realized and now["lane"]==sample["receiver"] and before["first_tls"] and f"{before['first_tls'][0]}:{int(before['first_tls'][1])}"==sample["movement"])
                    if match:
                        times[1]=elapsed if times[1] is None else times[1]
                        if sample["eligible"][0] and times[0] is None:
                            times[0]=elapsed
                    elif realized:
                        changed[v]=True
            ticks+=1
            if ticks%20==0 and not (raw["teleports"] or raw["collisions"]):
                line=labels_stream.readline()
                if line:
                    label=json.loads(line)
                    expected=[]
                    for sample in samples:
                        times=event_times[sample["vehicle"]]
                        row=dict(sample,event=[int(t is not None) if e else None for t,e in zip(times,sample["eligible"])],
                            restricted_time=[float(t if t is not None else 10.) if e else None for t,e in zip(times,sample["eligible"])],
                            censored=[bool(e and t is None) for t,e in zip(times,sample["eligible"])],
                            intent_realization_changed=changed[sample["vehicle"]],lost_without_observed_release=lost[sample["vehicle"]])
                        expected.append(row)
                        styles[str(row["style"])]+=1
                        for target in range(3):
                            eligible_counts[target]+=row["eligible"][target]
                            event_counts[target]+=row["event"][target] or 0
                            censored_counts[target]+=row["censored"][target]
                    review.close("complete_window_all_event_censor_labels",label["rows"],expected)
                    review.close("complete_window_reward_target",label["native20tick_rewards"],np.asarray(rewards,np.float32).mean(axis=0).tolist())
                    review.close("complete_label_clock",label["time"],raw["time"])
                    rows_total+=len(samples)
                    windows+=1
                else:
                    review.check("explicit_missing_final_window",result["status"]=="FAILED")
            previous=raw
        review.check("no_extra_windows",not windows_stream.readline())
        review.check("no_extra_labels",not labels_stream.readline())
    review.close("recorded_window_tick_counts",[result["ticks"],result["complete_windows"],result["sample_rows"]],[ticks,windows,rows_total])
    review.check("zero_actual_policy_updates",result["rl_updates"]==0 and result["reward_observer_weights_unchanged"] and result["optimizer_entries"]==[0]*16 and result["buffer_rows"]==[0]*16)
    review.check("unfinished_censoring_retained",set(result["unfinished_ids"])==set(previous["vehicles"]))
    review.close("completed_trips",result["completed_trips"],len(completed))
    if completed:
        review.close("completed_only_tt",result["completed_only_travel_time"],float(np.mean(list(completed.values()))))
    horizon=cfg["smoke_seconds"] if seed==cfg["smoke_seed"] else cfg["seconds"]
    if result["status"]!="RAW_COMPLETED_AUDIT_PENDING" or ticks!=horizon/.5 or windows!=horizon/10:
        necessary.append("INCOMPLETE_REGISTERED_HORIZON:"+result.get("exception",result["status"]))
    if collisions or teleports:
        necessary.append(f"NATIVE_COLLISION_{collisions}_TELEPORT_{teleports}")
    report={"status":"ARITHMETIC_OR_HASH_FAIL" if review.fail_counts else "FAIL_NECESSARY_COLLECTION_GATE" if necessary else "PASS",
        "seed":seed,"checks_passed":sum(review.pass_counts.values()),"checks_failed":sum(review.fail_counts.values()),
        "pass_categories":review.pass_counts,"fail_categories":review.fail_counts,"failures":review.failures,"necessary_failures":necessary,
        "ticks":ticks,"windows":windows,"sample_rows":rows_total,"collision_count":collisions,"teleport_count":teleports,
        "eligible_counts":eligible_counts,"event_counts":event_counts,"censored_counts":censored_counts,"style_rows":styles,
        "negative_signed_delay_rows":negative,"partial_queue_accounting_only":queue_sum/ticks if ticks else None,
        "partial_signed_delay_accounting_only":delay_sum/ticks if ticks else None,
        "completed_trips":len(completed),"unfinished_count":len(previous["vehicles"]),"control_gain_established":False,
        "wall_seconds":time.monotonic()-started}
    with (output/"independent_audit.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print(json.dumps({k:report[k] for k in ("status","seed","checks_passed","checks_failed","ticks","sample_rows","necessary_failures")}))
    if report["status"]!="PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    audit(parser.parse_args().seed)
