"""Pure source-known FixedTime plan at road travel scale, never a traffic oracle."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET


def source_horizon(path:Path,decision_seconds:float=10.) -> dict[str,Any]:
    tree=ET.parse(path).getroot()
    incoming={f"{c.attrib['from']}_{c.attrib['fromLane']}" for c in tree.findall("connection") if "tl" in c.attrib}
    lanes=[lane.attrib for edge in tree.findall("edge") for lane in edge.findall("lane") if lane.attrib["id"] in incoming]
    if len(lanes)!=len(incoming) or not lanes or decision_seconds<=0:
        raise ValueError("complete finite native incoming geometry required")
    times=[float(l["length"])/float(l["speed"]) for l in lanes]
    if not all(math.isfinite(t) and t>0 for t in times):
        raise ValueError("positive source travel times required")
    median=statistics.median(times)
    return {"incoming_lanes":len(lanes),"median_length_m":statistics.median(float(l["length"]) for l in lanes),
        "median_free_seconds":median,"minimum_free_seconds":min(times),"maximum_free_seconds":max(times),
        "horizon_seconds":int(math.ceil(median/decision_seconds)*decision_seconds)}


def fixedtime_plan_frames(phase:Mapping[str,Any],greens:Sequence[str],horizon:float=80.,
                          step:float=.5,decision:float=10.,threshold:float=30.,yellow:float=3.) -> list[dict[str,Any]]:
    if (step,decision,threshold,yellow)!=(.5,10.,30.,3.) or horizon<=0 or horizon/step!=int(horizon/step):
        raise ValueError("registered native plan budget required")
    if len(greens)!=4 or len({len(g) for g in greens})!=1 or phase["green"] not in range(4):
        raise ValueError("complete native four green states required")
    if phase["yellow_target"] is not None or phase["state"]!=greens[phase["green"]] or phase["phase_age"]<0:
        raise ValueError("initial planning boundary must be an observed native green")
    current=deepcopy(dict(phase))
    result=[]
    action=current["green"]
    for tick in range(int(horizon/step)):
        if tick%int(decision/step)==0:
            if current["yellow_target"] is not None:
                raise ValueError("unsupported in-progress yellow at control decision")
            action=current["green"] if current["phase_age"]<threshold else (current["green"]+1)%4
        old=current
        target=old["yellow_target"]
        if target is not None:
            if old["phase_age"]<yellow-1e-9:
                current=dict(old,phase_age=old["phase_age"]+step)
            else:
                current={"green":target,"yellow_target":None,"phase_age":step,"state":greens[target]}
        elif action==old["green"]:
            current=dict(old,phase_age=old["phase_age"]+step)
        else:
            start,finish=greens[old["green"]],greens[action]
            state="".join("y" if a in "Gg" and b not in "Gg" else a for a,b in zip(start,finish))
            current={"green":old["green"],"yellow_target":action,"phase_age":step,"state":state}
        result.append({"offset":(tick+1)*step,"action":action,"phase":current})
    return result


def planned_availability(phase:Mapping[str,Any],greens:Sequence[str],link:int,horizon:float=80.) -> tuple[float,float]:
    if link<0 or any(link>=len(g) for g in greens):
        raise ValueError("complete native link index required")
    frames=fixedtime_plan_frames(phase,greens,horizon)
    first=0. if phase["state"][link]=="G" and frames[0]["phase"]["state"][link]=="G" else next((r["offset"] for r in frames if r["phase"]["state"][link]=="G"),horizon)
    total=.5*sum(r["phase"]["state"][link]=="G" for r in frames)
    return float(first),float(total)


def long_arrival_inputs(physical:Sequence[float],plan:tuple[float,float],style:int|None) -> list[float]:
    if len(physical)!=23 or style not in (None,0,1,2):
        raise ValueError("matched current physical and optional label block required")
    values=[*physical,*plan,*[float(style==k) if style is not None else 0. for k in range(3)]]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("finite causal long-arrival features required")
    return values
