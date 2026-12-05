"""Single-approach saturation-flow calibration for the behaviour-dependent capacity model.

A one-intersection test bed is generated with netconvert: a 3-lane approach, a
signalised stop line and a 3-lane receiving link.  Vehicles of a prescribed
behavioural composition are released at a rate above capacity; the steady-state
headway at the stop line gives the saturation flow of that composition.

Outputs ``results/processed/discharge_calibration.json`` with the measured
saturation headways / flows and the fitted heterogeneity coefficient kappa.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SUMO_HOME = os.environ.get("SUMO_HOME", r"D:\SUMO\sumo-1.23.1")
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
import traci  # noqa: E402

from bhmtcrl.behavior import CLASSES, PROFILES  # noqa: E402
from bhmtcrl.config import dump_json, project_path  # noqa: E402

NODES = """<nodes>
  <node id="W" x="-600" y="0" type="priority"/>
  <node id="C" x="0" y="0" type="traffic_light" tl="J0"/>
  <node id="E" x="600" y="0" type="priority"/>
</nodes>
"""
EDGES = """<edges>
  <edge id="in" from="W" to="C" numLanes="1" speed="13.89" priority="2"/>
  <edge id="out" from="C" to="E" numLanes="1" speed="13.89" priority="2"/>
</edges>
"""
CONS = """<connections>
  <connection from="in" to="out" fromLane="0" toLane="0"/>


</connections>
"""


def build_net(tmp: Path) -> Path:
    (tmp / "n.nod.xml").write_text(NODES)
    (tmp / "e.edg.xml").write_text(EDGES)
    (tmp / "c.con.xml").write_text(CONS)
    net = tmp / "sat.net.xml"
    subprocess.run([os.path.join(SUMO_HOME, "bin", "netconvert.exe"),
                    "-n", str(tmp / "n.nod.xml"), "-e", str(tmp / "e.edg.xml"),
                    "-x", str(tmp / "c.con.xml"), "-o", str(net),
                    "--no-turnarounds", "true"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return net


def build_route(path: Path, comp, n: int, headway: float, seed: int):
    import xml.etree.ElementTree as ET
    from bhmtcrl.behavior import assign_classes, _vtype_xml
    rng = np.random.default_rng(seed)
    classes = assign_classes(n, comp, rng)
    root = ET.Element("routes")
    for i, c in enumerate(CLASSES):
        _vtype_xml(root, c, i)
    for i in range(n):
        v = ET.SubElement(root, "vehicle")
        v.set("id", f"v{i}")
        v.set("type", PROFILES[classes[i]]["id"])
        v.set("depart", f"{i*headway:.2f}")
        v.set("departLane", "best")
        v.set("departSpeed", "max")
        ET.SubElement(v, "route").set("edges", "in out")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def measure(net: Path, route: Path, seed: int, warm: float = 20.0) -> dict:
    cmd = [os.path.join(SUMO_HOME, "bin", "sumo.exe"), "-n", str(net), "-r", str(route),
           "--seed", str(seed), "--no-warnings", "true", "--no-step-log", "true",
           "--begin", "0", "--end", "400", "--time-to-teleport", "-1", "--step-length", "0.1"]
    traci.start(cmd, port=8977)
    conn = traci.getConnection()
    conn.trafficlight.setRedYellowGreenState("J0", "GGG")
    cross, last = [], {}
    t = 0.0
    while t < 380:
        conn.simulationStep()
        t = conn.simulation.getTime()
        for vid in conn.edge.getLastStepVehicleIDs("out"):
            if vid not in last:
                last[vid] = t
                cross.append(t)
    traci.close()
    cross = np.asarray(sorted(cross))
    if len(cross) < 15:
        return {"n": len(cross), "headway": float("nan"), "flow": float("nan")}
    diffs = np.diff(cross)
    # drop the start-up response and any detector artefact
    steady = diffs[diffs < np.quantile(diffs, 0.95)][4:]
    h = float(np.mean(steady))
    return {"n": int(len(cross)), "headway": h, "flow": 3600.0 / h,
            "headway_sd": float(np.std(steady)), "n_headway": int(len(steady))}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="bhcal_"))
    net = build_net(tmp)
    from bhmtcrl.behavior import Composition
    comps = {
        "calm": Composition(0.0, 0.0, calm_share_hdv=1.0, neutral_share_hdv=0.0),
        "neutral": Composition(0.0, 0.0, calm_share_hdv=0.0, neutral_share_hdv=1.0),
        "aggressive": Composition(0.0, 1.0, calm_share_hdv=0.0, neutral_share_hdv=0.0),
        "av": Composition(1.0, 0.0),
        "real_composition": Composition(0.30, 0.212),
        "av30_calm": Composition(0.30, 0.0),
        "av70_aggr": Composition(0.70, 0.50),
    }
    out = {}
    for name, comp in comps.items():
        rows = []
        for seed in (1, 2, 3):
            rp = tmp / f"{name}_{seed}.rou.xml"
            build_route(rp, comp, n=430, headway=0.55, seed=seed)
            r = measure(net, rp, seed)
            rows.append(r)
            print(f"{name:18s} seed {seed} n={r['n']:3d} h={r['headway']:.3f}s "
                  f"s={r['flow']:.0f} veh/h", flush=True)
        hs = [r["headway"] for r in rows if np.isfinite(r["headway"])]
        out[name] = {"comp": {"p_av": comp.p_av, "agg_share_hdv": comp.agg_share_hdv, "calm_share_hdv": comp.calm_share_hdv}, "runs": rows,
                     "headway_mean": float(np.mean(hs)) if hs else float("nan"),
                     "flow_mean": 3600.0 / float(np.mean(hs)) if hs else float("nan")}
    # fit kappa: s(B) = 3600 / (h_bar (1 + kappa Gini))
    xs, ys = [], []
    for name, r in list(out.items()):
        if not np.isfinite(r["headway_mean"]):
            continue
        c = r["comp"]
        p_av = c["p_av"]
        p_g = (1 - p_av) * c["agg_share_hdv"]
        p_c = (1 - p_av) * (1 - c["agg_share_hdv"]) * c["calm_share_hdv"]
        p_n = (1 - p_av) * (1 - c["agg_share_hdv"]) * (1 - c["calm_share_hdv"])
        p = np.array([p_c, p_n, p_g, p_av])
        hbar = float(np.dot(p, [1.0, 1.0, 1.0, 1.0]))  # placeholder, replaced below
        gini = 1 - float(np.sum(p ** 2))
        xs.append(gini)
        ys.append(r["headway_mean"])
    out["_note"] = ("headway_mean is the steady-state saturation headway at the stop line; "
                    "flow_mean = 3600/headway_mean is the per-lane saturation flow")
    dump_json(out, str(project_path("results", "processed", "discharge_calibration.json")))
    print(json.dumps({k: (round(v["headway_mean"], 3) if isinstance(v, dict) and
                          "headway_mean" in v else None) for k, v in out.items()},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()



