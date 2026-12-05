"""Figure 8: vehicle trajectories along a signalised corridor and the phase timeline.

The run is a plain SUMO run of the generated mixed-autonomy route file with the
network's own fixed-time plans (no learned control), so the figure documents how the
four vehicle classes queue and discharge at a signal. Data are recorded from TraCI at
1 s resolution and saved to ``results/statistics/fig08_spacetime.npz`` before plotting.

Usage:
    python scripts/make_fig08_spacetime.py [--end 1200] [--seed 7] [--tls J18]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sumolib  # noqa: E402
import traci  # noqa: E402

from bhmtcrl.config import load_config  # noqa: E402
from bhmtcrl.env import MixedAutonomyEnv  # noqa: E402

CLASS_COLOR = {
    "behavior_calm": "#2b6cb0",
    "behavior_neutral": "#4c9f70",
    "behavior_aggressive": "#c0392b",
    "behavior_av": "#6b46c1",
}
CLASS_LABEL = {
    "behavior_calm": "Calm HDV",
    "behavior_neutral": "Neutral HDV",
    "behavior_aggressive": "Aggressive HDV",
    "behavior_av": "Automated",
}


def edge_angle(edge) -> float:
    shp = edge.getShape()
    (x0, y0), (x1, y1) = shp[0], shp[-1]
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def build_chain(net, start_edge: str, hops: int = 3):
    """Follow the straightest continuation from ``start_edge``."""
    chain = [net.getEdge(start_edge)]
    for _ in range(hops):
        cur = chain[-1]
        best, best_dev = None, 1e9
        for out in cur.getOutgoing():
            if out.getID().startswith(":"):
                continue
            dev = abs(edge_angle(out) - edge_angle(cur))
            dev = min(dev, 360 - dev)
            if dev < best_dev:
                best, best_dev = out, dev
        if best is None or best_dev > 45:
            break
        chain.append(best)
    return chain


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tls", default="J18")
    ap.add_argument("--start-edge", default="-E16")
    args = ap.parse_args()

    cfg = load_config(str(ROOT / "configs" / "default.yaml"))
    cfg["sim"]["end"] = args.end
    cfg["sim"]["seed"] = args.seed
    cfg["sim"]["clearance"] = 0
    cfg["emission"]["attribute_classes"] = False

    net = sumolib.net.readNet(str(ROOT / cfg["network"]["net_file"]))
    chain = build_chain(net, args.start_edge, hops=3)
    offsets, acc = [], 0.0
    for e in chain:
        offsets.append(acc)
        acc += e.getLength()
    edge_ids = [e.getID() for e in chain]
    print("corridor:", edge_ids, "total length", round(acc, 1))

    env = MixedAutonomyEnv(cfg, net=None)
    env.start()
    # env.start() pins every TLS to a fixed state for the learning loop; hand control
    # back to the network program so that the intrinsic fixed-time plan runs.
    for tid in net.getTrafficLights():
        traci.trafficlight.setProgram(tid.getID(), "0")
    rows = []          # (t, vid, class, s)
    phases = []        # (t, phase index)
    try:
        for t in range(args.end):
            traci.simulationStep()
            phases.append((t, traci.trafficlight.getPhase(args.tls)))
            for vid in traci.vehicle.getIDList():
                rid = traci.vehicle.getRoadID(vid)
                if rid in edge_ids:
                    s = offsets[edge_ids.index(rid)] + traci.vehicle.getLanePosition(vid)
                    rows.append((t, vid, traci.vehicle.getTypeID(vid), s))
    finally:
        env.close()

    arr = np.array([(r[0], r[3]) for r in rows], float)
    cls = np.array([r[2] for r in rows])
    vids = np.array([r[1] for r in rows])
    ph = np.array(phases)
    out = ROOT / "results" / "statistics" / "fig08_spacetime.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t=arr[:, 0], s=arr[:, 1], cls=cls, vid=vids, phase=ph[:, 1],
                        offsets=np.array(offsets), edge_len=np.array([e.getLength() for e in chain]),
                        edge_ids=np.array(edge_ids))
    print("saved", out, "points", len(arr), "classes", {c: int((cls == c).sum()) for c in set(cls)})

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True,
                                  gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08})
    for c, col in CLASS_COLOR.items():
        mv = cls == c
        if not mv.any():
            continue
        first = True
        for vid in np.unique(vids[mv]):
            m = mv & (vids == vid)
            order = np.argsort(arr[m, 0])
            ax.plot(arr[m, 0][order], arr[m, 1][order], color=col, lw=0.40, alpha=0.62,
                    solid_capstyle="round", label=CLASS_LABEL[c] if first else None,
                    rasterized=True)
            first = False
    for y in offsets[1:]:
        ax.axhline(y, color="0.75", lw=0.6, ls=":")
    ax.axhline(offsets[1], color="0.3", lw=1.0)
    ax.text(2, offsets[1] + 20, args.tls, fontsize=7, color="0.25")
    ax.set_ylabel("Distance along corridor (m)")
    ax.set_ylim(0, acc)
    from matplotlib.lines import Line2D
    proxies = [Line2D([0], [0], color=c, lw=1.6, label=CLASS_LABEL[k])
               for k, c in CLASS_COLOR.items()]
    ax.legend(handles=proxies, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              frameon=False, ncol=4, handlelength=1.6, handletextpad=0.4, columnspacing=1.4)
    ax.set_title(f"(a) Corridor trajectories under the fixed-time plan (seed {args.seed})",
                 fontsize=8.5, loc="left", pad=22)

    ax2.fill_between(ph[:, 0], 0, 1, where=ph[:, 1] == 0, color="#2b6cb0", step="post", lw=0, label="phase 1")
    ax2.fill_between(ph[:, 0], 0, 1, where=ph[:, 1] == 1, color="#4c9f70", step="post", lw=0, label="phase 2")
    ax2.fill_between(ph[:, 0], 0, 1, where=ph[:, 1] == 2, color="#c9a227", step="post", lw=0, label="phase 3")
    ax2.fill_between(ph[:, 0], 0, 1, where=ph[:, 1] == 3, color="#c0392b", step="post", lw=0, label="phase 4")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#2b6cb0", "#4c9f70", "#c9a227", "#c0392b")]
    ax2.legend(handles, ["p1", "p2", "p3", "p4"], fontsize=6, ncol=4, frameon=False,
               loc="center left", bbox_to_anchor=(1.005, 0.5), handlelength=1.0)
    ax2.set_xlabel("Simulation time (s)")
    ax2.set_ylabel("(b) Phase", fontsize=8)
    ax2.set_title("", fontsize=8)
    ax2.set_yticks([])
    ax2.set_ylim(0, 1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
        ax2.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7.5)
    ax2.tick_params(labelsize=7.5)
    fig.align_ylabels([ax, ax2])

    for ext in ("png", "pdf", "svg"):
        d = ROOT / "figures" / ext
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"fig08_spacetime.{ext}", dpi=600 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
    print("figures written")


if __name__ == "__main__":
    main()
