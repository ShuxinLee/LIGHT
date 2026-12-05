"""Figure generation for the BH-MTCRL manuscript.

All result figures are drawn directly from files under ``results/``; nothing is
hand-edited.  Each figure is written to PNG (600 dpi), PDF and SVG.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FIG = ROOT / "figures"
C_BLUE = "#1f4e79"
C_CYAN = "#2aa1b8"
C_GREY = "#7f8c8d"
C_GREEN = "#2e7d5b"
C_LBLUE = "#8ec6dd"
C_RED = "#b03a2e"
PALETTE = ["#1f4e79", "#2aa1b8", "#2e7d5b", "#8ec6dd", "#7f8c8d", "#b03a2e", "#c9a227", "#5b5ea6"]


def style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.grid": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, name: str):
    for sub in ("png", "pdf", "svg"):
        d = FIG / sub
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.{sub}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# --------------------------------------------------------------------- Fig 1
def fig1():
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3f8", ec=C_BLUE, fs=7.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.07",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, ls="-", color="#333333"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", color=color,
                                     lw=0.8, mutation_scale=8, linestyle=ls,
                                     shrinkA=1, shrinkB=1))

    # row 1 - the physical system
    box(0.3, 6.25, 2.9, 0.95, "Behaviour-heterogeneous\nmixed-autonomy traffic\n"
        "$B_e=[p_c,p_n,p_g,p_{av}]$", fc="#e8f4f0", ec=C_GREEN)
    box(3.55, 6.25, 2.9, 0.95, "Behaviour-aware transition\n$h_e=F(B_e,Z_e)$ + instantaneous\n"
        "emission accounting")
    box(6.8, 6.25, 2.9, 0.95, "Carbon-aware reward\n$E_{net}$, $TTT$, queue overflow")
    arrow(3.2, 6.72, 3.55, 6.72)
    arrow(6.45, 6.72, 6.8, 6.72)

    # row 2 - the two policies
    box(0.6, 4.45, 3.3, 0.95, "Group-based route guidance\nPPO, 60 s epoch, allocation over $K$ paths")
    box(6.1, 4.45, 3.3, 0.95, "Multi-agent signal control\nMAPPO, 5 s decision, per intersection")
    arrow(5.1, 6.25, 3.6, 5.4, ls="--")
    arrow(7.2, 6.25, 7.5, 5.4, ls="--")
    ax.annotate("", xy=(6.1, 4.93), xytext=(3.9, 4.93),
                arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=C_CYAN))
    ax.text(5.0, 5.06, "arrivals $\\leftrightarrow$ capacity", ha="center", fontsize=6.0,
            color=C_CYAN)

    # row 3 - joint critic
    box(2.55, 2.85, 4.9, 0.85, "Shared joint action-value critic  $Q_\\phi(S,e_r,e_s)$",
        fc="#f5eee0", ec="#c9a227")
    arrow(2.5, 4.45, 3.6, 3.7)
    arrow(7.5, 4.45, 6.4, 3.7)

    # row 4 - two mechanisms
    box(0.9, 1.35, 3.6, 0.9, "Cross-policy counterfactual\ncredit assignment  $A_r^{cf}$, $A_s^{cf}$, $I_{rs}$",
        fc="#f5eee0", ec="#c9a227")
    box(5.5, 1.35, 3.6, 0.9, "Multi-timescale return\n$\\sum_{j<m}\\gamma^j r_{t+j}$, bootstrap $\\gamma^m$")
    arrow(3.8, 2.85, 2.9, 2.25)
    arrow(6.2, 2.85, 7.1, 2.25)

    # row 5 - objective
    box(1.7, 0.12, 6.6, 0.8, "min $E_{net}$   s.t.   $TTT\\leq(1+\\varepsilon)TTT_{ref}$\n"
        "queue / detour / safety constraints", fc="#e8f4f0", ec=C_GREEN, fs=6.6)
    arrow(2.7, 1.35, 4.0, 0.9)
    arrow(7.3, 1.35, 6.0, 0.9)
    save(fig, "fig01_framework")


# --------------------------------------------------------------------- Fig 2
def fig2():
    from bhmtcrl.behavior import CLASSES, PROFILES
    comp = json.load(open(ROOT / "data/processed/behavior_composition_full.json", encoding="utf-8"))
    tw = comp["trip_weighted_shares"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.4), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    ax = axes[0]
    vals = [tw["calm_share"], tw["neutral_share"], tw["aggressive_share"]]
    bars = ax.bar(["Calm", "Neutral", "Aggressive"], vals,
                  color=[C_LBLUE, C_GREY, C_RED], width=0.62, edgecolor="#333333", lw=0.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v*100:.1f}%", ha="center", fontsize=6.8)
    ax.set_ylabel("Share of classified trips")
    ax.set_ylim(0, 0.85)
    ax.set_title("a  Real-world composition\n($n$=4.52 million trips)", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    x = np.arange(len(CLASSES))
    acc = [float(PROFILES[c]["accel"]) for c in CLASSES]
    dec = [abs(float(PROFILES[c]["decel"])) for c in CLASSES]
    ax.bar(x - 0.19, acc, 0.36, label="accel", color=C_BLUE, edgecolor="#333333", lw=0.4)
    ax.bar(x + 0.19, dec, 0.36, label="decel", color=C_CYAN, edgecolor="#333333", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Calm", "Neutral", "Aggr.", "AV"])
    ax.set_ylabel("m s$^{-2}$")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("b  Longitudinal limits", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[2]
    hw = [{"calm": 2.20, "neutral": 2.05, "aggressive": 1.80, "av": 1.55}[c] for c in CLASSES]
    tau = [float(PROFILES[c]["tau"]) for c in CLASSES]
    ax.bar(x - 0.19, hw, 0.36, label="saturation headway", color=C_GREEN, edgecolor="#333333", lw=0.4)
    ax.bar(x + 0.19, tau, 0.36, label="desired time gap", color=C_LBLUE, edgecolor="#333333", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Calm", "Neutral", "Aggr.", "AV"])
    ax.set_ylabel("s")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("c  Car-following and discharge", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig02_behavior")


# --------------------------------------------------------------------- Fig 3
def fig3():
    fig, ax = plt.subplots(figsize=(6.9, 2.3))
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 3)
    ax.axis("off")
    for k in range(0, 301, 5):
        ax.plot([k, k], [1.55, 1.68], color=C_GREY, lw=0.35)
    for k in range(0, 301, 60):
        ax.plot([k, k], [1.35, 1.9], color=C_BLUE, lw=0.9)
        ax.add_patch(Rectangle((k, 0.95), 60, 0.28, fc="#dce9f3", ec=C_BLUE, lw=0.5, alpha=0.85))
        ax.text(k + 30, 1.09, "route epoch $k$", ha="center", va="center", fontsize=6.2)
        if k < 300:
            ax.annotate("", xy=(k + 58, 0.6), xytext=(k + 2, 0.6),
                        arrowprops=dict(arrowstyle="<->", lw=0.5, color=C_GREY))
            ax.text(k + 30, 0.42, "$m=12$ signal steps", ha="center", fontsize=5.8, color=C_GREY)
    ax.plot([0, 300], [2.3, 2.3], color=C_GREEN, lw=0.9, marker="o", ms=2.4)
    ax.text(150, 2.45, "signal decision every 5 s", ha="center", fontsize=6.6, color=C_GREEN)
    ax.text(0, 2.85, "Multi-timescale structure: semi-Markov routing over 60 s epochs, "
            "signal control at 5 s", fontsize=7.2)
    ax.text(0, 0.05, "Return of a routing action: $R_k=\\sum_{j=0}^{m-1}\\gamma^j r_{t+j}$, "
            "bootstrap with $\\gamma^{m}$", fontsize=6.6)
    save(fig, "fig03_multiscale")


# --------------------------------------------------------------------- Fig 4
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.axis("off")
    cells = {(0, 1): "$Q_{00}$\n(ref, ref)", (1, 1): "$Q_{10}$\n(opt route, ref signal)",
             (0, 0): "$Q_{01}$\n(ref route, opt signal)", (1, 0): "$Q_{11}$\n(opt, opt)"}
    for (i, j), t in cells.items():
        fc = "#f5eee0" if (i, j) == (1, 0) else "#eef3f8"
        ax.add_patch(Rectangle((0.4 + i * 1.6, 0.4 + j * 1.6), 1.5, 1.5, fc=fc,
                               ec=C_BLUE, lw=0.6))
        ax.text(0.4 + i * 1.6 + 0.75, 0.4 + j * 1.6 + 0.75, t, ha="center", va="center",
                fontsize=6.4)
    ax.text(1.15, 0.05, "reference signal", ha="center", fontsize=6.6)
    ax.text(2.75, 0.05, "optimised signal", ha="center", fontsize=6.6)
    ax.text(0.12, 1.15, "ref.\nroute", va="center", fontsize=6.6, rotation=90)
    ax.text(0.12, 2.75, "opt.\nroute", va="center", fontsize=6.6, rotation=90)
    ax.text(0, 3.85, "a  Counterfactual 2x2 design", fontsize=7.5, style="italic")

    ax = axes[1]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 2.5), 2.4, 1.1, boxstyle="round,pad=0.05",
                                fc="#eef3f8", ec=C_BLUE, lw=0.7))
    ax.text(1.3, 3.05, "global state $S_t$\n$(16\\times36)$", ha="center", va="center", fontsize=6.4)
    ax.add_patch(FancyBboxPatch((0.1, 0.5), 2.4, 1.5, boxstyle="round,pad=0.05",
                                fc="#f7f7f7", ec=C_GREY, lw=0.7))
    ax.text(1.3, 1.25, "action embeddings\n$e_r$ (7)   $e_s$ (64)", ha="center", va="center",
            fontsize=6.4)
    ax.add_patch(FancyBboxPatch((3.0, 1.2), 1.7, 1.3, boxstyle="round,pad=0.05",
                                fc="#f5eee0", ec="#c9a227", lw=0.8))
    ax.text(3.85, 1.85, "$Q_\\phi(S,e_r,e_s)$", ha="center", va="center", fontsize=7)
    ax.annotate("", xy=(3.0, 2.2), xytext=(2.5, 2.9),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333"))
    ax.annotate("", xy=(3.0, 1.65), xytext=(2.5, 1.4),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333"))
    ax.text(4.85, 2.75, "$A_r^{cf}=Q_{11}-Q_{01}$", fontsize=6.6)
    ax.text(4.85, 1.95, "$A_s^{cf}=Q_{11}-Q_{10}$", fontsize=6.6)
    ax.text(4.85, 1.15, "$I_{rs}=Q_{11}-Q_{10}$\n$\\quad-Q_{01}+Q_{00}$", fontsize=6.6)
    ax.text(0, 3.85, "b  Shared critic and credit decomposition", fontsize=7.5, style="italic")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig04_counterfactual")


# --------------------------------------------------------------------- Fig 5
def fig5():
    import sumolib
    net = sumolib.net.readNet(str(ROOT / "data/raw/changsha4x4/changsha4x4.net.xml"),
                              withPrograms=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    for e in net.getEdges():
        if e.getID().startswith(":"):
            continue
        (x1, y1), (x2, y2) = e.getFromNode().getCoord(), e.getToNode().getCoord()
        ax.plot([x1, x2], [y1, y2], color="#b8c6cf", lw=1.4, solid_capstyle="round", zorder=1)
    for tls in net.getTrafficLights():
        n = net.getNode(tls.getID())
        ax.plot(*n.getCoord(), marker="s", ms=4.2, mfc=C_BLUE, mec="white", mew=0.5, zorder=4)
    import xml.etree.ElementTree as ET
    root = ET.parse(str(ROOT / "data/raw/changsha4x4/changsha4x4.rou.xml")).getroot()
    first_edge = {}
    for v in root.findall("vehicle"):
        r = v.find("route")
        if r is not None and r.get("edges"):
            first_edge.setdefault(r.get("edges").split()[0], 0)
            first_edge[r.get("edges").split()[0]] += 1
    mx = max(first_edge.values()) if first_edge else 1
    for eid, c in first_edge.items():
        try:
            e = net.getEdge(eid)
        except KeyError:
            continue
        (x1, y1), (x2, y2) = e.getFromNode().getCoord(), e.getToNode().getCoord()
        ax.plot([x1, x2], [y1, y2], color=C_CYAN, lw=0.6 + 3.2 * c / mx, alpha=0.75,
                solid_capstyle="round", zorder=3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Changsha 4x4 sub-network: 16 signalised intersections,\n"
                 "80 links, 9,310 vehicles (line width = departure volume)", fontsize=7.4)
    save(fig, "fig05_network")


FIGURES = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default="1,2,3,4,5")
    args = ap.parse_args()
    style()
    for k in args.fig.split(","):
        FIGURES[k.strip()]()


if __name__ == "__main__":
    main()

