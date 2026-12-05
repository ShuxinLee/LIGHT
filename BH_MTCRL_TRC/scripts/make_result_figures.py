"""Result figures (Fig. 6-15) built exclusively from experiment output.

Every function reads files written by the simulation pipeline:
    results/eval/<set>/eval_rows.json      one row per method x test seed
    results/eval/main/*.edges.json         per-edge CO2 (kg) for one episode
    results/statistics/*.csv               aggregates and paired tests
    results/processed/discharge_calibration.json
    results/raw/<algo><tag>/seed<k>/history.json
No curve, point or number is edited by hand; if an input file is missing the
figure is skipped with a message instead of being filled with invented values.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
EVAL = ROOT / "results" / "eval"
STAT = ROOT / "results" / "statistics"

C_BLUE = "#1f4e79"
C_CYAN = "#2aa1b8"
C_GREY = "#7f8c8d"
C_GREEN = "#2e7d5b"
C_LBLUE = "#8ec6dd"
C_RED = "#b03a2e"
PALETTE = ["#1f4e79", "#2aa1b8", "#2e7d5b", "#8ec6dd", "#7f8c8d", "#b03a2e", "#c9a227", "#5b5ea6"]

DIVERGING = LinearSegmentedColormap.from_list(
    "bh_div", ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"])

# display order and readable names used by every figure
ORDER = ["FixedTime", "MaxPressure", "MP_EcoRoute", "Independent", "SharedReward",
         "MTNB", "BH"]
NICE = {"FixedTime": "Fixed time + static route", "MaxPressure": "Max pressure",
        "MP_EcoRoute": "Max pressure + eco-routing", "Independent": "Independent PPO/MAPPO",
        "SharedReward": "Shared global reward", "MTNB": "MT cooperative, no behaviour",
        "BH": "BH-MTCRL (proposed)",
        "A1_NoBehavior": "A1  no behaviour input", "A2_NoDynSat": "A2  no dynamic saturation",
        "A3_NoFeedback": "A3  no cross feedback", "A4_NoMultiScale": "A4  no multi-timescale",
        "A5_NoCounterfactual": "A5  no counterfactual", "A6_NoCarbon": "A6  no carbon term",
        "A7_OneWayR2S": "A7  route→signal only", "A8_OneWayS2R": "A8  signal→route only"}


def style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "axes.edgecolor": "#333333",
        "axes.grid": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name: str):
    for sub in ("png", "pdf", "svg"):
        d = FIG / sub
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.{sub}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def _load(setname: str) -> pd.DataFrame | None:
    p = EVAL / setname / "eval_rows.json"
    if not p.exists():
        print(f"[skip] {p} not found")
        return None
    df = pd.DataFrame(json.load(open(p, encoding="utf-8")))
    if "method" not in df:
        return None
    return df


def _base_label(m: str) -> str:
    import re
    mm = re.match(r"^(?P<b>.+?)_s\d$", str(m))
    return mm.group("b") if mm else str(m)


def _collapse(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["base"] = [_base_label(m) for m in df["method"]]
    num = [c for c in df.select_dtypes(include=[np.number]).columns
           if c not in ("test_seed", "train_seed", "wall_s")]
    out = df.groupby(["base", "test_seed"], as_index=False)[num].mean()
    out["n_train"] = df.groupby(["base", "test_seed"]).size().values
    return out.rename(columns={"base": "method"})


# --------------------------------------------------------------------- Fig 6
def fig6():
    p = ROOT / "results" / "processed" / "discharge_calibration.json"
    if not p.exists():
        print("[skip] fig6: no calibration file")
        return
    d = json.load(open(p, encoding="utf-8"))
    names = [k for k in d if isinstance(d[k], dict) and "headway_mean" in d[k]]
    pure = ["calm", "neutral", "aggressive", "av"]
    mix = [n for n in names if n not in pure]
    lbl = {"calm": "Calm", "neutral": "Neutral", "aggressive": "Aggressive", "av": "Automated",
           "real_composition": "Empirical mix\n(30 % AV)", "av30_calm": "30 % AV,\nno aggressive",
           "av70_aggr": "70 % AV,\n50 % aggressive"}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    xs = np.arange(len(pure) + len(mix))
    labels, means, sds, cols = [], [], [], []
    for i, n in enumerate(pure + mix):
        runs = d[n]["runs"]
        h = [r["headway"] for r in runs if r.get("headway") == r.get("headway")]
        means.append(np.mean(h))
        sds.append(np.std(h, ddof=1) if len(h) > 1 else 0.0)
        labels.append(lbl.get(n, n))
        cols.append(C_BLUE if n in pure else C_CYAN)
    ax.bar(xs, means, yerr=sds, color=cols, width=0.62, capsize=2.2,
           error_kw={"lw": 0.7, "ecolor": "#444444"})
    for x, m in zip(xs, means):
        ax.text(x, m + 0.04, f"{m:.2f}", ha="center", va="bottom", fontsize=6.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=6.3)
    ax.set_ylabel("Saturation headway at the stop line (s)")
    ax.axvline(len(pure) - 0.5, color=C_GREY, lw=0.6, ls=":")
    ax.text(len(pure) - 0.42, ax.get_ylim()[1] * 0.72, "mixed\ncompositions", fontsize=6.2,
            color=C_GREY, va="top")
    ax.set_title("(a) Measured discharge headway by fleet composition", loc="left")

    ax = axes[1]
    hk = np.array([np.mean([r["headway"] for r in d[n]["runs"]]) for n in pure])
    ax.bar(np.arange(4), 3600.0 / hk, color=[C_LBLUE, C_CYAN, C_GREEN, C_BLUE], width=0.6)
    for i, v in enumerate(3600.0 / hk):
        ax.text(i, v + 30, f"{v:,.0f}", ha="center", fontsize=6.4)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["Calm", "Neutral", "Aggressive", "Automated"], rotation=25, ha="right",
                       fontsize=6.6)
    ax.set_ylabel("Saturation flow (veh h$^{-1}$ lane$^{-1}$)")
    ax.set_ylim(0, (3600.0 / hk).max() * 1.18)
    ax.set_title("(b) Implied per-lane saturation flow", loc="left")
    fig.tight_layout()
    save(fig, "fig06_discharge_calibration")


# --------------------------------------------------------------------- Fig 7
def fig7():
    df = _load("main")
    if df is None:
        return
    df = _collapse(df)
    metrics = [("co2_kg", "CO$_2$ (kg)"), ("co2_per_km", "CO$_2$ per km"),
               ("ttt_veh_h", "Total travel time"), ("mean_travel_time", "Mean trip time"),
               ("mean_waiting_time", "Mean waiting"), ("mean_queue", "Mean queue")]
    ref = df[df.method == "FixedTime"].set_index("test_seed")
    methods = [m for m in ORDER if m in set(df.method)]
    methods += [m for m in df.method.unique() if m.startswith("A") and m in set(df.method)]
    z = np.full((len(methods), len(metrics)), np.nan)
    for i, m in enumerate(methods):
        g = df[df.method == m].set_index("test_seed")
        for j, (k, _) in enumerate(metrics):
            if k in g and k in ref:
                common = g.index.intersection(ref.index)
                a, b = g.loc[common, k].astype(float), ref.loc[common, k].astype(float)
                z[i, j] = (a.mean() - b.mean()) / b.mean() * 100.0
    vmax = np.nanmax(np.abs(z))
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    im = ax.imshow(z, cmap=DIVERGING, norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
                   aspect="auto")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics], rotation=22, ha="right", fontsize=7)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([NICE.get(m, m) for m in methods], fontsize=7)
    for i in range(len(methods)):
        for j in range(len(metrics)):
            if np.isfinite(z[i, j]):
                ax.text(j, i, f"{z[i, j]:+.1f}", ha="center", va="center", fontsize=6.2,
                        color="white" if abs(z[i, j]) > 0.55 * vmax else "#222222")
    for i, m in enumerate(methods):
        if m in ("BH", "A1_NoBehavior"):
            ax.add_patch(Rectangle((-0.5, i - 0.5), len(metrics), 1, fill=False,
                                   ec="#111111", lw=1.1))
    cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cb.set_label("Change relative to fixed-time control (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_title("Overall performance matrix (blue = lower than the reference)", loc="left",
                 fontsize=8)
    fig.tight_layout()
    save(fig, "fig07_performance_matrix")


# --------------------------------------------------------------------- Fig 9
def fig9():
    import sumolib
    dumps = {name: EVAL / "main" / f"{name}_s0.edges.json"
             for name in ("FixedTime", "BH_s1", "MP_EcoRoute")}
    if not all(p.exists() for p in dumps.values()):
        print("[skip] fig9: edge dumps missing")
        return
    eb = json.load(open(dumps["FixedTime"], encoding="utf-8"))
    net = sumolib.net.readNet(str(ROOT / "data/raw/changsha4x4/changsha4x4.net.xml"))
    net_ids = {e.getID() for e in net.getEdges()}
    ids = [k for k in eb if k in net_ids]
    base = np.array([eb[k] for k in ids], float)
    panels = [("BH_s1", None, "(a) Absolute CO$_2$, BH-MTCRL"),
              ("BH_s1", base, "(b) BH-MTCRL minus fixed time"),
              ("MP_EcoRoute", base, "(c) MP + eco-routing minus fixed time")]
    diffs = {n: np.array([json.load(open(p, encoding="utf-8"))[k] - eb[k] for k in ids], float)
             for n, p in dumps.items() if n != "FixedTime"}
    vmax = max(np.percentile(np.abs(v), 98) for v in diffs.values())
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    for ax, (name, ref, title) in zip(axes, panels):
        vals = np.array([json.load(open(dumps[name], encoding="utf-8"))[k] for k in ids], float) \
            if ref is None else diffs[name]
        if ref is None:
            cmap = mpl.colormaps["Blues"]
            norm = mpl.colors.Normalize(np.percentile(vals, 2), np.percentile(vals, 98))
        else:
            cmap = DIVERGING
            norm = TwoSlopeNorm(0, -vmax, vmax)
        for k, v in zip(ids, vals):
            e = net.getEdge(k)
            (x1, y1), (x2, y2) = e.getFromNode().getCoord(), e.getToNode().getCoord()
            ax.plot([x1, x2], [y1, y2], color=cmap(norm(v)), lw=2.6, solid_capstyle="round")
        for tls in net.getTrafficLights():
            x, y = net.getNode(tls.getID()).getCoord()
            ax.plot(x, y, marker="s", ms=2.6, mfc="#222222", mec="white", mew=0.3)
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, fraction=0.036, pad=0.01)
        cb.set_label("CO$_2$ (kg per episode)" if ref is None else "$\\Delta$CO$_2$ (kg)",
                     fontsize=6.8)
        cb.ax.tick_params(labelsize=6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=7.6)
    fig.tight_layout()
    save(fig, "fig09_carbon_spatial")


# -------------------------------------------------------------------- Fig 10
def fig10():
    surf = _load("surface")
    if surf is None:
        return
    row = []
    for _, r in surf.iterrows():
        m = str(r["method"])
        if "_p" not in m:
            continue
        p = float(m.split("_p")[1][:3]) / 100.0
        a = float(m.split("_a")[1][:2]) / 100.0
        row.append({"p_av": p, "agg": a, "co2": r["co2_kg"], "fam": m.split("_p")[0]})
    t = pd.DataFrame(row)
    if t.empty:
        return
    piv_bh = t[t.fam == "BH"].pivot_table(index="agg", columns="p_av", values="co2")
    piv_mp = t[t.fam == "MPEco"].pivot_table(index="agg", columns="p_av", values="co2")
    common = piv_bh.index.intersection(piv_mp.index), piv_bh.columns.intersection(piv_mp.columns)
    gain = (piv_mp.loc[common[0], common[1]] - piv_bh.loc[common[0], common[1]]) \
        / piv_mp.loc[common[0], common[1]] * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9),
                             gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    X, Y = np.meshgrid(gain.columns.values, gain.index.values)
    vmax = np.nanmax(np.abs(gain.values))
    cs = ax.contourf(X, Y, gain.values, levels=np.linspace(-vmax, vmax, 15), cmap=DIVERGING,
                     norm=TwoSlopeNorm(0, -vmax, vmax))
    ax.scatter(X.ravel(), Y.ravel(), s=6, c="#333333", alpha=0.5, linewidths=0)
    cb = fig.colorbar(cs, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("CO$_2$ reduction vs MP + eco-routing (%)", fontsize=6.6)
    cb.ax.tick_params(labelsize=6)
    ax.set_xlabel("Automated-vehicle penetration $p_{av}$")
    ax.set_ylabel("Aggressive share of human drivers")
    ax.set_title("(a) Response surface of the emission benefit", loc="left", fontsize=7.6)

    ax = axes[1]
    pen = _load("penetration")
    if pen is not None:
        pen = pen.copy()
        pen["fam"] = [str(m).rsplit("_p", 1)[0] for m in pen["method"]]
        pen["p_av"] = [int(str(m).rsplit("_p", 1)[1]) / 100.0 if "_p" in str(m) else np.nan
                       for m in pen["method"]]
        for fam, col, lab in (("BH", C_BLUE, "BH-MTCRL"), ("MPEco", C_CYAN, "MP + eco-routing"),
                              ("Fixed", C_GREY, "Fixed time")):
            g = pen[pen.fam == fam].groupby("p_av")["co2_kg"]
            if len(g.mean()):
                ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().values,
                            marker="o", ms=3, lw=1.0, capsize=2, color=col, label=lab)
        ax.set_xlabel("Automated-vehicle penetration $p_{av}$")
        ax.set_ylabel("Network CO$_2$ (kg per episode)")
        ax.legend(frameon=False, fontsize=6.5)
    ax.set_title("(b) Penetration sweep (mean of 3 seeds)", loc="left", fontsize=7.6)
    fig.tight_layout()
    save(fig, "fig10_response_surface")


# -------------------------------------------------------------------- Fig 11
def fig11():
    p = STAT / "decomposition.csv"
    if not p.exists():
        print("[skip] fig11: no decomposition.csv")
        return
    d = pd.read_csv(p).iloc[0]
    comp = ["route", "signal", "interaction", "total"]
    lab = ["Route guidance", "Signal control", "Interaction", "Total"]
    cols = [C_CYAN, C_GREEN, C_BLUE, "#333333"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for ax, metric, unit, title in ((axes[0], "co2_kg", "kg CO$_2$", "(a) Emission savings"),
                                    (axes[1], "ttt_veh_h", "veh·h", "(b) Travel-time savings")):
        vals = [d[f"{metric}_{c}_mean"] for c in comp]
        lo = [d[f"{metric}_{c}_mean"] - d[f"{metric}_{c}_ci_lo"] for c in comp]
        hi = [d[f"{metric}_{c}_ci_hi"] - d[f"{metric}_{c}_mean"] for c in comp]
        ax.bar(range(len(comp)), vals, yerr=[lo, hi], color=cols, width=0.62, capsize=2.5,
               error_kw={"lw": 0.7, "ecolor": "#333333"})
        for i, v in enumerate(vals):
            ax.text(i, v + (max(vals) * 0.02 if v >= 0 else -max(vals) * 0.06), f"{v:,.1f}",
                    ha="center", fontsize=6.4)
        ax.axhline(0, color="#333333", lw=0.6)
        ax.set_xticks(range(len(comp)))
        ax.set_xticklabels(lab, rotation=18, ha="right", fontsize=6.8)
        ax.set_ylabel(f"Savings ({unit})")
        ax.set_title(title, loc="left", fontsize=7.6)
    fig.tight_layout()
    save(fig, "fig11_decomposition")


# -------------------------------------------------------------------- Fig 12
def fig12():
    df = _load("main")
    if df is None:
        return
    df = _collapse(df)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for m in ORDER:
        g = df[df.method == m]
        if not len(g):
            continue
        ax.scatter(g["ttt_veh_h"], g["co2_kg"], s=22, color=PALETTE[ORDER.index(m) % len(PALETTE)],
                   edgecolor="white", linewidth=0.4, label=NICE[m], zorder=3)
        ax.annotate(NICE[m].split(" (")[0], (g["ttt_veh_h"].mean(), g["co2_kg"].mean()),
                    textcoords="offset points", xytext=(4, 3), fontsize=5.8, color="#333333")
    ax.set_xlabel("Total vehicle travel time (veh·h)")
    ax.set_ylabel("Network CO$_2$ (kg per episode)")
    ax.set_title("Efficiency–emission plane (one point per test seed)", loc="left", fontsize=7.6)
    ax.grid(True, lw=0.3, color="#dddddd")
    fig.tight_layout()
    save(fig, "fig12_efficiency_emission")


# -------------------------------------------------------------------- Fig 13
def fig13():
    t = STAT / "main_collapsed_tests.csv"
    s = STAT / "main_collapsed_summary.csv"
    if not (t.exists() and s.exists()):
        print("[skip] fig13: statistics tables missing")
        return
    tests = pd.read_csv(t)
    summ = pd.read_csv(s)
    abl = tests[tests.method.str.startswith("A", na=False)]
    if not len(abl):
        return
    ref = summ[summ.method == "BH"].iloc[0]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    y = np.arange(len(abl))
    ax.barh(y, abl["co2_pct"], color=[C_RED if v > 0 else C_BLUE for v in abl["co2_pct"]],
            height=0.6)
    for i, (_, r) in enumerate(abl.iterrows()):
        star = "***" if r["p_co2_holm"] < 0.001 else "**" if r["p_co2_holm"] < 0.01 \
            else "*" if r["p_co2_holm"] < 0.05 else "n.s."
        ax.text(r["co2_pct"] + (0.12 if r["co2_pct"] >= 0 else -0.12), i,
                f"{r['co2_pct']:+.2f}% {star}", va="center",
                ha="left" if r["co2_pct"] >= 0 else "right", fontsize=6.2)
    ax.axvline(0, color="#333333", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([NICE.get(m, m) for m in abl["method"]], fontsize=6.8)
    ax.invert_yaxis()
    lim = max(abs(abl["co2_pct"]).max() * 1.8, 1.0)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("CO$_2$ change when the module is removed (%)")
    ax.set_title(f"Leave-one-module-out ablation (reference BH-MTCRL, "
                 f"{ref['co2_kg_mean']:,.0f} kg)", loc="left", fontsize=7.4)
    fig.tight_layout()
    save(fig, "fig13_ablation")


# -------------------------------------------------------------------- Fig 15
def fig15():
    from bhmtcrl.policies import SignalPolicy, RoutePolicy
    from bhmtcrl.config import load_config
    from bhmtcrl.learning import JointQCritic
    cfg = load_config("configs/default.yaml")
    sp = SignalPolicy(36, 4, 16, 128)
    rp = RoutePolicy(38, 4)
    jq = JointQCritic(576, 7, 64)
    n_sig = sum(p.numel() for p in sp.actor.parameters()) + \
        sum(p.numel() for p in sp.critic.parameters())
    n_rou = sum(p.numel() for p in rp.actor.parameters()) + \
        sum(p.numel() for p in rp.critic.parameters()) + sum(p.numel() for p in jq.parameters())
    times = []
    for d in sorted((ROOT / "results" / "raw").glob("*_v3/seed*/history.json")):
        h = json.load(open(d, encoding="utf-8"))
        for r in h:
            if isinstance(r, dict) and "wall_s" in r and "co2_kg" in r:
                times.append({"algo": d.parent.parent.name, "wall": r["wall_s"],
                              "sim": cfg["sim"]["end"]})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax = axes[0]
    ax.bar([0, 1], [n_sig, n_rou], color=[C_BLUE, C_CYAN], width=0.55)
    for i, v in enumerate([n_sig, n_rou]):
        ax.text(i, v * 1.02, f"{v:,}", ha="center", fontsize=6.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Signal actor\n(+ critic)", "Route actor\n(+ joint critic)"],
                       fontsize=6.8)
    ax.set_ylabel("Trainable parameters")
    ax.set_title("(a) Model size", loc="left", fontsize=7.6)
    ax = axes[1]
    if times:
        t = pd.DataFrame(times)
        g = t.groupby("algo")["wall"].mean().sort_values()
        ax.barh(np.arange(len(g)), cfg["sim"]["end"] / g.values, color=C_GREEN, height=0.6)
        ax.set_yticks(np.arange(len(g)))
        ax.set_yticklabels([a.replace("_v3", "") for a in g.index], fontsize=6.4)
        ax.set_xlabel("Simulated seconds per wall-clock second")
        ax.set_title("(b) Throughput, 5 concurrent SUMO instances", loc="left", fontsize=7.6)
    fig.tight_layout()
    save(fig, "fig15_computational")


RESULT_FIGURES = {"6": fig6, "7": fig7, "9": fig9, "10": fig10, "11": fig11,
                  "12": fig12, "13": fig13, "15": fig15}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default=",".join(RESULT_FIGURES))
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    style()
    for k in args.fig.split(","):
        k = k.strip()
        if k in RESULT_FIGURES:
            RESULT_FIGURES[k]()
        else:
            print(f"[skip] unknown figure {k}")


if __name__ == "__main__":
    main()
