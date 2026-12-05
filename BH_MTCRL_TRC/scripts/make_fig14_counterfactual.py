"""Figure 14: validation of the joint-counterfactual value estimates.

Reads ``results/statistics/counterfactual_validation.json`` (four branch replays per
state, produced by ``scripts/validate_counterfactual.py``) and compares the critic
output at the branch state with the realised undiscounted return of the same branch.

Usage:
    python scripts/make_fig14_counterfactual.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BR = ("11", "10", "01", "00")
BR_LABEL = {"11": "opt. route + opt. signal", "10": "opt. route + ref. signal",
            "01": "ref. route + opt. signal", "00": "ref. route + ref. signal"}
COL = {"11": "#1f4e79", "10": "#2b6cb0", "01": "#4c9f70", "00": "#b0b7bf"}


def main() -> None:
    rows = json.loads((ROOT / "results" / "statistics" / "counterfactual_validation.json")
                      .read_text(encoding="utf-8"))
    summ = json.loads((ROOT / "results" / "statistics" / "counterfactual_validation_summary.json")
                      .read_text(encoding="utf-8"))

    labels = [f"s{r['seed']}/t={r['epoch_s']}" for r in rows]
    Q = np.array([[r[f"Q_{b}"] for b in BR] for r in rows], float)
    R = np.array([[r[f"R_{b}"] for b in BR] for r in rows], float)
    n_state, n_br = Q.shape

    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.55, wspace=0.32)

    # (a) absolute level
    ax = fig.add_subplot(gs[0, 0])
    for j, b in enumerate(BR):
        ax.scatter(R[:, j], Q[:, j], s=26, color=COL[b], edgecolor="white", linewidth=0.4,
                   label=BR_LABEL[b], zorder=3)
    lim = [min(R.min(), Q.min()), max(R.max(), Q.max())]
    ax.plot(lim, lim, color="0.35", lw=0.8, ls="--")
    ax.set_xlabel("Realised return $R$")
    ax.set_ylabel("Critic output $Q$")
    ax.set_title(f"(a) Absolute level (MAE {summ['mae']:.1f})", fontsize=8.5, loc="left")
    ax.text(0.03, 0.95, "Q range %.3f\nR range %.1f" % (Q.max() - Q.min(), R.max() - R.min()),
            transform=ax.transAxes, fontsize=7, va="top", color="0.3")

    # (b) centred within state
    ax = fig.add_subplot(gs[0, 1])
    Qc = Q - Q.mean(axis=1, keepdims=True)
    Rc = R - R.mean(axis=1, keepdims=True)
    for j, b in enumerate(BR):
        ax.scatter(Rc[:, j], Qc[:, j], s=26, color=COL[b], edgecolor="white", linewidth=0.4,
                   zorder=3)
    lim = [min(Rc.min(), Qc.min()) * 1.15, max(Rc.max(), Qc.max()) * 1.15]
    ax.plot(lim, lim, color="0.35", lw=0.8, ls="--")
    ax.axhline(0, color="0.7", lw=0.6)
    ax.axvline(0, color="0.7", lw=0.6)
    ax.set_xlabel("Centred realised return")
    ax.set_ylabel("Centred critic output")
    ax.set_title(f"(b) Within-state discrimination (centred MAE {summ['mae_centred']:.3f})",
                 fontsize=8.5, loc="left")

    # (c) branch spread against a flat critic
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(n_state)
    for i in range(n_state):
        ax.plot([i - 0.3, i + 0.3], [R[i].mean()] * 2, color="0.8", lw=1.0, zorder=1)
    for j, b in enumerate(BR):
        ax.scatter(x + (j - 1.5) * 0.11, R[:, j], s=34, color=COL[b], edgecolor="white",
                   linewidth=0.4, zorder=3, label=BR_LABEL[b])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Realised return $R$ (branches)")
    ax.set_xlim(-0.6, n_state - 0.4)
    ax.set_title("(c) Realised branch returns and the critic's flat response", fontsize=8.5, loc="left")
    ax.legend(fontsize=6.5, frameon=False, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, -0.42), handletextpad=0.3, columnspacing=1.2)
    ax2 = ax.twinx()
    for j, b in enumerate(BR):
        ax2.scatter(x + (j - 1.5) * 0.11, Q[:, j], s=70, marker="_", linewidth=1.6,
                    color=COL[b], zorder=4)
    ax2.set_ylabel("Critic output $Q$ (right axis)", fontsize=8)
    ax2.tick_params(labelsize=7)
    lo, hi = Q.min(), Q.max()
    pad = (hi - lo) * 0.35 + 1e-3
    ax2.set_ylim(lo - pad, hi + pad)
    ax.set_title("(c) Realised returns (dots, left) and the critic's branch response (ticks, right)",
                 fontsize=8.5, loc="left")

    for a in fig.axes:
        a.tick_params(labelsize=7)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.text(0.01, -0.02,
             f"Spearman {summ['spearman_mean']:+.2f}; interaction sign agreement "
             f"{summ['interaction_sign_agreement']:.0%}; {summ['n_states']} states, "
             f"{summ['n_branches']} branch replays; identical Q for route-swapped branches.",
             fontsize=7, color="0.3")

    for ext in ("png", "pdf", "svg"):
        d = ROOT / "figures" / ext
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"fig14_counterfactual_validation.{ext}",
                    dpi=600 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    print("fig14 written", summ["mae"], summ["mae_centred"])


if __name__ == "__main__":
    main()
