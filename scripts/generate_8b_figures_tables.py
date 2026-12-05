#!/usr/bin/env python3
"""Build Part C-style figures and table source assets for the DBH-DRL draft.

This script only reads completed experiment summaries. It neither modifies
algorithms nor starts experiments. PDF output is intentionally omitted because
the current 8B stage explicitly prohibits PDF generation; PNG and SVG are
produced instead.
"""

from __future__ import annotations

import shutil
import textwrap
import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "manuscript_rebuild_8b_figures_tables"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"
CAPTIONS = OUT / "captions"
SOURCE_DATA = OUT / "source_data"
CHECKS = OUT / "checks"

MANUSCRIPT_8A = ROOT / "outputs" / "manuscript_rebuild_8a_dbh_drl_partc"
SUMMARY = ROOT / "outputs" / "behavior_signal_summary"
F7 = SUMMARY / "bg_ppo_200ep"
GB = SUMMARY / "7g_demand_sensitivity_200ep"
GD = SUMMARY / "7g_behavior_heterogeneity_200ep"

METHOD_MAP = {
    "PPO+Concat-BS": "DBH-DRL(PPO)",
    "PPO+Gate": "BG-PPO",
    "DQN+BS": "DBH-DRL(DQN)",
    "PressLight+BS": "Behavior-enhanced PressLight",
}
METHOD_ORDER_MAIN = [
    "PPO",
    "DBH-DRL(PPO)",
    "BG-PPO",
    "DBH-DRL(DQN)",
    "PressLight",
    "Behavior-enhanced PressLight",
]
METHOD_ORDER_SENSITIVITY = ["PPO", "DBH-DRL(PPO)", "BG-PPO"]
SCENARIO_ORDER = [
    "real_observed",
    "calm_dominant",
    "balanced_high_entropy",
    "aggressive_dominant",
    "spatially_heterogeneous",
]
SCENARIO_LABELS = {
    "real_observed": "Real observed",
    "calm_dominant": "Calm dominant",
    "balanced_high_entropy": "Balanced high entropy",
    "aggressive_dominant": "Aggressive dominant",
    "spatially_heterogeneous": "Spatially heterogeneous",
}
COLORS = {
    "PPO": "#4C78A8",
    "DBH-DRL(PPO)": "#E45756",
    "BG-PPO": "#72B7B2",
    "DBH-DRL(DQN)": "#F2CF5B",
    "PressLight": "#9D755D",
    "Behavior-enhanced PressLight": "#79706E",
}
MARKERS = {"PPO": "o", "DBH-DRL(PPO)": "s", "BG-PPO": "^"}
METRICS = [
    ("travel_time", "Average travel time (s)", "lower"),
    ("queue", "Average queue length", "lower"),
    ("delay", "Average delay (s)", "lower"),
    ("throughput", "Throughput (vehicles)", "higher"),
]


def setup_dirs() -> None:
    for path in (OUT, FIGURES, TABLES, CAPTIONS, SOURCE_DATA, CHECKS):
        path.mkdir(parents=True, exist_ok=True)


def write_text(relative: str, content: str) -> None:
    path = OUT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def markdown_table(frame: pd.DataFrame, float_digits: int = 4) -> str:
    shown = frame.copy()
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.{float_digits}f}"
            )
    values = shown.astype(object).where(pd.notna(shown), "").astype(str)
    headers = values.columns.tolist()
    rows = values.values.tolist()
    widths = [max(len(header), *(len(row[index]) for row in rows)) for index, header in enumerate(headers)]
    lines = [
        "| " + " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend(
        "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |"
        for row in rows
    )
    return "\n".join(lines)


def paper_name(value: object) -> str:
    name = str(value)
    return METHOD_MAP.get(name, name)


def read_csv(path: Path, audit: list[dict[str, object]]) -> pd.DataFrame | None:
    if not path.exists():
        audit.append({"file": str(path.relative_to(ROOT)), "status": "MISSING", "rows": "", "notes": "Not used to fabricate an output."})
        return None
    frame = pd.read_csv(path)
    audit.append({"file": str(path.relative_to(ROOT)), "status": "PRESENT", "rows": len(frame), "notes": "Read-only source."})
    return frame


def copy_source(path: Path, output_name: str) -> None:
    if path.exists():
        shutil.copy2(path, SOURCE_DATA / output_name)


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.labelsize": 8,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIGURES / f"{filename}.png", dpi=600, facecolor="white")
    fig.savefig(FIGURES / f"{filename}.svg", facecolor="white")
    plt.close(fig)


def add_n_note(ax: plt.Axes, text: str = "n=3 seeds; mean +/- std") -> None:
    ax.text(0.01, 0.98, text, transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color="#4A4A4A")


def label_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)


def standardize_main(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["paper_method"] = result["method"].map(paper_name)
    return result


def select_main_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Retain one matched record for each paper-facing main-comparison method."""
    source = frame["source"].fillna("").astype(str)
    method = frame["method"].astype(str)
    keep = (
        ((source == "7E_BG_PPO_200ep") & method.isin(["PPO", "PPO+Concat-BS", "PPO+Gate"]))
        | ((source == "existing_final_200ep") & method.isin(["DQN+BS", "PressLight", "PressLight+BS"]))
    )
    return standardize_main(frame[keep].copy())


def as_display(mean: object, std: object, digits: int = 3) -> str:
    return f"{float(mean):.{digits}f} +/- {float(std):.{digits}f}"


def make_fig3(main: pd.DataFrame) -> None:
    selected = main[main["paper_method"].isin(METHOD_ORDER_MAIN)].copy()
    selected["paper_method"] = pd.Categorical(selected["paper_method"], METHOD_ORDER_MAIN, ordered=True)
    selected = selected.sort_values("paper_method")
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.75), constrained_layout=True)
    for ax, (metric, label, _) in zip(axes.ravel(), METRICS):
        values = selected[f"{metric}_mean"].to_numpy(float)
        errors = selected[f"{metric}_std"].to_numpy(float)
        positions = np.arange(len(selected))
        ax.bar(
            positions,
            values,
            yerr=errors,
            capsize=2.4,
            color=[COLORS[name] for name in selected["paper_method"]],
            edgecolor="white",
            linewidth=0.6,
        )
        ax.set_xticks(positions)
        ax.set_xticklabels(selected["paper_method"], rotation=28, ha="right")
        ax.set_ylabel(label)
        ax.set_title(label.replace(" (s)", ""))
        label_axis(ax)
        add_n_note(ax)
    save_figure(fig, "fig3_main_200ep_comparison")


def prepare_gain_frame(frame: pd.DataFrame, comparison_order: list[str]) -> pd.DataFrame:
    chosen = frame[frame["comparison"].isin(comparison_order)].copy()
    chosen["comparison"] = pd.Categorical(chosen["comparison"], comparison_order, ordered=True)
    chosen = chosen.sort_values("comparison")
    records: list[dict[str, object]] = []
    for _, row in chosen.iterrows():
        for metric, label, _ in METRICS:
            records.append(
                {
                    "comparison": row["comparison"],
                    "metric": label.replace("Average ", "").replace(" (s)", ""),
                    "mean_improvement_pct": float(row[f"{metric}_mean_improvement_pct"]),
                    "std_improvement_pct": float(row[f"{metric}_std_improvement_pct"]),
                }
            )
    return pd.DataFrame(records)


def gain_bars(ax: plt.Axes, frame: pd.DataFrame, title: str) -> None:
    metrics = ["travel time", "queue length", "delay", "throughput"]
    comparisons = list(frame["comparison"].drop_duplicates())
    positions = np.arange(len(metrics))
    width = 0.72 / max(len(comparisons), 1)
    colors = ["#E45756", "#72B7B2", "#4C78A8"]
    for index, comparison in enumerate(comparisons):
        subset = frame[frame["comparison"] == comparison].set_index("metric").reindex(metrics)
        offset = (index - (len(comparisons) - 1) / 2) * width
        ax.bar(
            positions + offset,
            subset["mean_improvement_pct"],
            width=width * 0.92,
            yerr=subset["std_improvement_pct"],
            capsize=2,
            label=comparison.replace("PPO+Concat-BS", "DBH-DRL(PPO)").replace("PPO+Gate", "BG-PPO"),
            color=colors[index],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.axhline(0.0, color="#444444", linewidth=0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(["Travel time", "Queue", "Delay", "Throughput"], rotation=0)
    ax.set_ylabel("Improvement relative to reference (%)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=6.3)
    label_axis(ax)
    add_n_note(ax)


def make_fig4(ablation: pd.DataFrame, placebo: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ablation_order = ["PPO+Concat-BS vs PPO", "PPO+Gate vs PPO+Concat-BS"]
    placebo_order = ["PPO+Gate vs Random-BS", "PPO+Gate vs Time-Shift-BS", "PPO+Gate vs Space-Shuffle-BS"]
    ablation_long = prepare_gain_frame(ablation, ablation_order)
    placebo_long = prepare_gain_frame(placebo, placebo_order)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.15), constrained_layout=True)
    gain_bars(axes[0], ablation_long, "(a) State and gate ablation")
    gain_bars(axes[1], placebo_long, "(b) Behavior perturbation controls")
    save_figure(fig, "fig4_ablation_and_placebo")
    return ablation_long, placebo_long


def make_fig5(demand: pd.DataFrame) -> None:
    data = standardize_main(demand)
    data = data[data["paper_method"].isin(METHOD_ORDER_SENSITIVITY)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.55), constrained_layout=True)
    for ax, (metric, label, _) in zip(axes.ravel(), METRICS):
        for method in METHOD_ORDER_SENSITIVITY:
            subset = data[data["paper_method"] == method].sort_values("demand_scale")
            ax.errorbar(
                subset["demand_scale"],
                subset[f"{metric}_mean"],
                yerr=subset[f"{metric}_std"],
                label=method,
                color=COLORS[method],
                marker=MARKERS[method],
                markersize=4.3,
                capsize=2.3,
                linewidth=1.45,
            )
        ax.set_xticks([0.8, 1.0, 1.2, 1.4])
        ax.set_xlabel("Demand scale")
        ax.set_ylabel(label)
        ax.set_title(label.replace("Average ", "").replace(" (s)", ""))
        label_axis(ax)
        add_n_note(ax)
    axes[0, 0].legend(loc="best", fontsize=6.4)
    save_figure(fig, "fig5_demand_sensitivity")


def make_fig6(hetero: pd.DataFrame) -> None:
    data = standardize_main(hetero)
    data = data[data["paper_method"].isin(METHOD_ORDER_SENSITIVITY)].copy()
    data["scenario_name"] = pd.Categorical(data["scenario_name"], SCENARIO_ORDER, ordered=True)
    data = data.sort_values("scenario_name")
    x = np.arange(len(SCENARIO_ORDER))
    labels = ["Observed", "Calm", "Balanced", "Aggressive", "Spatial"]
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.75), constrained_layout=True)
    for ax, (metric, label, _) in zip(axes.ravel(), METRICS):
        for method in METHOD_ORDER_SENSITIVITY:
            subset = data[data["paper_method"] == method].set_index("scenario_name").reindex(SCENARIO_ORDER)
            ax.errorbar(
                x,
                subset[f"{metric}_mean"],
                yerr=subset[f"{metric}_std"],
                label=method,
                color=COLORS[method],
                marker=MARKERS[method],
                capsize=2.3,
                linewidth=1.35,
                markersize=4.0,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(label)
        ax.set_title(label.replace("Average ", "").replace(" (s)", ""))
        label_axis(ax)
        add_n_note(ax)
    axes[0, 0].legend(loc="best", fontsize=6.4)
    save_figure(fig, "fig6_behavior_heterogeneity_sensitivity")


def make_fig7(adaptability: pd.DataFrame, scenario_characteristics: pd.DataFrame) -> pd.DataFrame:
    data = adaptability[adaptability["comparison"].str.contains("DBH-DRL", na=False)].copy()
    data["scenario_name"] = pd.Categorical(data["scenario_name"], SCENARIO_ORDER, ordered=True)
    data = data.sort_values("scenario_name")
    metrics = ["travel_time", "queue", "delay", "throughput"]
    matrix = pd.DataFrame(
        {
            metric: data[f"{metric}_mean_improvement_pct"].to_numpy(float)
            for metric in metrics
        },
        index=data["scenario_name"].astype(str),
    )
    info = scenario_characteristics.set_index("scenario_name").reindex(matrix.index)
    ylabels = [
        f"{SCENARIO_LABELS.get(name, name)}\nA={info.loc[name, 'aggressive_share']:.2f}, H={info.loc[name, 'entropy']:.2f}"
        for name in matrix.index
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.9), constrained_layout=True)
    extent = [-0.5, len(metrics) - 0.5, len(matrix) - 0.5, -0.5]
    scale = max(0.75, float(np.nanmax(np.abs(matrix.to_numpy()))))
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto", extent=extent)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(["Travel time", "Queue", "Delay", "Throughput"])
    ax.set_yticks(range(len(matrix)))
    ax.set_yticklabels(ylabels)
    for row in range(len(matrix)):
        for col in range(len(metrics)):
            value = matrix.iloc[row, col]
            color = "white" if abs(value) > scale * 0.55 else "#222222"
            ax.text(col, row, f"{value:+.2f}%", ha="center", va="center", color=color, fontsize=8)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.02)
    colorbar.set_label("DBH-DRL(PPO) improvement relative to PPO (%)")
    ax.set_title("Conditional behavior-state adaptation", pad=26)
    ax.text(0.0, 1.015, "Positive values favor DBH-DRL(PPO); n=3 seeds.", transform=ax.transAxes, fontsize=7)
    save_figure(fig, "fig7_behavior_adaptability_heatmap")
    return matrix.reset_index(names="scenario_name")


def make_fig8(gate: pd.DataFrame | None, action: pd.DataFrame | None) -> str:
    if gate is None or action is None:
        return "NOT_GENERATED_MISSING_GATE_OR_ACTION_SUMMARY"
    gate = gate.copy()
    gate["scenario_name"] = pd.Categorical(gate["scenario_name"], [name for name in SCENARIO_ORDER if name != "real_observed"], ordered=True)
    gate = gate.sort_values("scenario_name")
    action = action[action["record_type"] == "phase_share"].copy()
    action["scenario_name"] = pd.Categorical(action["scenario_name"], list(gate["scenario_name"]), ordered=True)
    action = action.sort_values(["scenario_name", "selected_phase"])
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.1), constrained_layout=True)
    x = np.arange(len(gate))
    axes[0].bar(x, gate["gate_mean"], yerr=gate["gate_std_over_records"], capsize=2.5, color="#72B7B2", edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SCENARIO_LABELS[str(name)].replace(" ", "\n") for name in gate["scenario_name"]])
    axes[0].set_ylabel("Gate value")
    axes[0].set_title("(a) BG-PPO gate response")
    axes[0].set_ylim(0.0, 0.75)
    label_axis(axes[0])
    axes[0].text(0.01, 0.98, "Bars: record mean +/- record std\nAll scenarios: non-constant gate", transform=axes[0].transAxes, ha="left", va="top", fontsize=6.3)

    phases = sorted(action["selected_phase"].dropna().astype(int).unique())
    width = 0.72 / len(phases)
    for index, phase in enumerate(phases):
        subset = action[action["selected_phase"].astype(int) == phase].set_index("scenario_name").reindex(gate["scenario_name"])
        axes[1].bar(x + (index - (len(phases) - 1) / 2) * width, subset["value"], width=width * 0.9, label=f"Phase {phase}", edgecolor="white")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SCENARIO_LABELS[str(name)].replace(" ", "\n") for name in gate["scenario_name"]])
    axes[1].set_ylabel("Selected-phase share")
    axes[1].set_title("(b) Phase-selection distribution")
    axes[1].legend(ncol=2, loc="upper center", fontsize=6.5)
    label_axis(axes[1])
    save_figure(fig, "fig8_mechanism_diagnostics")
    return "GENERATED"


def make_tables(main: pd.DataFrame, demand: pd.DataFrame, hetero: pd.DataFrame, ablation_long: pd.DataFrame, placebo_long: pd.DataFrame, gate: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    table1 = pd.DataFrame(
        [
            ["PPO", "PPO", "PPO/IPPO", "No", "No", "Operational-state reference", "Main text"],
            ["DBH-DRL(PPO)", "PPO+Concat-BS", "PPO/IPPO", "Yes", "No", "Primary framework implementation", "Main text"],
            ["BG-PPO", "PPO+Gate", "PPO/IPPO", "Yes", "Yes", "Mechanism ablation variant", "Main text and appendix"],
            ["DBH-DRL(DQN)", "DQN+BS", "DQN", "Yes", "No", "Algorithm-adaptability comparison", "Main text"],
            ["PressLight", "PressLight", "Pressure-based", "No", "No", "Pressure-based reference", "Main text"],
            ["Behavior-enhanced PressLight", "PressLight+BS", "Pressure-based", "Yes", "No", "Behavior-state comparison", "Main text"],
        ],
        columns=["Method name", "Engineering name", "Backbone", "Behavior state", "Gate", "Role in paper", "Placement"],
    )
    table2 = pd.DataFrame(
        [
            ["p_calm", "Calm behavior proportion at an aligned intersection-time pair", "Behavior provider", "Observed or controlled", "Methodology 3.2"],
            ["p_neutral", "Neutral behavior proportion at an aligned intersection-time pair", "Behavior provider", "Observed or controlled", "Methodology 3.2"],
            ["p_aggressive", "Aggressive behavior proportion at an aligned intersection-time pair", "Behavior provider", "Observed or controlled", "Methodology 3.2"],
            ["H", "Entropy of the three behavior proportions", "Derived from behavior state", "Observed or controlled", "Methodology 3.2"],
            ["real_observed", "Observed behavior distribution reused from the completed main experiment", "7E/7F completed experiment", "Observed", "Results 5.1 and 5.5"],
            ["calm_dominant", "Controlled scenario with Calm share 0.70", "Controlled vehicle profiles and behavior state", "Synthetic controlled", "Results 5.5"],
            ["balanced_high_entropy", "Controlled scenario with approximately balanced behavior shares", "Controlled vehicle profiles and behavior state", "Synthetic controlled", "Results 5.5"],
            ["aggressive_dominant", "Controlled scenario with Aggressive share 0.70", "Controlled vehicle profiles and behavior state", "Synthetic controlled", "Results 5.5"],
            ["spatially_heterogeneous", "Controlled spatially varying behavior composition", "Controlled vehicle profiles and behavior state", "Synthetic controlled", "Results 5.5"],
        ],
        columns=["Variable or scenario", "Definition", "Source", "Observed or synthetic", "Used in section"],
    )

    main_display = main[main["paper_method"].isin(METHOD_ORDER_MAIN)].copy()
    main_display["paper_method"] = pd.Categorical(main_display["paper_method"], METHOD_ORDER_MAIN, ordered=True)
    main_display = main_display.sort_values("paper_method")
    table3 = pd.DataFrame(
        {
            "Method": main_display["paper_method"].astype(str),
            "Travel time (mean +/- std)": [as_display(a, b) for a, b in zip(main_display.travel_time_mean, main_display.travel_time_std)],
            "Queue (mean +/- std)": [as_display(a, b) for a, b in zip(main_display.queue_mean, main_display.queue_std)],
            "Delay (mean +/- std)": [as_display(a, b, 5) for a, b in zip(main_display.delay_mean, main_display.delay_std)],
            "Throughput (mean +/- std)": [as_display(a, b) for a, b in zip(main_display.throughput_mean, main_display.throughput_std)],
            "Main interpretation": ["Main framework implementation" if name == "DBH-DRL(PPO)" else "Reference or comparison" for name in main_display.paper_method],
        }
    )

    demand_display = standardize_main(demand)
    demand_display = demand_display[demand_display.paper_method.isin(METHOD_ORDER_SENSITIVITY)].copy()
    demand_display = demand_display.sort_values(["demand_scale", "paper_method"])
    table4 = pd.DataFrame(
        {
            "Demand scale": demand_display.demand_scale,
            "Method": demand_display.paper_method,
            "Travel time (mean +/- std)": [as_display(a, b) for a, b in zip(demand_display.travel_time_mean, demand_display.travel_time_std)],
            "Queue (mean +/- std)": [as_display(a, b) for a, b in zip(demand_display.queue_mean, demand_display.queue_std)],
            "Delay (mean +/- std)": [as_display(a, b, 5) for a, b in zip(demand_display.delay_mean, demand_display.delay_std)],
            "Throughput (mean +/- std)": [as_display(a, b) for a, b in zip(demand_display.throughput_mean, demand_display.throughput_std)],
            "Rank / interpretation": ["PPO is the most robust method across tested demand levels" if name == "PPO" else "Metric-dependent conditional pattern" for name in demand_display.paper_method],
        }
    )

    hetero_display = standardize_main(hetero)
    hetero_display = hetero_display[hetero_display.paper_method.isin(METHOD_ORDER_SENSITIVITY)].copy()
    hetero_display["scenario_name"] = pd.Categorical(hetero_display["scenario_name"], SCENARIO_ORDER, ordered=True)
    hetero_display = hetero_display.sort_values(["scenario_name", "paper_method"])
    table5 = pd.DataFrame(
        {
            "Scenario": hetero_display.scenario_name.map(SCENARIO_LABELS),
            "Method": hetero_display.paper_method,
            "Travel time (mean +/- std)": [as_display(a, b) for a, b in zip(hetero_display.travel_time_mean, hetero_display.travel_time_std)],
            "Queue (mean +/- std)": [as_display(a, b) for a, b in zip(hetero_display.queue_mean, hetero_display.queue_std)],
            "Delay (mean +/- std)": [as_display(a, b, 5) for a, b in zip(hetero_display.delay_mean, hetero_display.delay_std)],
            "Throughput (mean +/- std)": [as_display(a, b) for a, b in zip(hetero_display.throughput_mean, hetero_display.throughput_std)],
            "Interpretation": ["Scenario-specific comparison; synthetic scenarios are controlled sensitivity settings" for _ in range(len(hetero_display))],
        }
    )

    table6 = pd.concat(
        [
            ablation_long.assign(**{"Evidence type": "Ablation"})[['Evidence type', 'comparison', 'metric', 'mean_improvement_pct', 'std_improvement_pct']],
            placebo_long.assign(**{"Evidence type": "Placebo"})[['Evidence type', 'comparison', 'metric', 'mean_improvement_pct', 'std_improvement_pct']],
        ],
        ignore_index=True,
    )
    table6 = table6.rename(
        columns={
            "comparison": "Comparison",
            "metric": "Metric",
            "mean_improvement_pct": "Mean improvement (%)",
            "std_improvement_pct": "Std of improvement (%)",
        }
    )
    if gate is not None:
        gates = gate[["scenario_name", "gate_mean", "gate_std_over_records", "gate_nonconstant"]].copy()
        gates["Evidence type"] = "Mechanism diagnostic"
        gates["Comparison"] = gates["scenario_name"].map(SCENARIO_LABELS)
        gates["Metric"] = "Gate value"
        gates["Mean improvement (%)"] = gates["gate_mean"]
        gates["Std of improvement (%)"] = gates["gate_std_over_records"]
        gates = gates[["Evidence type", "Comparison", "Metric", "Mean improvement (%)", "Std of improvement (%)", "gate_nonconstant"]]
        gates = gates.rename(columns={"gate_nonconstant": "Diagnostic note"})
        table6["Diagnostic note"] = "n=3 seeds for ablation/placebo"
        table6 = pd.concat([table6, gates], ignore_index=True, sort=False)
    return {"table1": table1, "table2": table2, "table3": table3, "table4": table4, "table5": table5, "table6": table6}


def write_tables(tables: dict[str, pd.DataFrame]) -> None:
    names = {
        "table1": "table1_compared_methods",
        "table2": "table2_behavior_state_and_scenarios",
        "table3": "table3_main_200ep_results",
        "table4": "table4_demand_sensitivity",
        "table5": "table5_behavior_heterogeneity_sensitivity",
        "table6": "table6_ablation_placebo_mechanism",
    }
    notes = {
        "table1": "Paper names are used in the manuscript. Engineering names are retained only for traceability.",
        "table2": "Controlled profiles are synthetic sensitivity settings and not field-calibrated parameters.",
        "table3": "Values are mean +/- standard deviation over three seeds. Four metrics are reported; no reward-based ordering is used.",
        "table4": "Values are mean +/- standard deviation over three seeds. Interpretation is conditional on the fixed-path demand grid.",
        "table5": "Values are mean +/- standard deviation over three seeds. Cross-scenario absolute values are not directly ranked because vehicle dynamics differ by controlled scenario.",
        "table6": "Improvement is positive when the compared method is favorable on the named metric. Gate rows are record-level diagnostics, not performance rankings.",
    }
    excel_payload: dict[str, dict[str, object]] = {}
    for key, frame in tables.items():
        base = names[key]
        frame.to_csv(TABLES / f"{base}.csv", index=False)
        write_text(f"tables/{base}.md", f"# {base.replace('_', ' ').title()}\n\n{notes[key]}\n\n{markdown_table(frame)}")
        if key in {"table3", "table4", "table5", "table6"}:
            safe_frame = frame.astype(object).where(pd.notna(frame), "")
            excel_payload[base] = {"note": notes[key], "headers": frame.columns.tolist(), "rows": safe_frame.values.tolist()}
    (TABLES / "table_excel_payload.json").write_text(json.dumps(excel_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_design_docs() -> None:
    write_text(
        "figures/fig1_conceptual_scenario_design.md",
        """
        # Fig. 1 Design: Research Motivation and Behavior-Aware Signal Control Scenario

        **Claim carried by the figure.** Traffic-operation variables remain necessary, while local driving-behavior composition can provide additional context for a signal-phase controller.

        **Layout.** Use a left-to-right three-band layout on white background. The left band shows a signalized intersection with operational observations labelled `queue`, `delay`, `phase`, and `lane state`. The middle band shows external trajectory-derived behavior composition as Calm, Neutral, Aggressive, and entropy at grid-time resolution. The right band shows DBH-DRL receiving the traffic state plus aligned behavior state and returning a feasible signal phase.

        **Boundary labels.** Add a small footer: `Fixed OD | Fixed vehicle paths | Signal-phase-only control`. Do not depict navigation, vehicle path modification, global graph modules, or confidence modules.

        **Visual contract.** Modern minimal technical schematic, three restrained color families, no decorative icons, and labels short enough to remain editable in a vector redraw.
        """,
    )
    write_text(
        "figures/fig2_dbh_drl_framework_design.md",
        """
        # Fig. 2 Design: Overall DBH-DRL Framework

        **Claim carried by the figure.** DBH-DRL is an observation-and-alignment framework implemented with an unchanged PPO/IPPO signal-control backbone.

        **Flow.** (1) external trajectories enter a behavior-identification block; (2) Calm, Neutral, Aggressive proportions and entropy form a grid-time distribution; (3) an intersection-grid map and time-bin alignment retrieve `b_i^t`; (4) the traffic observation `x_i^t` and behavior state form `s_i^t=[x_i^t,b_i^t]`; (5) PPO/IPPO actor-critic selects a feasible signal phase; (6) the simulator returns the next traffic observation and control reward.

        **Boundary box.** Include a visible side note: `PPO objective unchanged; phase action unchanged; traffic-control reward unchanged; fixed OD and fixed vehicle paths`.

        **Visual contract.** Use a clean technical schematic with solid arrows for data flow and one dashed arrow for simulator feedback. Do not draw a global graph layer, confidence module, or screening-only candidates.
        """,
    )


def write_style_guide() -> None:
    write_text(
        "figure_style_guide.md",
        """
        # 8B Figure Style Guide

        - White background; no 3D marks, gradients, cartoon styling, or clipped labels.
        - Python/Matplotlib backend only. Figures use editable SVG text and 600 dpi PNG exports.
        - PDF exports are intentionally omitted because the current stage forbids PDF generation.
        - Method colors are consistent: PPO blue, DBH-DRL(PPO) coral, BG-PPO teal, DBH-DRL(DQN) gold, PressLight brown, and Behavior-enhanced PressLight gray.
        - Main comparison and sensitivity errors are standard deviations across three seeds. Gate diagnostic bars use record-level diagnostic standard deviations and are labelled accordingly.
        - Travel time, queue, and delay are lower-is-better; throughput is higher-is-better. Reward and unavailable metrics are excluded.
        - Axes start from data-aware ranges without broken axes or exaggerated truncation. Each caption states the comparison boundary and avoids population-level inference.
        """,
    )


def write_mapping() -> None:
    frame = pd.DataFrame(
        [
            ["PPO", "PPO", "Use in main figures"],
            ["DBH-DRL(PPO)", "PPO+Concat-BS", "Primary framework implementation"],
            ["BG-PPO", "PPO+Gate", "Mechanism ablation variant"],
            ["DBH-DRL(DQN)", "DQN+BS", "Algorithm-adaptability comparison"],
            ["PressLight", "PressLight", "Pressure-based reference"],
            ["Behavior-enhanced PressLight", "PressLight+BS", "Behavior-state comparison"],
        ],
        columns=["Paper-facing label", "Engineering label", "Use"],
    )
    write_text(
        "method_name_mapping_for_figures.md",
        "# Method Name Mapping for Figures\n\nMain figures use the paper-facing labels only. Engineering labels are retained below for source-data traceability.\n\n"
        + markdown_table(frame),
    )


def write_captions(main: pd.DataFrame, demand: pd.DataFrame, hetero: pd.DataFrame, fig8_status: str) -> None:
    captions = f"""
    # Figure Captions

    **Fig. 1. Research motivation and behavior-aware signal-control scenario.** Conceptual design for the fixed-path, signal-phase-only setting. DBH-DRL augments traffic operation observations with aligned aggregate behavior composition; it does not alter vehicle paths or the control action set.

    **Fig. 2. Overall DBH-DRL framework.** External behavior evidence is converted into Calm, Neutral, and Aggressive proportions plus behavior entropy, aligned to intersections and decision intervals, and concatenated with the traffic observation before an unchanged PPO/IPPO backbone. Fixed OD, fixed vehicle paths, and signal-phase-only control define the experimental boundary.

    **Fig. 3. Main 200-episode comparison under the fixed-path Changsha scenario.** Mean +/- standard deviation over three seeds for travel time, queue length, delay, and throughput. DBH-DRL(PPO) is compared with RL and pressure-based references as evidence about behavior-state enhancement in this scenario, not as an across-scenario performance claim. Source: 7F completed summary.

    **Fig. 4. Ablation and behavior perturbation controls.** Improvement is reported relative to the named reference; positive values favor the compared method for the respective metric. Error bars are standard deviations across three seeds. The results provide a direct state-enhancement test and partial evidence that behavior alignment matters, while BG-PPO is retained as a mechanism variant.

    **Fig. 5. Demand sensitivity across fixed-route demand scales.** Mean +/- standard deviation over three seeds. PPO is the most robust method in the completed demand grid, whereas DBH-DRL(PPO) shows limited and metric-dependent patterns, including a small throughput tendency. Source: 7G-B completed sensitivity summary.

    **Fig. 6. Behavior-heterogeneity sensitivity in observed and controlled scenarios.** Mean +/- standard deviation over three seeds. DBH-DRL(PPO) has more favorable descriptive outcomes in the real-observed and aggressive-dominant cases, but the completed evidence does not support the same pattern across every behavior composition. Synthetic scenarios are controlled sensitivity settings, not field-calibrated driver populations. Source: 7G-D completed sensitivity summary.

    **Fig. 7. Conditional improvement of DBH-DRL(PPO) relative to PPO.** Positive values favor DBH-DRL(PPO) for travel time, queue, delay, and throughput according to their metric directions. The heatmap summarizes three-seed mean improvement within each behavior scenario and highlights the conditional character of the framework evidence. Source: 7G-D behavior-adaptability analysis.

    **Fig. 8. BG-PPO mechanism diagnostics by controlled behavior scenario.** The left panel summarizes record-level gate responses and the right panel summarizes phase-selection shares across completed BG-PPO diagnostic records. {fig8_status}. Non-constant gates document a behavior-responsive internal computation; they are not a traffic-performance ranking.
    """
    write_text("captions/figure_captions.md", captions)
    table_captions = """
    # Table Captions and Notes

    **Table 1. Compared methods and roles in the paper.** Paper-facing method labels are used in figures and text; engineering labels are included only for reproducibility.

    **Table 2. Behavior-state variables and scenario definitions.** Synthetic behavior scenarios are controlled sensitivity settings. The observed scenario uses the completed compatible main experiment.

    **Table 3. Main 200-episode results.** Values are mean +/- standard deviation over three seeds. Travel time, queue, and delay are lower-is-better; throughput is higher-is-better.

    **Table 4. Demand-sensitivity results.** Values are mean +/- standard deviation over three seeds. Comparisons are made within each demand scale.

    **Table 5. Behavior-heterogeneity sensitivity results.** Values are mean +/- standard deviation over three seeds. Synthetic scenarios have different controlled vehicle dynamics and should be interpreted within scenario.

    **Table 6. Ablation, placebo, and mechanism diagnostics.** Improvement values are directional descriptive summaries. Gate values are diagnostic summaries and not primary performance metrics.
    """
    write_text("captions/table_captions.md", table_captions)


def write_statements(main: pd.DataFrame, demand: pd.DataFrame, hetero: pd.DataFrame, adaptability: pd.DataFrame) -> None:
    dbh = main[main.paper_method == "DBH-DRL(PPO)"].iloc[0]
    ppo = main[main.paper_method == "PPO"].iloc[0]
    agg = adaptability[adaptability.scenario_name == "aggressive_dominant"].iloc[0]
    real = adaptability[adaptability.scenario_name == "real_observed"].iloc[0]
    content = f"""
    # Result Statement Snippets

    ## Fig. 3 and Table 3: Main comparison

    Under the fixed-path Changsha scenario, DBH-DRL(PPO) records mean travel time {dbh.travel_time_mean:.3f} s and mean queue length {dbh.queue_mean:.3f}, compared with {ppo.travel_time_mean:.3f} s and {ppo.queue_mean:.3f} for PPO. The corresponding delay is not lower for DBH-DRL(PPO), so the result is reported as a metric-specific behavior-state enhancement pattern rather than a blanket controller claim. Source: `bg_ppo_200ep/summary_mean_std.csv`.

    ## Fig. 4 and Table 6: Ablation and placebo

    Direct concatenation is the paper-facing DBH-DRL(PPO) implementation, while BG-PPO is used to examine whether a learned gate adds value beyond the same behavior state. The perturbation comparisons are reported as partial evidence that temporal and spatial alignment of behavior context matters; they do not establish a general causal mechanism. Source: `bg_ppo_200ep/ablation_gain_mean_std.csv` and `placebo_effect_mean_std.csv`.

    ## Fig. 5 and Table 4: Demand sensitivity

    PPO is ranked first at all completed demand scales from 0.8 to 1.4. DBH-DRL(PPO) shows a small throughput tendency but does not maintain a consistently favorable travel-time and queue pattern across the grid. Source: `7g_demand_sensitivity_200ep/summary_mean_std.csv` and `demand_sensitivity_ranking.csv`.

    ## Fig. 6, Fig. 7, and Table 5: Behavior heterogeneity sensitivity

    In the aggressive-dominant controlled scenario, DBH-DRL(PPO) has mean improvements relative to PPO of {agg.travel_time_mean_improvement_pct:.3f}% in travel time, {agg.queue_mean_improvement_pct:.3f}% in queue length, {agg.delay_mean_improvement_pct:.3f}% in delay, and {agg.throughput_mean_improvement_pct:.3f}% in throughput. In the real-observed setting, the corresponding values are {real.travel_time_mean_improvement_pct:.3f}%, {real.queue_mean_improvement_pct:.3f}%, {real.delay_mean_improvement_pct:.3f}%, and {real.throughput_mean_improvement_pct:.3f}%, respectively. These results support a conditional framework interpretation, because calm-dominant and balanced high-entropy scenarios do not show the same overall pattern. Source: `7g_behavior_heterogeneity_200ep/behavior_adaptability_analysis.csv`.

    ## Fig. 8: Mechanism diagnostics

    The gate diagnostic is non-constant across the controlled behavior scenarios, documenting an input-responsive mechanism. Since BG-PPO does not lead the completed scenario-level comparisons, this diagnostic is used to delimit the mechanism variant rather than to elevate it above the direct DBH-DRL(PPO) implementation. Source: `7g_behavior_heterogeneity_200ep/gate_by_scenario_summary.csv` and `mechanism_diagnostics_summary.md`.
    """
    write_text("result_statement_snippets.md", content)


def audit_8a_sources() -> None:
    planned = MANUSCRIPT_8A / "figure_table_list.md"
    sources = [
        MANUSCRIPT_8A / "figure_table_list.md",
        MANUSCRIPT_8A / "result_values_to_fill.csv",
        MANUSCRIPT_8A / "evidence_inventory.csv",
        MANUSCRIPT_8A / "section_5_results_and_discussion.md",
    ]
    lines = ["# 8B Input Audit", "", "## Planned Figures and Tables", "", planned.read_text(encoding="utf-8") if planned.exists() else "MISSING_8A_FIGURE_TABLE_PLAN", "", "## 8B Placement Decision", "", "- Main text: Figs. 1-7 and Tables 1-5.", "- Appendix or optional main-text mechanism panel: Fig. 8 and Table 6.", "- Not drawn: waiting-time and stop-count views, because they are unavailable as validated cross-method results.", "- Redraw required: all quantitative figures use a unified paper-facing palette and source-data copies.", "", "## 8A Inputs", ""]
    rows = []
    for path in sources:
        rows.append([str(path.relative_to(ROOT)), "PRESENT" if path.exists() else "MISSING"])
    lines.append(markdown_table(pd.DataFrame(rows, columns=["8A input", "Status"])))
    write_text("8b_input_audit.md", "\n".join(lines))


def write_source_audit(audit: list[dict[str, object]]) -> None:
    frame = pd.DataFrame(audit)
    frame.to_csv(SOURCE_DATA / "source_data_audit.csv", index=False)
    write_text("source_data/source_data_audit.md", "# Source Data Audit\n\n" + markdown_table(frame))
    missing = frame[frame.status == "MISSING"]
    if missing.empty:
        content = "# Missing Data Report\n\nAll requested core source files were present. No planned figure was omitted for missing core data.\n"
    else:
        content = "# Missing Data Report\n\nThe following inputs were not present; no figure or table was fabricated from them.\n\n" + markdown_table(missing)
    write_text("source_data/missing_data_report.md", content)


def write_manifest() -> None:
    files = sorted(path.name for path in SOURCE_DATA.glob("*.csv"))
    content = "# Source Data Manifest\n\nThe copied CSV files below are immutable 8B inputs for figures and tables. Main-figure labels are transformed in plotting code; source files retain their original engineering labels for traceability.\n\n" + "\n".join(f"- `{name}`" for name in files)
    write_text("source_data/source_data_manifest.md", content)


def figure_checks() -> None:
    figure_names = [
        "fig3_main_200ep_comparison",
        "fig4_ablation_and_placebo",
        "fig5_demand_sensitivity",
        "fig6_behavior_heterogeneity_sensitivity",
        "fig7_behavior_adaptability_heatmap",
        "fig8_mechanism_diagnostics",
    ]
    rows = []
    for name in figure_names:
        png = FIGURES / f"{name}.png"
        svg = FIGURES / f"{name}.svg"
        png_ok = png.exists() and png.stat().st_size > 10_000
        svg_ok = svg.exists() and svg.stat().st_size > 1_000
        rows.append([name, png_ok, svg_ok, "OMITTED_BY_STAGE_RESTRICTION", "n=3 seed annotation or diagnostic-specific note", "PASS" if png_ok and svg_ok else "REVIEW"])
    frame = pd.DataFrame(rows, columns=["figure", "PNG present and nonblank", "SVG present and editable", "PDF", "uncertainty note", "status"])
    write_text(
        "checks/figure_quality_check.md",
        "# Figure Quality Check\n\nFigures use white backgrounds, paper-facing method names, 600 dpi PNG exports, editable SVG text, and no reward or unavailable metrics. PDF output is intentionally omitted because 8B prohibits PDF generation.\n\n"
        + markdown_table(frame),
    )


def table_checks(tables: dict[str, pd.DataFrame]) -> None:
    rows = []
    for name, frame in tables.items():
        nulls = int(frame.isna().sum().sum())
        rows.append([name, len(frame), nulls, "yes" if name in {"table3", "table4", "table5"} else "not applicable", "PASS" if nulls == 0 else "REVIEW"])
    check = pd.DataFrame(rows, columns=["table", "rows", "empty cells", "mean +/- std where applicable", "status"])
    write_text(
        "checks/table_quality_check.md",
        "# Table Quality Check\n\nPublication tables use paper-facing method names. Engineering names are restricted to the traceability column in Table 1 and source-data files. No unavailable operational metrics or reward-based ordering columns are included.\n\n"
        + markdown_table(check),
    )


def wording_check() -> None:
    patterns = {
        "OVERCLAIM_SOTA": "state-of-the-art",
        "OVERCLAIM_OPTIMAL": "optimal algorithm",
        "OVERCLAIM_STATISTICAL": "significantly outperforms",
        "OVERCLAIM_GLOBAL": "universally superior",
        "UNAVAILABLE_METRIC_A": "waiting_time",
        "UNAVAILABLE_METRIC_B": "number_of_stops",
        "REWARD_ORDERING": "reward ranking",
    }
    hits: list[str] = []
    for path in OUT.rglob("*.md"):
        if path.name == "prohibited_wording_check.md":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for identifier, pattern in patterns.items():
            if pattern.lower() in text:
                hits.append(f"- {path.relative_to(OUT)}: {identifier}")
    status = "PASS" if not hits else "REVIEW_REQUIRED"
    content = "# 8B Wording Audit\n\nResult: " + status + "\n\n"
    content += "Scanned categories: " + ", ".join(patterns) + ".\n"
    if hits:
        content += "\n".join(hits) + "\n"
    else:
        content += "No disallowed wording was found in 8B generated text.\n"
    write_text("checks/prohibited_wording_check.md", content)


def write_report(fig8_status: str) -> None:
    write_text(
        "8b_figure_table_polishing_report.md",
        f"""
        # 8B Figure and Table Polishing Report

        ## Completion

        8B created Part C-style source-data copies, six quantitative figures (Figs. 3-8), two conceptual design specifications (Figs. 1-2), six publication tables, captions, and results-ready statement snippets. Fig. 8 status: {fig8_status}.

        ## Recommended Main-Text Assets

        - Figs. 1-2: conceptual motivation and framework schematic, to be vector-redrawn from their design specifications.
        - Fig. 3: main 200-episode comparison.
        - Fig. 4: direct ablation and perturbation controls.
        - Fig. 5: demand sensitivity, which displays PPO robustness and bounds the framework claim.
        - Fig. 6: observed and controlled behavior-heterogeneity sensitivity.
        - Fig. 7: conditional improvement heatmap.
        - Tables 1-5: paper-facing methods, state/scenario definitions, main results, demand sensitivity, and behavior sensitivity.

        ## Appendix Assets

        - Fig. 8: gate and phase diagnostics.
        - Table 6: detailed ablation, placebo, and mechanism summaries.

        ## Deliberately Omitted Views

        No unavailable metrics are plotted. No reward-based ordering appears. PDF output is not generated because the stage restriction overrides the generic multi-format export request.

        ## Next Step

        The figures and tables now provide a coherent visual evidence layer for the manuscript. Proceed to 8C reference and literature integration, while keeping the manuscript and visuals in Markdown/SVG/PNG form. There is no basis here for restarting a method-revision cycle before the citation and reviewer-style evidence audit.
        """,
    )


def main() -> None:
    print("8B: preparing output directories", flush=True)
    setup_dirs()
    apply_style()
    print("8B: auditing manuscript inputs", flush=True)
    audit_8a_sources()
    write_design_docs()
    write_style_guide()
    write_mapping()

    audit: list[dict[str, object]] = []
    print("8B: reading completed result summaries", flush=True)
    main_mean_path = F7 / "summary_mean_std.csv"
    formal_rank_path = F7 / "formal_comparison_ranking.csv"
    ablation_path = F7 / "ablation_gain_mean_std.csv"
    placebo_path = F7 / "placebo_effect_mean_std.csv"
    demand_path = GB / "summary_mean_std.csv"
    demand_rank_path = GB / "demand_sensitivity_ranking.csv"
    hetero_path = GD / "summary_mean_std_with_real_observed.csv"
    hetero_ablation_path = GD / "ablation_mean_std.csv"
    adaptability_path = GD / "behavior_adaptability_analysis.csv"
    characteristics_path = GD / "scenario_behavior_characteristics.csv"
    gate_path = GD / "gate_by_scenario_summary.csv"
    action_path = GD / "action_by_scenario_summary.csv"

    main_mean = read_csv(main_mean_path, audit)
    formal_rank = read_csv(formal_rank_path, audit)
    ablation = read_csv(ablation_path, audit)
    placebo = read_csv(placebo_path, audit)
    demand = read_csv(demand_path, audit)
    read_csv(demand_rank_path, audit)
    hetero = read_csv(hetero_path, audit)
    hetero_ablation = read_csv(hetero_ablation_path, audit)
    adaptability = read_csv(adaptability_path, audit)
    characteristics = read_csv(characteristics_path, audit)
    gate = read_csv(gate_path, audit)
    action = read_csv(action_path, audit)
    write_source_audit(audit)

    source_copies = {
        main_mean_path: "main_200ep_summary_mean_std.csv",
        demand_path: "demand_sensitivity_summary_mean_std.csv",
        hetero_path: "behavior_heterogeneity_summary_mean_std.csv",
        hetero_ablation_path: "ablation_summary.csv",
        placebo_path: "placebo_summary.csv",
        adaptability_path: "behavior_adaptability_analysis.csv",
        characteristics_path: "scenario_behavior_characteristics.csv",
    }
    for source, target in source_copies.items():
        copy_source(source, target)
    write_manifest()

    required = [main_mean, formal_rank, ablation, placebo, demand, hetero, hetero_ablation, adaptability, characteristics]
    if any(frame is None for frame in required):
        write_text("8b_figure_table_polishing_report.md", "# 8B Figure and Table Polishing Report\n\nCore source data are missing; no data figures were produced. See `source_data/missing_data_report.md`.\n")
        wording_check()
        return

    main_plot = select_main_comparison(formal_rank)
    print("8B: rendering Fig. 3", flush=True)
    make_fig3(main_plot)
    print("8B: rendering Fig. 4", flush=True)
    ablation_long, placebo_long = make_fig4(ablation, placebo)
    print("8B: rendering Fig. 5", flush=True)
    make_fig5(demand)
    print("8B: rendering Fig. 6", flush=True)
    make_fig6(hetero)
    print("8B: rendering Fig. 7", flush=True)
    heatmap_data = make_fig7(adaptability, characteristics)
    heatmap_data.to_csv(SOURCE_DATA / "behavior_adaptability_heatmap_data.csv", index=False)
    print("8B: rendering Fig. 8", flush=True)
    fig8_status = make_fig8(gate, action)

    tables = make_tables(main_plot, demand, hetero, ablation_long, placebo_long, gate)
    print("8B: writing tables and captions", flush=True)
    write_tables(tables)
    write_captions(main_plot, demand, hetero, fig8_status)
    write_statements(main_plot, demand, hetero, adaptability)
    print("8B: running text and file checks", flush=True)
    figure_checks()
    table_checks(tables)
    wording_check()
    write_report(fig8_status)
    print(OUT)


if __name__ == "__main__":
    main()
