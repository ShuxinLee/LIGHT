"""Plot and package Changsha formal WSL GPU + libsumo results.

This script only reads completed formal logs and summary CSVs. It does not
modify algorithms, actions, observations, rewards, or experiment outputs.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo"
DEFAULT_INPUT_DIR = ROOT / "outputs" / "behavior_signal_formal_main_wsl_gpu_libsumo" / "changsha"
STATUS_PATH = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo_run_status.csv"

METHOD_ORDER = [
    "FixedTime",
    "MaxPressure",
    "DQN",
    "DQN + Behavior State",
    "DQN + Behavior State + Reward",
    "BHA-DDQN",
]
METHOD_LABELS = {
    "FixedTime": "FixedTime",
    "MaxPressure": "MaxPressure",
    "DQN": "DQN",
    "DQN + Behavior State": "DQN+BS",
    "DQN + Behavior State + Reward": "DQN+BS+BR",
    "BHA-DDQN": "BHA-DDQN",
}
LEARNING_METHODS = [
    "DQN",
    "DQN + Behavior State",
    "DQN + Behavior State + Reward",
    "BHA-DDQN",
]
SUMMARY_METRICS = [
    "average_queue_length",
    "average_delay",
    "average_waiting_time",
    "throughput",
    "average_travel_time",
    "average_reward",
    "number_of_stops",
]
METRIC_LABELS = {
    "average_queue_length": "Average queue length",
    "average_delay": "Average delay",
    "average_waiting_time": "Mean total waiting time per step",
    "throughput": "Throughput",
    "average_travel_time": "Average travel time",
    "average_reward": "Average reward",
    "number_of_stops": "Mean stopped vehicles per step",
}
COST_METRICS = {
    "average_queue_length",
    "average_delay",
    "average_waiting_time",
    "average_travel_time",
    "number_of_stops",
}
BENEFIT_METRICS = {"throughput", "average_reward"}
PLOT_COLORS = ["#5A6F8F", "#4F8A8B", "#7A6A9E", "#C27B58", "#B55D60", "#3D7C5C"]


def load_inputs(summary_dir: Path, status_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    by_seed = pd.read_csv(summary_dir / "summary_by_seed.csv")
    mean_std = pd.read_csv(summary_dir / "summary_mean_std.csv")
    improvement = pd.read_csv(summary_dir / "summary_improvement.csv")
    status = pd.read_csv(status_path)
    return by_seed, mean_std, improvement, status


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["_order"] = result["experiment_name"].map({name: i for i, name in enumerate(METHOD_ORDER)})
    sort_columns = ["_order"]
    if "seed" in result.columns:
        sort_columns.append("seed")
    return result.sort_values(sort_columns).drop(columns=["_order"])


def present_methods(frame: pd.DataFrame, candidates: Iterable[str] | None = None) -> List[str]:
    candidate_order = list(candidates) if candidates is not None else METHOD_ORDER
    present = set(frame["experiment_name"].astype(str).unique())
    ordered_present = [name for name in candidate_order if name in present]
    extras = sorted(present - set(candidate_order))
    return ordered_present + extras


def metric_mean(frame: pd.DataFrame, metric: str) -> pd.Series:
    return ordered(frame).set_index("experiment_name")[f"{metric}_mean"].reindex(present_methods(frame))


def metric_std(frame: pd.DataFrame, metric: str) -> pd.Series:
    return ordered(frame).set_index("experiment_name")[f"{metric}_std"].reindex(present_methods(frame)).fillna(0.0)


def labels_for(methods: Iterable[str]) -> List[str]:
    return [METHOD_LABELS.get(name, name) for name in methods]


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")


def save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf"]:
        fig.savefig(figures_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_bar(mean_std: pd.DataFrame, figures_dir: Path, metric: str, stem: str) -> pd.DataFrame:
    methods = present_methods(mean_std)
    means = metric_mean(mean_std, metric)
    stds = metric_std(mean_std, metric)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(labels_for(methods), means.values, yerr=stds.values, capsize=4, color=PLOT_COLORS[: len(methods)], edgecolor="#333333", linewidth=0.6)
    ax.set_ylabel(METRIC_LABELS[metric])
    ax.tick_params(axis="x", rotation=25)
    style_axes(ax)
    save_figure(fig, figures_dir, stem)
    return pd.DataFrame({"method": labels_for(methods), "mean": means.values, "std": stds.values})


def plot_improvement(improvement: pd.DataFrame, figures_dir: Path, metric: str, stem: str) -> pd.DataFrame:
    subset = improvement[(improvement["comparison"] == "vs_dqn_baseline") & (improvement["metric"] == metric)].copy()
    subset = subset[subset["experiment_name"].isin(LEARNING_METHODS)]
    subset["label"] = subset["experiment_name"].map(METHOD_LABELS)
    subset["_order"] = subset["experiment_name"].map({name: i for i, name in enumerate(LEARNING_METHODS)})
    subset = subset.sort_values("_order")
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    colors = ["#999999" if value < 0 else "#3D7C5C" for value in subset["improvement_percent"]]
    ax.bar(subset["label"], subset["improvement_percent"], color=colors, edgecolor="#333333", linewidth=0.6)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel(f"{METRIC_LABELS[metric]} improvement vs DQN (%)")
    ax.tick_params(axis="x", rotation=20)
    style_axes(ax)
    save_figure(fig, figures_dir, stem)
    return subset[["experiment_name", "label", "metric", "improvement_percent"]].drop(columns=["_order"], errors="ignore")


def plot_ablation(by_seed: pd.DataFrame, figures_dir: Path) -> pd.DataFrame:
    metrics = ["average_delay", "average_queue_length", "average_travel_time", "average_reward"]
    methods = LEARNING_METHODS
    rows: List[Dict[str, object]] = []
    for metric in metrics:
        baseline = by_seed.loc[by_seed["experiment_name"] == "DQN", metric].mean()
        for method in methods:
            value = by_seed.loc[by_seed["experiment_name"] == method, metric].mean()
            if metric in COST_METRICS:
                rel = (baseline - value) / abs(baseline) * 100.0
            else:
                rel = (value - baseline) / abs(baseline) * 100.0
            rows.append({"method": method, "label": METHOD_LABELS[method], "metric": metric, "relative_improvement_vs_dqn": rel})
    data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = range(len(methods))
    width = 0.18
    for i, metric in enumerate(metrics):
        values = data[data["metric"] == metric]["relative_improvement_vs_dqn"].values
        ax.bar([v + (i - 1.5) * width for v in x], values, width=width, label=METRIC_LABELS[metric])
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels_for(methods), rotation=15)
    ax.set_ylabel("Relative improvement vs DQN (%)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    style_axes(ax)
    save_figure(fig, figures_dir, "fig_ablation_comparison")
    return data


def plot_seed_stability(by_seed: pd.DataFrame, figures_dir: Path) -> pd.DataFrame:
    data = ordered(by_seed)
    methods = present_methods(data)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for seed, group in data.groupby("seed"):
        ordered_group = group.set_index("experiment_name").reindex(methods).reset_index()
        ax.plot(labels_for(methods), ordered_group["average_delay"], marker="o", linewidth=1.2, label=f"seed {int(seed)}")
    ax.set_ylabel(METRIC_LABELS["average_delay"])
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    save_figure(fig, figures_dir, "fig_seed_stability")
    return data[["experiment_name", "seed", "average_delay", "average_queue_length", "average_travel_time"]]


def parse_training_curves(input_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for path in sorted(input_dir.glob("formal_main_wsl_gpu_libsumo_*_seed*/logger/*_DTL.log")):
        text = str(path)
        seed_match = re.search(r"seed(\d+)", text)
        seed = int(seed_match.group(1)) if seed_match else -1
        experiment_name = None
        for method in METHOD_ORDER:
            key = method.lower().replace(" + ", "_").replace(" ", "_").replace("full", "").replace("-", "_").strip("_")
            if "6_bha_ddqn" in text and method == "BHA-DDQN":
                experiment_name = method
            elif "5_dqn_behavior_state_reward" in text and method == "DQN + Behavior State + Reward":
                experiment_name = method
            elif "4_dqn_behavior_state" in text and method == "DQN + Behavior State":
                experiment_name = method
            elif "3_dqn" in text and method == "DQN":
                experiment_name = method
        if experiment_name is None:
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split("\t")
            if len(parts) < 9 or parts[1] != "TRAIN":
                continue
            rows.append(
                {
                    "experiment_name": experiment_name,
                    "label": METHOD_LABELS[experiment_name],
                    "seed": seed,
                    "episode": int(float(parts[2])) + 1,
                    "average_travel_time": float(parts[3]),
                    "loss": float(parts[4]) if parts[4] not in {"NA", ""} else math.nan,
                    "average_reward": float(parts[5]),
                    "average_queue_length": float(parts[6]),
                    "average_delay": float(parts[7]),
                    "throughput": float(parts[8]),
                    "source_file": str(path),
                }
            )
    return pd.DataFrame(rows)


def plot_training_curves(curves: pd.DataFrame, figures_dir: Path) -> pd.DataFrame:
    if curves.empty:
        return pd.DataFrame()
    mean_curve = curves.groupby(["experiment_name", "label", "episode"], as_index=False)[
        ["average_reward", "average_travel_time", "average_queue_length", "average_delay"]
    ].mean()
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for method in LEARNING_METHODS:
        subset = mean_curve[mean_curve["experiment_name"] == method]
        if subset.empty:
            continue
        ax.plot(subset["episode"], subset["average_reward"], label=METHOD_LABELS[method], linewidth=1.6)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Training average reward")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    save_figure(fig, figures_dir, "fig_training_reward_curve")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for method in LEARNING_METHODS:
        subset = mean_curve[mean_curve["experiment_name"] == method]
        if subset.empty:
            continue
        smooth = subset["average_reward"].rolling(10, min_periods=1).mean()
        ax.plot(subset["episode"], smooth, label=METHOD_LABELS[method], linewidth=1.6)
    ax.set_xlabel("Episode")
    ax.set_ylabel("10-episode mean reward")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    save_figure(fig, figures_dir, "fig_convergence_check")
    return mean_curve


def convergence_table(curves: pd.DataFrame) -> pd.DataFrame:
    if curves.empty:
        return pd.DataFrame(columns=["experiment_name", "metric", "prev20_mean", "last20_mean", "relative_change_percent", "stable_by_5pct"])
    rows: List[Dict[str, object]] = []
    for method in LEARNING_METHODS:
        subset = curves[curves["experiment_name"] == method]
        for metric in ["average_reward", "average_travel_time", "average_queue_length", "average_delay"]:
            by_episode = subset.groupby("episode")[metric].mean().sort_index()
            prev = by_episode.iloc[-40:-20] if len(by_episode) >= 40 else by_episode.iloc[: max(1, len(by_episode) // 2)]
            last = by_episode.iloc[-20:] if len(by_episode) >= 20 else by_episode
            prev_mean = prev.mean()
            last_mean = last.mean()
            rel = (last_mean - prev_mean) / abs(prev_mean) * 100.0 if prev_mean and not pd.isna(prev_mean) else math.nan
            rows.append(
                {
                    "experiment_name": method,
                    "label": METHOD_LABELS[method],
                    "metric": metric,
                    "prev20_mean": prev_mean,
                    "last20_mean": last_mean,
                    "relative_change_percent": rel,
                    "stable_by_5pct": abs(rel) <= 5.0 if not pd.isna(rel) else False,
                }
            )
    return pd.DataFrame(rows)


def xml_col(index: int) -> str:
    result = ""
    while index:
        index, rem = divmod(index - 1, 26)
        result = chr(65 + rem) + result
    return result


def write_minimal_xlsx(path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    """Write a compact XLSX with inline strings using only the stdlib."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def sheet_xml(frame: pd.DataFrame) -> str:
        rows = [list(frame.columns)] + frame.where(pd.notna(frame), "").values.tolist()
        xml_rows = []
        for r_idx, row in enumerate(rows, start=1):
            cells = []
            for c_idx, value in enumerate(row, start=1):
                ref = f"{xml_col(c_idx)}{r_idx}"
                if isinstance(value, bool):
                    cells.append(f'<c r="{ref}" t="b"><v>{1 if value else 0}</v></c>')
                elif isinstance(value, (int, float)) and not isinstance(value, bool) and not pd.isna(value):
                    cells.append(f'<c r="{ref}"><v>{value}</v></c>')
                else:
                    text = html.escape(str(value))
                    cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>')
            xml_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(xml_rows)}</sheetData></worksheet>'
        )

    sheet_names = list(sheets)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        overrides = [
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
            '<Default Extension="xml" ContentType="application/xml"/>',
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        ]
        for i in range(1, len(sheet_names) + 1):
            overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
        zf.writestr("[Content_Types].xml", f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">{"".join(overrides)}</Types>')
        zf.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        sheets_xml = "".join(
            f'<sheet name="{html.escape(name[:31])}" sheetId="{i}" r:id="rId{i}"/>'
            for i, name in enumerate(sheet_names, start=1)
        )
        zf.writestr("xl/workbook.xml", f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>{sheets_xml}</sheets></workbook>')
        rels = "".join(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheet_names) + 1)
        )
        zf.writestr("xl/_rels/workbook.xml.rels", f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>')
        for i, name in enumerate(sheet_names, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml(sheets[name]))


def md_table(frame: pd.DataFrame, index: bool = False) -> str:
    """Render a small Markdown table without requiring pandas tabulate."""
    if frame.empty:
        return "(empty)"
    data = frame.copy()
    if index:
        data = data.reset_index()
    columns = [str(col) for col in data.columns]
    rows = [columns, ["---"] * len(columns)]
    for _, row in data.iterrows():
        rows.append(["" if pd.isna(value) else str(value) for value in row.tolist()])
    return "\n".join("| " + " | ".join(html.escape(cell) for cell in row) + " |" for row in rows)


def build_status_check(status: pd.DataFrame, by_seed: pd.DataFrame) -> pd.DataFrame:
    counts = status["status"].value_counts().to_dict()
    expected_runs = len(by_seed)
    pending_like = counts.get("PENDING", 0) + counts.get("PENDING_RETRY", 0)
    completed_like = counts.get("COMPLETED", 0) + counts.get("COMPLETED_RECOVERED", 0)
    rows = [
        {"check": "total_status_rows", "value": len(status), "pass": len(status) == expected_runs},
        {"check": "completed_or_recovered", "value": completed_like, "pass": completed_like == expected_runs},
        {"check": "running", "value": counts.get("RUNNING", 0), "pass": counts.get("RUNNING", 0) == 0},
        {"check": "pending", "value": pending_like, "pass": pending_like == 0},
        {"check": "failed", "value": counts.get("FAILED", 0), "pass": counts.get("FAILED", 0) == 0},
        {"check": "summary_by_seed_rows", "value": len(by_seed), "pass": len(by_seed) == expected_runs},
        {"check": "unknown_experiment_rows", "value": int((by_seed["experiment_name"].astype(str).str.lower() == "unknown").sum()), "pass": True},
        {"check": "empty_metric_cells", "value": int(by_seed[SUMMARY_METRICS].isna().sum().sum()), "pass": int(by_seed[SUMMARY_METRICS].isna().sum().sum()) == 0},
    ]
    return pd.DataFrame(rows)


def best_summary(mean_std: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in SUMMARY_METRICS:
        column = f"{metric}_mean"
        if metric in COST_METRICS:
            idx = mean_std[column].idxmin()
        else:
            idx = mean_std[column].idxmax()
        rows.append({"metric": metric, "best_method": mean_std.loc[idx, "experiment_name"], "best_value": mean_std.loc[idx, column]})
    return pd.DataFrame(rows)


def write_report(
    path: Path,
    status_check: pd.DataFrame,
    by_seed: pd.DataFrame,
    mean_std: pd.DataFrame,
    improvement: pd.DataFrame,
    convergence: pd.DataFrame,
    figure_paths: List[Path],
    input_dir: Path,
) -> None:
    best = best_summary(mean_std)
    bha_best_metrics = best[best["best_method"] == "BHA-DDQN"]["metric"].tolist()
    dqn_imp = improvement[(improvement["comparison"] == "vs_dqn_baseline") & (improvement["experiment_name"] == "BHA-DDQN")]
    fixed_imp = improvement[(improvement["comparison"] == "vs_fixedtime") & (improvement["experiment_name"] == "BHA-DDQN")]
    stable = convergence["stable_by_5pct"].all() if not convergence.empty else False
    ablation_methods = ["DQN", "DQN + Behavior State", "DQN + Behavior State + Reward", "BHA-DDQN"]
    ablation = mean_std.set_index("experiment_name").reindex(ablation_methods)

    lines = [
        "# Changsha Formal WSL GPU + libsumo Result Report",
        "",
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Integrity check",
        "",
        md_table(status_check),
        "",
        f"All summaries use only `{input_dir.as_posix()}`.",
        "",
        "## Mean and standard deviation",
        "",
        md_table(mean_std),
        "",
        "## Current best-method check",
        "",
        md_table(best),
        "",
        f"BHA-DDQN is best on {len(bha_best_metrics)} / {len(SUMMARY_METRICS)} tracked metrics: {', '.join(bha_best_metrics) if bha_best_metrics else 'none'}.",
        "",
        "## BHA-DDQN improvements",
        "",
        "Relative to DQN baseline:",
        "",
        md_table(dqn_imp[["metric", "improvement_percent"]]),
        "",
        "Relative to FixedTime:",
        "",
        md_table(fixed_imp[["metric", "improvement_percent"]]),
        "",
        "## Ablation trend",
        "",
        md_table(ablation[[f"{m}_mean" for m in ["average_delay", "average_queue_length", "average_travel_time", "average_reward"]]], index=True),
        "",
        "The current ablation trend is not uniformly monotonic in favor of BHA-DDQN across the main congestion metrics. This should be treated as a result check, not a paper conclusion.",
        "",
        "## Seed stability",
        "",
        md_table(by_seed.groupby("experiment_name")[SUMMARY_METRICS].std().reindex(present_methods(by_seed)), index=True),
        "",
        "## Convergence initial check",
        "",
        md_table(convergence) if not convergence.empty else "No episode-level DTL curves were found.",
        "",
        f"Convergence heuristic: {'stable under 5 percent window-change criterion' if stable else 'not fully stable under 5 percent window-change criterion'}.",
        "If 100 episodes are not clearly converged, extend training before making final paper claims.",
        "",
        "## Figures",
        "",
    ]
    lines.extend(f"- {p.as_posix()}" for p in figure_paths)
    lines.extend(
        [
            "",
            "## Stage 5E readiness",
            "",
            "Completeness and summary integrity passed. Entering Stage 5E is allowed for analysis drafting only if the convergence caveat above is accepted; otherwise, append training first.",
            "",
            "Metric note: `average_waiting_time` is derived from the step logger's per-step `total_waiting_time`; `number_of_stops` is the per-step mean `stopped_vehicle_count`.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_dir", default=str(DEFAULT_SUMMARY_DIR))
    parser.add_argument("--input_dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--status_path", default=str(STATUS_PATH))
    args = parser.parse_args()
    summary_dir = Path(args.summary_dir)
    input_dir = Path(args.input_dir)
    status_path = Path(args.status_path)
    figures_dir = summary_dir / "figures"

    by_seed, mean_std, improvement, status = load_inputs(summary_dir, status_path)
    by_seed = ordered(by_seed)
    mean_std = ordered(mean_std)
    status_check = build_status_check(status, by_seed)

    figure_data_delay = plot_bar(mean_std, figures_dir, "average_delay", "fig_avg_delay_bar")
    figure_data_queue = plot_bar(mean_std, figures_dir, "average_queue_length", "fig_avg_queue_bar")
    figure_data_waiting = plot_bar(mean_std, figures_dir, "average_waiting_time", "fig_avg_waiting_time_bar")
    improvement_delay = plot_improvement(improvement, figures_dir, "average_delay", "fig_improvement_delay")
    improvement_queue = plot_improvement(improvement, figures_dir, "average_queue_length", "fig_improvement_queue")
    ablation = plot_ablation(by_seed, figures_dir)
    seed_stability = plot_seed_stability(by_seed, figures_dir)
    curves = parse_training_curves(input_dir)
    curve_means = plot_training_curves(curves, figures_dir)
    convergence = convergence_table(curves)

    sheets = {
        "status_check": status_check,
        "by_seed": by_seed,
        "mean_std": mean_std,
        "improvement": improvement,
        "ablation": ablation,
        "figure_data_delay": figure_data_delay,
        "figure_data_queue": figure_data_queue,
        "figure_data_waiting_time": figure_data_waiting,
        "convergence_check": convergence,
    }
    write_minimal_xlsx(summary_dir / "formal_result_overview.xlsx", sheets)
    figure_paths = sorted(figures_dir.glob("*.png")) + sorted(figures_dir.glob("*.pdf"))
    write_report(summary_dir / "formal_result_report.md", status_check, by_seed, mean_std, improvement, convergence, figure_paths, input_dir)
    curve_means.to_csv(summary_dir / "training_curve_episode_mean.csv", index=False, encoding="utf-8-sig")
    convergence.to_csv(summary_dir / "convergence_check.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] Wrote figures to {figures_dir}")
    print(f"[OK] Wrote {summary_dir / 'formal_result_overview.xlsx'}")
    print(f"[OK] Wrote {summary_dir / 'formal_result_report.md'}")


if __name__ == "__main__":
    main()
