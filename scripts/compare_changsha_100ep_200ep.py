"""Compare Changsha WSL GPU + libsumo 100ep and 200ep DRL summaries.

This script only reads completed summary artifacts and writes diagnostic
reports/figures. It does not modify algorithms, actions, observations, rewards,
or any raw experiment outputs.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_100_DIR = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo"
DEFAULT_200_DIR = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo_extend_200ep"
DEFAULT_200_STATUS = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo_extend_200ep_run_status.csv"
GPU_REPORT_PATH = ROOT / "docs" / "behavior_signal_gpu_speedup_report.md"

METHOD_ORDER = [
    "DQN",
    "DQN + Behavior State",
    "DQN + Behavior State + Reward",
    "BHA-DDQN",
]
METHOD_LABELS = {
    "DQN": "DQN",
    "DQN + Behavior State": "DQN+BS",
    "DQN + Behavior State + Reward": "DQN+BS+BR",
    "BHA-DDQN": "BHA-DDQN",
}
METRICS = [
    "average_queue_length",
    "average_delay",
    "average_waiting_time",
    "throughput",
    "average_travel_time",
    "average_reward",
    "number_of_stops",
]
COST_METRICS = {
    "average_queue_length",
    "average_delay",
    "average_waiting_time",
    "average_travel_time",
    "number_of_stops",
}
MAIN_METRICS = ["average_delay", "average_queue_length", "average_travel_time", "throughput", "average_reward"]
METRIC_LABELS = {
    "average_queue_length": "Average queue length",
    "average_delay": "Average delay",
    "average_waiting_time": "Waiting time",
    "throughput": "Throughput",
    "average_travel_time": "Travel time",
    "average_reward": "Average reward",
    "number_of_stops": "Stops",
}


def improvement_percent(new_value: float, base_value: float, metric: str) -> float:
    if pd.isna(new_value) or pd.isna(base_value) or base_value == 0:
        return math.nan
    if metric in COST_METRICS:
        return (base_value - new_value) / abs(base_value) * 100.0
    return (new_value - base_value) / abs(base_value) * 100.0


def best_method(mean_std: pd.DataFrame, metric: str) -> str:
    column = f"{metric}_mean"
    if metric in COST_METRICS:
        idx = mean_std[column].idxmin()
    else:
        idx = mean_std[column].idxmax()
    return str(mean_std.loc[idx, "experiment_name"])


def ordered_methods(frame: pd.DataFrame) -> List[str]:
    present = set(frame["experiment_name"].astype(str).unique())
    return [method for method in METHOD_ORDER if method in present]


def write_markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    rows = ["| " + " | ".join(frame.columns.astype(str)) + " |"]
    rows.append("| " + " | ".join(["---"] * len(frame.columns)) + " |")
    for _, row in frame.iterrows():
        values = []
        for value in row.tolist():
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def load_required(summary_dir: Path, name: str) -> pd.DataFrame:
    path = summary_dir / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def compare_metrics(mean_100: pd.DataFrame, mean_200: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    common_methods = [method for method in METHOD_ORDER if method in set(mean_100["experiment_name"]) and method in set(mean_200["experiment_name"])]
    for method in common_methods:
        row_100 = mean_100[mean_100["experiment_name"] == method].iloc[0]
        row_200 = mean_200[mean_200["experiment_name"] == method].iloc[0]
        for metric in METRICS:
            value_100 = float(row_100[f"{metric}_mean"])
            value_200 = float(row_200[f"{metric}_mean"])
            std_100 = float(row_100.get(f"{metric}_std", math.nan))
            std_200 = float(row_200.get(f"{metric}_std", math.nan))
            rows.append(
                {
                    "experiment_name": method,
                    "metric": metric,
                    "mean_100ep": value_100,
                    "mean_200ep": value_200,
                    "std_100ep": std_100,
                    "std_200ep": std_200,
                    "improvement_200_vs_100_percent": improvement_percent(value_200, value_100, metric),
                    "std_change_200_vs_100_percent": (std_200 - std_100) / abs(std_100) * 100.0 if std_100 else math.nan,
                    "metric_direction": "lower_is_better" if metric in COST_METRICS else "higher_is_better",
                }
            )
    return pd.DataFrame(rows)


def compare_convergence(conv_100: pd.DataFrame, conv_200: pd.DataFrame) -> pd.DataFrame:
    if conv_100.empty or conv_200.empty:
        return pd.DataFrame()
    rows: List[Dict[str, object]] = []
    for method in METHOD_ORDER:
        old = conv_100[conv_100["experiment_name"] == method]
        new = conv_200[conv_200["experiment_name"] == method]
        if old.empty or new.empty:
            continue
        old_row = old.iloc[0]
        new_row = new.iloc[0]
        rows.append(
            {
                "experiment_name": method,
                "stable_100ep": bool(old_row.get("stable_5pct_both", False)),
                "stable_200ep": bool(new_row.get("stable_5pct_both", False)),
                "still_improving_100ep": bool(old_row.get("still_improving", True)),
                "still_improving_200ep": bool(new_row.get("still_improving", True)),
                "recommend_300ep_200ep": bool(new_row.get("recommend_extend_to_300", True)),
                "reward_last20_100ep": old_row.get("reward_last20_mean", math.nan),
                "reward_last20_200ep": new_row.get("reward_last20_mean", math.nan),
                "queue_last20_100ep": old_row.get("queue_last20_mean", math.nan),
                "queue_last20_200ep": new_row.get("queue_last20_mean", math.nan),
            }
        )
    return pd.DataFrame(rows)


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")


def save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figures_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_metric_comparison(comparison: pd.DataFrame, figures_dir: Path) -> None:
    subset = comparison[comparison["metric"].isin(MAIN_METRICS)].copy()
    subset["label"] = subset["experiment_name"].map(METHOD_LABELS)
    pivot = subset.pivot(index="label", columns="metric", values="improvement_200_vs_100_percent")
    pivot = pivot.reindex([METHOD_LABELS[m] for m in METHOD_ORDER])
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = range(len(pivot.index))
    width = 0.15
    metrics = list(pivot.columns)
    colors = ["#5A6F8F", "#4F8A8B", "#7A6A9E", "#C27B58", "#3D7C5C"]
    for i, metric in enumerate(metrics):
        ax.bar([v + (i - (len(metrics) - 1) / 2) * width for v in x], pivot[metric].values, width=width, label=METRIC_LABELS.get(metric, metric), color=colors[i % len(colors)])
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(pivot.index, rotation=15)
    ax.set_ylabel("200ep vs 100ep improvement (%)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    style_axes(ax)
    save_figure(fig, figures_dir, "fig_100ep_vs_200ep_metrics")


def plot_convergence_comparison(convergence: pd.DataFrame, figures_dir: Path) -> None:
    if convergence.empty:
        return
    data = convergence.copy()
    data["label"] = data["experiment_name"].map(METHOD_LABELS)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = range(len(data))
    ax.bar([i - 0.18 for i in x], data["reward_last20_100ep"], width=0.36, label="100ep", color="#5A6F8F")
    ax.bar([i + 0.18 for i in x], data["reward_last20_200ep"], width=0.36, label="200ep", color="#C27B58")
    ax.set_xticks(list(x))
    ax.set_xticklabels(data["label"], rotation=15)
    ax.set_ylabel("Reward last-20-episode mean")
    ax.legend(frameon=False)
    style_axes(ax)
    save_figure(fig, figures_dir, "fig_100ep_vs_200ep_convergence")


def ablation_monotonic(mean_std: pd.DataFrame) -> Dict[str, bool]:
    results: Dict[str, bool] = {}
    methods = METHOD_ORDER
    indexed = mean_std.set_index("experiment_name")
    for metric in METRICS:
        values = [float(indexed.loc[method, f"{metric}_mean"]) for method in methods if method in indexed.index]
        if len(values) != len(methods):
            results[metric] = False
            continue
        if metric in COST_METRICS:
            results[metric] = all(values[i + 1] <= values[i] for i in range(len(values) - 1))
        else:
            results[metric] = all(values[i + 1] >= values[i] for i in range(len(values) - 1))
    return results


def update_gpu_report(section: str) -> None:
    marker = "## 22. Stage 5D Extend 200ep Summary Diagnosis"
    previous = GPU_REPORT_PATH.read_text(encoding="utf-8", errors="ignore") if GPU_REPORT_PATH.exists() else ""
    if marker in previous:
        previous = previous.split(marker, 1)[0].rstrip()
    GPU_REPORT_PATH.write_text(previous.rstrip() + "\n\n" + section.strip() + "\n", encoding="utf-8")


def write_report(
    output_path: Path,
    status: pd.DataFrame,
    mean_200: pd.DataFrame,
    comparison: pd.DataFrame,
    convergence: pd.DataFrame,
) -> Dict[str, object]:
    counts = status["status"].value_counts().to_dict() if not status.empty else {}
    completed = counts.get("COMPLETED", 0) + counts.get("COMPLETED_RECOVERED", 0)
    bha_best = [metric for metric in METRICS if best_method(mean_200, metric) == "BHA-DDQN"]
    mono = ablation_monotonic(mean_200)
    monotonic_count = sum(bool(v) for v in mono.values())
    improvement_rows = comparison[comparison["improvement_200_vs_100_percent"] > 0]
    improved_count = int(len(improvement_rows))
    total_compare = int(len(comparison))
    convergence_ok = bool(convergence["stable_200ep"].all()) if not convergence.empty and "stable_200ep" in convergence else False
    recommend_300 = bool(convergence["recommend_300ep_200ep"].any()) if not convergence.empty and "recommend_300ep_200ep" in convergence else True
    tuning_recommended = (len(bha_best) < 3) or (monotonic_count < len(METRICS)) or recommend_300
    paper_ready = (len(bha_best) >= 3) and (monotonic_count >= 4) and convergence_ok and not recommend_300

    best_rows = []
    for metric in METRICS:
        best_rows.append({"metric": metric, "best_method_200ep": best_method(mean_200, metric)})
    best_frame = pd.DataFrame(best_rows)
    mono_frame = pd.DataFrame([{"metric": metric, "ablation_monotonic_200ep": value} for metric, value in mono.items()])

    lines = [
        "# Changsha 200ep Formal Result Diagnosis",
        "",
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 1. Completeness",
        "",
        f"- Status rows: {len(status)}.",
        f"- COMPLETED + COMPLETED_RECOVERED: {completed}.",
        f"- RUNNING: {counts.get('RUNNING', 0)}.",
        f"- PENDING/PENDING_RETRY: {counts.get('PENDING', 0) + counts.get('PENDING_RETRY', 0)}.",
        f"- FAILED: {counts.get('FAILED', 0)}.",
        "",
        "## 2. 200ep Means And Standard Deviations",
        "",
        write_markdown_table(mean_200),
        "",
        "## 3. Current Best Method",
        "",
        write_markdown_table(best_frame),
        "",
        f"BHA-DDQN is best on {len(bha_best)}/{len(METRICS)} tracked metrics: {', '.join(bha_best) if bha_best else 'none'}.",
        "",
        "## 4. Ablation Monotonicity",
        "",
        write_markdown_table(mono_frame),
        "",
        f"Monotonic ablation metrics: {monotonic_count}/{len(METRICS)}.",
        "",
        "## 5. 100ep vs 200ep",
        "",
        f"Positive 200ep-vs-100ep improvements: {improved_count}/{total_compare} method-metric pairs.",
        "",
        write_markdown_table(comparison[["experiment_name", "metric", "mean_100ep", "mean_200ep", "improvement_200_vs_100_percent"]]),
        "",
        "## 6. Convergence",
        "",
        write_markdown_table(convergence) if not convergence.empty else "(convergence diagnostics missing)",
        "",
        f"All 200ep DRL methods stable by reward+queue 5% rule: {convergence_ok}.",
        f"Recommend considering 300ep: {recommend_300}.",
        "",
        "## 7. Recommendation",
        "",
        f"- Hyperparameter/tuning check recommended: {tuning_recommended}.",
        f"- Ready for formal paper-result writing without caveat: {paper_ready}.",
        "- Safe wording remains cautious unless BHA-DDQN is consistently best and the ablation trend is stable.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "bha_best_count": len(bha_best),
        "bha_best_metrics": ", ".join(bha_best) if bha_best else "none",
        "monotonic_count": monotonic_count,
        "improved_count": improved_count,
        "total_compare": total_compare,
        "convergence_ok": convergence_ok,
        "recommend_300": recommend_300,
        "tuning_recommended": tuning_recommended,
        "paper_ready": paper_ready,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_100_dir", default=str(DEFAULT_100_DIR))
    parser.add_argument("--summary_200_dir", default=str(DEFAULT_200_DIR))
    parser.add_argument("--status_200_path", default=str(DEFAULT_200_STATUS))
    args = parser.parse_args()

    summary_100 = Path(args.summary_100_dir)
    summary_200 = Path(args.summary_200_dir)
    status_200 = Path(args.status_200_path)
    figures_dir = summary_200 / "figures"

    mean_100 = load_required(summary_100, "summary_mean_std.csv")
    mean_200 = load_required(summary_200, "summary_mean_std.csv")
    conv_100 = load_required(summary_100, "convergence_diagnosis.csv")
    conv_200 = load_required(summary_200, "convergence_diagnosis.csv")
    status = pd.read_csv(status_200) if status_200.exists() else pd.DataFrame()

    comparison = compare_metrics(mean_100, mean_200)
    convergence = compare_convergence(conv_100, conv_200)
    comparison.to_csv(summary_200 / "comparison_100ep_vs_200ep.csv", index=False, encoding="utf-8-sig")
    convergence.to_csv(summary_200 / "convergence_100ep_vs_200ep.csv", index=False, encoding="utf-8-sig")
    plot_metric_comparison(comparison, figures_dir)
    plot_convergence_comparison(convergence, figures_dir)
    report_stats = write_report(summary_200 / "formal_200ep_result_report.md", status, mean_200, comparison, convergence)

    update_gpu_report(
        f"""
## 22. Stage 5D Extend 200ep Summary Diagnosis

- 200ep DRL extension summary directory: {summary_200.as_posix()}
- 100ep comparison directory: {summary_100.as_posix()}
- BHA-DDQN best-metric count at 200ep: {report_stats['bha_best_count']} / {len(METRICS)}
- BHA-DDQN best metrics: {report_stats['bha_best_metrics']}
- Monotonic ablation metrics at 200ep: {report_stats['monotonic_count']} / {len(METRICS)}
- Positive 200ep-vs-100ep improvements: {report_stats['improved_count']} / {report_stats['total_compare']}
- 200ep convergence stable by reward+queue 5% rule: {report_stats['convergence_ok']}
- Recommend considering 300ep: {report_stats['recommend_300']}
- Recommend hyperparameter/tuning check: {report_stats['tuning_recommended']}
- Ready for formal paper-result writing without caveat: {report_stats['paper_ready']}
- Artifacts:
  - {summary_200.as_posix()}/comparison_100ep_vs_200ep.csv
  - {summary_200.as_posix()}/convergence_100ep_vs_200ep.csv
  - {summary_200.as_posix()}/formal_200ep_result_report.md
  - {figures_dir.as_posix()}/fig_100ep_vs_200ep_metrics.png
  - {figures_dir.as_posix()}/fig_100ep_vs_200ep_convergence.png
"""
    )
    print(f"[OK] wrote {summary_200 / 'comparison_100ep_vs_200ep.csv'}")
    print(f"[OK] wrote {summary_200 / 'convergence_100ep_vs_200ep.csv'}")
    print(f"[OK] wrote {summary_200 / 'formal_200ep_result_report.md'}")


if __name__ == "__main__":
    main()
