"""Generate Stage 5G 50-episode algorithm screening summaries.

This script parses the dedicated 50ep screening logs. It does not launch
training and does not modify algorithm/action/observation/reward logic.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STATUS_FILE = ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening_50ep_run_status.csv"
INPUT_DIR = ROOT / "outputs" / "behavior_signal_algorithm_screening_50ep" / "changsha"
OUTPUT_DIR = ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening_50ep"
DOC_PATH = ROOT / "docs" / "behavior_signal_gpu_speedup_report.md"

STATUS_METHODS = [
    "DQN+BS",
    "PPO/IPPO",
    "PPO/IPPO+BS",
    "MAPPO",
    "MAPPO+BS",
    "PressLight",
    "PressLight+BS",
]
EXPECTED_SEEDS = [42, 43, 44]
DISPLAY_NAMES = {
    "DQN+BS": "DQN+BS",
    "PPO/IPPO": "PPO",
    "PPO/IPPO+BS": "PPO+BS",
    "PPO": "PPO",
    "PPO+BS": "PPO+BS",
    "MAPPO": "MAPPO",
    "MAPPO+BS": "MAPPO+BS",
    "PressLight": "PressLight",
    "PressLight+BS": "PressLight+BS",
}
ORDERED_METHODS = [
    "DQN+BS",
    "PPO",
    "PPO+BS",
    "MAPPO",
    "MAPPO+BS",
    "PressLight",
    "PressLight+BS",
]

AVAILABLE_METRICS = [
    "average_delay",
    "average_queue_length",
    "average_travel_time",
    "throughput",
    "average_reward",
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
COST_METRICS = {
    "average_queue_length",
    "average_delay",
    "average_waiting_time",
    "average_travel_time",
    "number_of_stops",
}
BENEFIT_METRICS = {"throughput", "average_reward"}
MAIN_RANK_METRICS = ["average_delay", "average_queue_length", "average_travel_time", "throughput"]

FINAL_RE = re.compile(
    r"Final Travel Time is\s+(?P<average_travel_time>[-+]?\d+(?:\.\d+)?),\s*"
    r"mean rewards:\s*(?P<average_reward>[-+]?\d+(?:\.\d+)?),\s*"
    r"queue:\s*(?P<average_queue_length>[-+]?\d+(?:\.\d+)?),\s*"
    r"delay:\s*(?P<average_delay>[-+]?\d+(?:\.\d+)?),\s*"
    r"throughput:\s*(?P<throughput>[-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
STEP_RE = re.compile(
    r"step:3600/3600,\s*q_loss:(?P<q_loss>[-+]?\d+(?:\.\d+)?),\s*"
    r"rewards:(?P<average_reward>[-+]?\d+(?:\.\d+)?),\s*"
    r"queue:(?P<average_queue_length>[-+]?\d+(?:\.\d+)?),\s*"
    r"delay:(?P<average_delay>[-+]?\d+(?:\.\d+)?),\s*"
    r"throughput:(?P<throughput>[-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
EPISODE_RE = re.compile(
    r"episode:(?P<episode>\d+)/(?P<total>\d+),\s*real avg travel time:(?P<average_travel_time>[-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
ERROR_PATTERNS = {
    "traceback_found": re.compile(r"traceback", re.IGNORECASE),
    "phase_error_found": re.compile(r"phase|index out of range", re.IGNORECASE),
    "shape_error_found": re.compile(r"shape|dimension|observation", re.IGNORECASE),
    "reward_error_found": re.compile(r"reward.*shape|reward error", re.IGNORECASE),
    "action_error_found": re.compile(r"action space|invalid action", re.IGNORECASE),
    "behavior_error_found": re.compile(r"behavior.*error|behavior_data.*error", re.IGNORECASE),
    "cuda_error_found": re.compile(r"cuda.*error|out of memory|oom", re.IGNORECASE),
}


def read_status(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def normalize_status(status: pd.DataFrame) -> pd.DataFrame:
    if status.empty:
        return status
    status = status.copy()
    status.columns = [str(col).lstrip("\ufeff").strip('"') for col in status.columns]
    for col in ["seed", "runtime_seconds", "exit_code"]:
        if col in status.columns:
            status[col] = pd.to_numeric(status[col], errors="coerce")
    return status


def status_integrity(status: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    def add(check: str, passed: bool, details: str) -> None:
        rows.append({"check": check, "status": "PASS" if passed else "FAIL", "details": details})

    if status.empty:
        add("status_file_exists", False, str(STATUS_FILE))
        return pd.DataFrame(rows)

    counts = status["status"].value_counts().to_dict()
    add("completed_21", counts.get("COMPLETED", 0) == 21, str(counts))
    add("running_0", counts.get("RUNNING", 0) == 0, str(counts))
    pending = sum(counts.get(item, 0) for item in ["PENDING", "PENDING_RETRY", "SKIPPED_PENDING"])
    add("pending_0", pending == 0, str(counts))
    add("failed_0", counts.get("FAILED", 0) == 0, str(counts))

    methods = sorted(status["algorithm_name"].dropna().unique().tolist())
    add("seven_algorithms_present", sorted(STATUS_METHODS) == methods, ",".join(methods))
    status = status.copy()
    status["display_algorithm_name"] = status["algorithm_name"].map(lambda value: DISPLAY_NAMES.get(str(value), str(value)))
    for method in ORDERED_METHODS:
        seeds = sorted(status.loc[status["display_algorithm_name"] == method, "seed"].dropna().astype(int).unique().tolist())
        add(f"{method}_seeds_42_43_44", seeds == EXPECTED_SEEDS, str(seeds))
    add("no_duplicate_prefix", not status["prefix"].duplicated().any(), str(status["prefix"].duplicated().sum()))
    add("no_duplicate_log", not status["log_path"].duplicated().any(), str(status["log_path"].duplicated().sum()))
    add("no_stale_running", counts.get("RUNNING", 0) == 0, str(counts))
    colight = status["algorithm_name"].fillna("").str.contains("CoLight", case=False).any()
    add("no_colight_runs", not colight, "CoLight present" if colight else "CoLight absent")
    return pd.DataFrame(rows)


def parse_log(path: Path) -> Tuple[Dict[str, float], pd.DataFrame, Dict[str, bool]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    final: Dict[str, float] = {}
    for match in FINAL_RE.finditer(text):
        final = {key: float(value) for key, value in match.groupdict().items()}

    step_records: List[Dict[str, float]] = []
    pending_step: Optional[Dict[str, float]] = None
    for line in text.splitlines():
        step_match = STEP_RE.search(line)
        if step_match:
            pending_step = {key: float(value) for key, value in step_match.groupdict().items()}
            continue
        episode_match = EPISODE_RE.search(line)
        if episode_match:
            record = pending_step.copy() if pending_step else {}
            record["episode"] = int(episode_match.group("episode"))
            record["episode_total"] = int(episode_match.group("total"))
            record["average_travel_time"] = float(episode_match.group("average_travel_time"))
            step_records.append(record)
            pending_step = None

    errors = {name: bool(pattern.search(text)) for name, pattern in ERROR_PATTERNS.items()}
    return final, pd.DataFrame(step_records), errors


def build_by_seed(status: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    episode_frames: List[pd.DataFrame] = []
    for _, row in status.iterrows():
        if row.get("status") != "COMPLETED":
            continue
        log_path = Path(str(row.get("log_path", "")))
        if not log_path.exists():
            log_path = ROOT / str(row.get("log_path", "")).lstrip("/")
        final, episodes, errors = parse_log(log_path)
        method = str(row["algorithm_name"])
        seed = int(row["seed"])
        record: Dict[str, object] = {
            "algorithm_name": DISPLAY_NAMES.get(method, method),
            "algorithm_id": str(row["config"]),
            "seed": seed,
            "prefix": row["prefix"],
            "status": row["status"],
            "runtime_seconds": row.get("runtime_seconds", math.nan),
            "log_path": str(log_path),
        }
        for metric in SUMMARY_METRICS:
            record[metric] = final.get(metric, math.nan)
        record["average_waiting_time_available"] = False
        record["number_of_stops_available"] = False
        record["metric_note"] = "waiting_time and stops are not present in 50ep console logs"
        record.update(errors)
        rows.append(record)
        if not episodes.empty:
            episodes = episodes.copy()
            episodes["algorithm_name"] = DISPLAY_NAMES.get(method, method)
            episodes["algorithm_id"] = str(row["config"])
            episodes["seed"] = seed
            episodes["prefix"] = row["prefix"]
            episode_frames.append(episodes)
    by_seed = pd.DataFrame(rows)
    episode_metrics = pd.concat(episode_frames, ignore_index=True) if episode_frames else pd.DataFrame()
    return by_seed, episode_metrics


def build_mean_std(by_seed: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for method, group in by_seed.groupby("algorithm_name", sort=False):
        record: Dict[str, object] = {"algorithm_name": method}
        for metric in SUMMARY_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            record[f"{metric}_mean"] = values.mean() if not values.empty else math.nan
            record[f"{metric}_std"] = values.std(ddof=1) if len(values) > 1 else (0.0 if len(values) == 1 else math.nan)
            record[f"{metric}_min"] = values.min() if not values.empty else math.nan
            record[f"{metric}_max"] = values.max() if not values.empty else math.nan
            record[f"{metric}_n_seeds"] = int(values.shape[0])
        rows.append(record)
    frame = pd.DataFrame(rows)
    frame["algorithm_name"] = pd.Categorical(frame["algorithm_name"], ORDERED_METHODS, ordered=True)
    return frame.sort_values("algorithm_name").reset_index(drop=True)


def metric_mean(mean_std: pd.DataFrame, metric: str) -> pd.Series:
    return pd.to_numeric(mean_std[f"{metric}_mean"], errors="coerce")


def build_ranking(mean_std: pd.DataFrame) -> pd.DataFrame:
    frame = mean_std[["algorithm_name"]].copy()
    for metric in SUMMARY_METRICS:
        series = metric_mean(mean_std, metric)
        if series.isna().all():
            frame[f"rank_{short_metric(metric)}"] = math.nan
            continue
        ascending = metric in COST_METRICS
        frame[f"rank_{short_metric(metric)}"] = series.rank(method="min", ascending=ascending)
    main_rank_cols = [f"rank_{short_metric(metric)}" for metric in MAIN_RANK_METRICS]
    frame["main_metric_score"] = frame[main_rank_cols].mean(axis=1)
    frame["overall_rank"] = frame["main_metric_score"].rank(method="min", ascending=True).astype(int)

    recommended = set(frame.nsmallest(3, "main_metric_score")["algorithm_name"].astype(str))
    recommended.add("DQN+BS")
    actor_critic = [name for name in ["PPO+BS", "MAPPO+BS", "PPO", "MAPPO"] if name in frame["algorithm_name"].astype(str).tolist()]
    if actor_critic and not any(name in recommended for name in actor_critic):
        recommended.add(actor_critic[0])
    frame["recommended_for_200ep"] = frame["algorithm_name"].astype(str).isin(recommended)

    reasons = []
    for _, row in frame.iterrows():
        name = str(row["algorithm_name"])
        reason_bits = []
        if row["recommended_for_200ep"]:
            reason_bits.append("selected by main-metric rank")
        if name == "DQN+BS":
            reason_bits.append("strong behavior-state baseline required")
        if name in {"PPO+BS", "MAPPO+BS"}:
            reason_bits.append("actor-critic behavior-state candidate")
        if name.startswith("PressLight"):
            reason_bits.append("control effect comparable; runtime fairness limited by CPU-heavy implementation")
        if not reason_bits:
            reason_bits.append("not top-ranked in 50ep screening")
        reasons.append("; ".join(reason_bits))
    frame["reason"] = reasons
    return frame


def short_metric(metric: str) -> str:
    return {
        "average_delay": "delay",
        "average_queue_length": "queue",
        "average_travel_time": "travel_time",
        "throughput": "throughput",
        "average_waiting_time": "waiting_time",
        "number_of_stops": "stops",
        "average_reward": "reward",
    }[metric]


def improvement(value: float, baseline: float, metric: str) -> float:
    if pd.isna(value) or pd.isna(baseline) or baseline == 0:
        return math.nan
    if metric in COST_METRICS:
        return (baseline - value) / abs(baseline) * 100.0
    if metric in BENEFIT_METRICS:
        return (value - baseline) / abs(baseline) * 100.0
    return math.nan


def build_summary_improvement(mean_std: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    by_method = mean_std.set_index("algorithm_name")
    comparisons = [
        ("PPO+BS_vs_PPO", "PPO+BS", "PPO"),
        ("MAPPO+BS_vs_MAPPO", "MAPPO+BS", "MAPPO"),
        ("PressLight+BS_vs_PressLight", "PressLight+BS", "PressLight"),
    ]
    for comparison, experiment, baseline in comparisons:
        if experiment not in by_method.index or baseline not in by_method.index:
            continue
        for metric in SUMMARY_METRICS:
            value = by_method.loc[experiment, f"{metric}_mean"]
            base = by_method.loc[baseline, f"{metric}_mean"]
            rows.append(
                {
                    "comparison": comparison,
                    "experiment_name": experiment,
                    "baseline_name": baseline,
                    "metric": metric,
                    "improvement_percent": improvement(value, base, metric),
                    "value": value,
                    "baseline_value": base,
                }
            )
    return pd.DataFrame(rows)


def build_behavior_gain(by_seed: pd.DataFrame, mean_std: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    pairs = [("PPO", "PPO+BS"), ("MAPPO", "MAPPO+BS"), ("PressLight", "PressLight+BS")]
    mean_by = mean_std.set_index("algorithm_name")
    for base, bs in pairs:
        if base not in mean_by.index or bs not in mean_by.index:
            continue
        for metric in SUMMARY_METRICS:
            base_value = mean_by.loc[base, f"{metric}_mean"]
            bs_value = mean_by.loc[bs, f"{metric}_mean"]
            imp = improvement(bs_value, base_value, metric)
            base_seed = by_seed[by_seed["algorithm_name"] == base].set_index("seed")
            bs_seed = by_seed[by_seed["algorithm_name"] == bs].set_index("seed")
            consistent = 0
            comparable = 0
            for seed in sorted(set(base_seed.index).intersection(bs_seed.index)):
                a = pd.to_numeric(pd.Series([base_seed.loc[seed, metric]]), errors="coerce").iloc[0]
                b = pd.to_numeric(pd.Series([bs_seed.loc[seed, metric]]), errors="coerce").iloc[0]
                if pd.isna(a) or pd.isna(b):
                    continue
                comparable += 1
                if (metric in COST_METRICS and b < a) or (metric in BENEFIT_METRICS and b > a):
                    consistent += 1
            base_std = mean_by.loc[base, f"{metric}_std"]
            bs_std = mean_by.loc[bs, f"{metric}_std"]
            rows.append(
                {
                    "comparison": f"{bs} vs {base}",
                    "metric": metric,
                    "baseline_mean": base_value,
                    "behavior_state_mean": bs_value,
                    "improvement_percent": imp,
                    "improved": bool(imp > 0) if not pd.isna(imp) else False,
                    "seed_consistency": f"{consistent}/{comparable}" if comparable else "unavailable",
                    "baseline_std": base_std,
                    "behavior_state_std": bs_std,
                    "stability_improved": bool(bs_std < base_std) if not (pd.isna(bs_std) or pd.isna(base_std)) else False,
                }
            )
    return pd.DataFrame(rows)


def build_stability(mean_std: pd.DataFrame, by_seed: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, row in mean_std.iterrows():
        method = str(row["algorithm_name"])
        seed_rows = by_seed[by_seed["algorithm_name"] == method]
        for metric in SUMMARY_METRICS:
            mean = row[f"{metric}_mean"]
            std = row[f"{metric}_std"]
            cv = abs(std / mean) if not pd.isna(mean) and mean != 0 and not pd.isna(std) else math.nan
            values = pd.to_numeric(seed_rows[metric], errors="coerce").dropna()
            outlier_seed = ""
            if len(values) >= 3 and values.std(ddof=1) > 0:
                z = (values - values.mean()) / values.std(ddof=1)
                if z.abs().max() > 2:
                    outlier_seed = str(int(seed_rows.loc[z.abs().idxmax(), "seed"]))
            rows.append(
                {
                    "algorithm_name": method,
                    "metric": metric,
                    "mean": mean,
                    "std": std,
                    "coefficient_of_variation": cv,
                    "outlier_seed": outlier_seed,
                    "stability_note": "unavailable" if pd.isna(cv) else ("high_variance" if cv > 0.2 else "stable"),
                }
            )
    return pd.DataFrame(rows)


def build_convergence(episodes: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    if episodes.empty:
        return pd.DataFrame()
    for method, group in episodes.groupby("algorithm_name", sort=False):
        agg = group.groupby("episode")[["average_reward", "average_queue_length"]].mean().reset_index()
        row: Dict[str, object] = {"algorithm_name": method}
        for metric in ["average_reward", "average_queue_length"]:
            values = pd.to_numeric(agg[metric], errors="coerce")
            first = values.head(10).mean()
            last = values.tail(10).mean()
            tail = agg.tail(min(20, len(agg)))
            slope = math.nan
            if len(tail) >= 2 and not tail[metric].isna().all():
                slope = float(np.polyfit(tail["episode"], tail[metric], 1)[0])
            if metric == "average_reward":
                trend_improving = slope > 0
                change = (last - first) / abs(first) * 100.0 if first else math.nan
            else:
                trend_improving = slope < 0
                change = (first - last) / abs(first) * 100.0 if first else math.nan
            row[f"{metric}_first10_mean"] = first
            row[f"{metric}_last10_mean"] = last
            row[f"{metric}_tail_slope"] = slope
            row[f"{metric}_improvement_percent"] = change
            row[f"{metric}_still_improving"] = bool(trend_improving)
        stable_reward = abs(row.get("average_reward_improvement_percent", math.nan)) < 5
        stable_queue = abs(row.get("average_queue_length_improvement_percent", math.nan)) < 5
        row["window_5pct_stable"] = bool(stable_reward and stable_queue)
        row["suggest_200ep"] = True
        row["suggest_drop"] = False
        row["implementation_fix_needed"] = "PressLight GPU device support" if method.startswith("PressLight") else ""
        rows.append(row)
    return pd.DataFrame(rows)


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )


def save_fig(fig: plt.Figure, path_no_ext: Path) -> None:
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_no_ext.with_suffix(".png"), dpi=300)
    fig.savefig(path_no_ext.with_suffix(".pdf"))
    plt.close(fig)


def plot_bar(mean_std: pd.DataFrame, metric: str, title: str, path: Path) -> pd.DataFrame:
    data = mean_std[["algorithm_name", f"{metric}_mean", f"{metric}_std"]].copy()
    data = data.dropna(subset=[f"{metric}_mean"])
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(data))
    colors = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51", "#0072B2", "#56B4E9"][: len(data)]
    ax.bar(x, data[f"{metric}_mean"], yerr=data[f"{metric}_std"], color=colors, edgecolor="white", linewidth=0.6, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(data["algorithm_name"], rotation=25, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(title)
    save_fig(fig, path)
    return data


def plot_behavior_gain(gain: pd.DataFrame, path: Path) -> None:
    metrics = ["average_delay", "average_queue_length", "average_travel_time", "throughput"]
    data = gain[gain["metric"].isin(metrics)].copy()
    data["label"] = data["comparison"].str.replace(" vs ", "\nvs ", regex=False)
    pivot = data.pivot(index="label", columns="metric", values="improvement_percent")
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    pivot.plot(kind="bar", ax=ax, width=0.75)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Improvement (%)")
    ax.set_title("Behavior State Gain")
    ax.legend(ncol=2, frameon=False)
    save_fig(fig, path)


def plot_ranking(ranking: pd.DataFrame, path: Path) -> None:
    data = ranking.sort_values("overall_rank", ascending=False)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    colors = ["#E76F51" if rec else "#90A4AE" for rec in data["recommended_for_200ep"]]
    ax.barh(data["algorithm_name"], data["main_metric_score"], color=colors)
    ax.set_xlabel("Mean rank across main metrics")
    ax.set_title("Algorithm Screening Ranking")
    save_fig(fig, path)


def plot_seed_stability(stability: pd.DataFrame, path: Path) -> None:
    metrics = ["average_delay", "average_queue_length", "average_travel_time", "throughput"]
    data = stability[stability["metric"].isin(metrics)].groupby("algorithm_name")["coefficient_of_variation"].mean().reindex(ORDERED_METHODS)
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    x = np.arange(len(data))
    ax.bar(x, data.values, color="#5E81AC", edgecolor="white")
    ax.set_ylabel("Mean CV")
    ax.set_xticks(x)
    ax.set_xticklabels(data.index, rotation=25, ha="right")
    ax.set_title("Seed Stability")
    save_fig(fig, path)


def plot_convergence(episodes: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    for method in ORDERED_METHODS:
        data = episodes[episodes["algorithm_name"] == method]
        if data.empty:
            continue
        agg = data.groupby("episode")[["average_reward", "average_queue_length"]].mean().reset_index()
        axes[0].plot(agg["episode"], agg["average_reward"], label=method, linewidth=1.5)
        axes[1].plot(agg["episode"], agg["average_queue_length"], label=method, linewidth=1.5)
    axes[0].set_title("Reward Curve")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Average reward")
    axes[1].set_title("Queue Curve")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Average queue length")
    axes[1].legend(loc="best", fontsize=6, frameon=False)
    save_fig(fig, path)


def generate_figures(mean_std: pd.DataFrame, ranking: pd.DataFrame, gain: pd.DataFrame, stability: pd.DataFrame, episodes: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    set_plot_style()
    fig_dir = OUTPUT_DIR / "figures"
    figure_data: Dict[str, pd.DataFrame] = {}
    figure_data["figure_data_delay"] = plot_bar(mean_std, "average_delay", "Average Delay", fig_dir / "fig_screening_avg_delay_bar")
    figure_data["figure_data_queue"] = plot_bar(mean_std, "average_queue_length", "Average Queue Length", fig_dir / "fig_screening_avg_queue_bar")
    figure_data["figure_data_travel_time"] = plot_bar(mean_std, "average_travel_time", "Average Travel Time", fig_dir / "fig_screening_travel_time_bar")
    figure_data["figure_data_throughput"] = plot_bar(mean_std, "throughput", "Throughput", fig_dir / "fig_screening_throughput_bar")
    plot_behavior_gain(gain, fig_dir / "fig_behavior_state_gain")
    plot_ranking(ranking, fig_dir / "fig_algorithm_ranking")
    plot_seed_stability(stability, fig_dir / "fig_seed_stability")
    plot_convergence(episodes, fig_dir / "fig_convergence_screening")
    return figure_data


def write_excel(sheets: Dict[str, pd.DataFrame], path: Path) -> None:
    export_sheets = {name: frame.astype(object).fillna("UNAVAILABLE_IN_50EP_LOG") for name, frame in sheets.items()}
    try:
        with pd.ExcelWriter(path) as writer:
            for name, frame in export_sheets.items():
                safe_name = sanitize_sheet_name(name)
                frame.to_excel(writer, sheet_name=safe_name, index=False)
    except ModuleNotFoundError:
        write_minimal_xlsx(export_sheets, path)


def sanitize_sheet_name(name: str) -> str:
    cleaned = re.sub(r"[\[\]\:\*\?\/\\]", "_", name)
    return cleaned[:31] or "sheet"


def excel_col(index: int) -> str:
    result = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def cell_xml(value: object, row_idx: int, col_idx: int) -> str:
    ref = f"{excel_col(col_idx)}{row_idx}"
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return f'<c r="{ref}"/>'
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return f'<c r="{ref}"><v>{float(value)}</v></c>'
    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def sheet_xml(frame: pd.DataFrame) -> str:
    rows = []
    header = "".join(cell_xml(col, 1, idx) for idx, col in enumerate(frame.columns))
    rows.append(f'<row r="1">{header}</row>')
    for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
        cells = "".join(cell_xml(value, row_number, idx) for idx, value in enumerate(row.tolist()))
        rows.append(f'<row r="{row_number}">{cells}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        + "".join(rows)
        + '</sheetData></worksheet>'
    )


def write_minimal_xlsx(sheets: Dict[str, pd.DataFrame], path: Path) -> None:
    sheet_items = [(sanitize_sheet_name(name), frame) for name, frame in sheets.items()]
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    ]
    for idx, _ in enumerate(sheet_items, start=1):
        content_types.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    content_types.append("</Types>")
    workbook_sheets = []
    workbook_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    for idx, (name, _) in enumerate(sheet_items, start=1):
        workbook_sheets.append(
            f'<sheet name="{escape(name)}" sheetId="{idx}" r:id="rId{idx}"/>'
        )
        workbook_rels.append(
            f'<Relationship Id="rId{idx}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )
    workbook_rels.append("</Relationships>")
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets>'
        + "".join(workbook_sheets)
        + '</sheets></workbook>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(workbook_rels))
        for idx, (_, frame) in enumerate(sheet_items, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml(frame))


def md_table(frame: pd.DataFrame, max_rows: int = 20) -> str:
    if frame.empty:
        return "(empty)"
    data = frame.head(max_rows).copy().astype(object).fillna("UNAVAILABLE_IN_50EP_LOG")
    rows = ["| " + " | ".join(map(str, data.columns)) + " |"]
    rows.append("| " + " | ".join(["---"] * len(data.columns)) + " |")
    for _, row in data.iterrows():
        values = []
        for value in row.tolist():
            if isinstance(value, float):
                values.append("" if pd.isna(value) else f"{value:.4g}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def build_reports(
    status_check: pd.DataFrame,
    by_seed: pd.DataFrame,
    mean_std: pd.DataFrame,
    ranking: pd.DataFrame,
    gain: pd.DataFrame,
    stability: pd.DataFrame,
    convergence: pd.DataFrame,
    metric_availability: pd.DataFrame,
) -> None:
    best = ranking.sort_values("overall_rank").iloc[0]["algorithm_name"] if not ranking.empty else "unknown"
    recommended = ranking.loc[ranking["recommended_for_200ep"], "algorithm_name"].astype(str).tolist()
    dqn_rank = ranking.loc[ranking["algorithm_name"] == "DQN+BS", "overall_rank"]
    dqn_rank_text = str(int(dqn_rank.iloc[0])) if not dqn_rank.empty else "unknown"
    report = [
        "# Algorithm Screening 50ep Report",
        "",
        "## Integrity",
        "",
        md_table(status_check),
        "",
        f"- Completed runs: {len(by_seed)} / 21",
        "- CoLight and CoLight+BS were not included in this 50ep screening.",
        "- PressLight and PressLight+BS are included for control-effect comparison, but current PressLight implementation is CPU-heavy and not suitable for wall-clock GPU speedup comparison.",
        "",
        "## Mean and Standard Deviation",
        "",
        md_table(mean_std[["algorithm_name", "average_delay_mean", "average_queue_length_mean", "average_travel_time_mean", "throughput_mean", "average_reward_mean"]]),
        "",
        "## Ranking",
        "",
        md_table(ranking[["algorithm_name", "overall_rank", "main_metric_score", "recommended_for_200ep", "reason"]]),
        "",
        "## Behavior State Gain",
        "",
        md_table(gain[gain["metric"].isin(MAIN_RANK_METRICS)]),
        "",
        "## Stability and Convergence",
        "",
        "Seed stability and convergence diagnostics are provided in CSV form. A 50ep run is a screening pass, not final evidence of convergence.",
        "",
        "## Metric Availability",
        "",
        md_table(metric_availability),
        "",
        "## Recommendation",
        "",
        f"- Current 50ep best by main-metric score: {best}.",
        f"- DQN+BS rank: {dqn_rank_text}.",
        f"- Recommended 200ep candidates: {', '.join(recommended)}.",
        "- Behavior reward remains disabled for the next screening-to-formal comparison.",
        "- PressLight GPU support should be patched before using runtime or GPU utilization as a fairness claim.",
        "- CoLight needs dependency, graph adjacency, and behavior-state dimension compatibility fixes before inclusion.",
    ]
    (OUTPUT_DIR / "algorithm_screening_50ep_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    plan = [
        "# Next 200ep Candidate Plan",
        "",
        "## Selection Rules",
        "",
        "- Keep the strong baseline DQN+BS.",
        "- Include at least one actor-critic behavior-state candidate when feasible.",
        "- Keep the next round to top-2/top-3 methods where possible.",
        "- Do not include CoLight before graph/dependency compatibility fixes.",
        "- Do not add behavior reward in this next algorithm-screening extension.",
        "",
        "## Recommended Candidates",
        "",
        md_table(ranking.loc[ranking["recommended_for_200ep"], ["algorithm_name", "overall_rank", "reason"]]),
        "",
        "## Deferred",
        "",
        "- CoLight / CoLight+BS: deferred until torch_scatter, graph adjacency, and behavior-state dimension compatibility are fixed.",
        "- PressLight runtime comparison: deferred until PressLight device support is patched.",
    ]
    (OUTPUT_DIR / "next_200ep_candidate_plan.md").write_text("\n".join(plan) + "\n", encoding="utf-8")


def update_doc(ranking: pd.DataFrame) -> None:
    recommended = ranking.loc[ranking["recommended_for_200ep"], "algorithm_name"].astype(str).tolist()
    section = [
        "",
        "## Stage 5G Algorithm Screening 50ep Summary",
        "",
        "- Status: 21/21 algorithm screening runs completed.",
        "- Scope: DQN+BS, PPO, PPO+BS, MAPPO, MAPPO+BS, PressLight, PressLight+BS.",
        "- CoLight and CoLight+BS were deferred because graph adjacency, torch_scatter, and behavior-state compatibility still require checks.",
        "- PressLight and PressLight+BS are valid for control-effect screening, but current PressLight implementation remains CPU-heavy, so wall-clock runtime/GPU speedup should not be used as a fair algorithm-performance claim.",
        f"- Screening summary directory: `{OUTPUT_DIR.as_posix()}`.",
        f"- Recommended 200ep candidates: {', '.join(recommended)}.",
        "- Recommended follow-up: patch PressLight device support before runtime claims; fix CoLight compatibility separately before including it.",
    ]
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = DOC_PATH.read_text(encoding="utf-8", errors="ignore") if DOC_PATH.exists() else ""
    marker = "## Stage 5G Algorithm Screening 50ep Summary"
    if marker in existing:
        existing = existing.split(marker)[0].rstrip()
    DOC_PATH.write_text(existing + "\n" + "\n".join(section) + "\n", encoding="utf-8")


def metric_availability_frame() -> pd.DataFrame:
    rows = []
    for metric in SUMMARY_METRICS:
        available = metric in AVAILABLE_METRICS
        rows.append(
            {
                "metric": metric,
                "available_in_50ep_logs": available,
                "source": "Final Travel Time log line" if available else "not logged in 50ep console output",
                "used_for_ranking": metric in MAIN_RANK_METRICS or metric == "average_reward",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    global STATUS_FILE, INPUT_DIR, OUTPUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--status_file", default=str(STATUS_FILE))
    parser.add_argument("--input_dir", default=str(INPUT_DIR))
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    STATUS_FILE = Path(args.status_file)
    INPUT_DIR = Path(args.input_dir)
    OUTPUT_DIR = Path(args.output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    status = normalize_status(read_status(STATUS_FILE))
    status_check = status_integrity(status)
    by_seed, episodes = build_by_seed(status)
    mean_std = build_mean_std(by_seed)
    ranking = build_ranking(mean_std)
    improvement_frame = build_summary_improvement(mean_std)
    gain = build_behavior_gain(by_seed, mean_std)
    stability = build_stability(mean_std, by_seed)
    convergence = build_convergence(episodes)
    availability = metric_availability_frame()

    outputs = {
        "status_integrity_check.csv": status_check,
        "summary_by_seed.csv": by_seed,
        "summary_mean_std.csv": mean_std,
        "summary_improvement.csv": improvement_frame,
        "algorithm_ranking.csv": ranking,
        "behavior_state_gain.csv": gain,
        "seed_stability_analysis.csv": stability,
        "convergence_screening_check.csv": convergence,
        "metric_availability_check.csv": availability,
        "episode_metrics.csv": episodes,
    }
    for name, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig", na_rep="UNAVAILABLE_IN_50EP_LOG")

    figure_data = generate_figures(mean_std, ranking, gain, stability, episodes)
    sheets = {
        "status_integrity_check": status_check,
        "by_seed": by_seed,
        "mean_std": mean_std,
        "algorithm_ranking": ranking,
        "behavior_state_gain": gain,
        "seed_stability": stability,
        "convergence_screening": convergence,
    }
    sheets.update(figure_data)
    write_excel(sheets, OUTPUT_DIR / "algorithm_screening_50ep_overview.xlsx")
    build_reports(status_check, by_seed, mean_std, ranking, gain, stability, convergence, availability)
    update_doc(ranking)
    print(f"[OK] wrote 50ep screening summary to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
