"""Summarize Stage 7G-B demand sensitivity 200ep results.

The script is read-only with respect to training artifacts. It validates the
27 newly completed demand-sensitivity runs, reuses the existing demand=1.0
Stage 7E 200ep runs for PPO, DBH-DRL(PPO), and BG-PPO, parses final test
metrics from logs, and writes cautious CSV/Markdown/figure outputs.

It does not launch training and does not modify algorithm, action, reward, or
route logic.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs/behavior_signal_summary/7g_demand_sensitivity_200ep"
FIG_DIR = SUMMARY_DIR / "figures"
STATUS_FILE = SUMMARY_DIR / "7g_demand_sensitivity_200ep_run_status.csv"
REUSE_AUDIT = SUMMARY_DIR / "7g_b_demand_1p0_reuse_audit.md"
BG_BY_SEED = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/summary_by_seed.csv"

METHOD_ORDER = ["PPO", "DBH-DRL(PPO)", "BG-PPO"]
DEMAND_ORDER = [0.8, 1.0, 1.2, 1.4]
MAIN_METRICS = ["travel_time", "queue", "delay", "throughput"]
LOWER_IS_BETTER = {
    "travel_time": True,
    "queue": True,
    "delay": True,
    "throughput": False,
}
METRIC_LABELS = {
    "travel_time": "Travel time",
    "queue": "Queue length",
    "delay": "Delay",
    "throughput": "Throughput",
}
METHOD_REUSE_MAP = {
    "PPO": "PPO",
    "PPO+Concat-BS": "DBH-DRL(PPO)",
    "PPO+Gate": "BG-PPO",
}

FINAL_RE = re.compile(
    r"Final Travel Time is\s*(?P<travel_time>[-+0-9.eE]+),\s*"
    r"mean rewards:\s*(?P<reward>[-+0-9.eE]+),\s*"
    r"queue:\s*(?P<queue>[-+0-9.eE]+),\s*"
    r"delay:\s*(?P<delay>[-+0-9.eE]+),\s*"
    r"throughput:\s*(?P<throughput>[-+0-9.eE]+)",
    re.IGNORECASE,
)
EPISODE_200_RE = re.compile(r"episode:200/200", re.IGNORECASE)
ERROR_PATTERNS = {
    "killed": re.compile(r"\bkilled\b", re.IGNORECASE),
    "typeerror": re.compile(r"typeerror", re.IGNORECASE),
    "cuda_oom": re.compile(r"cuda.*error|out of memory|oom", re.IGNORECASE),
    "traceback": re.compile(r"traceback", re.IGNORECASE),
    "phase_error": re.compile(r"phase index|phase.*error|index out of range", re.IGNORECASE),
    "observation_shape_error": re.compile(
        r"observation shape|shape mismatch|dimension mismatch", re.IGNORECASE
    ),
    "action_space_error": re.compile(r"action space|invalid action", re.IGNORECASE),
    "reward_shape_error": re.compile(r"reward shape|reward.*error", re.IGNORECASE),
    "behavior_data_error": re.compile(r"behavior_data.*error|behavior.*exception", re.IGNORECASE),
}


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def rel(path: Path | str) -> str:
    p = Path(path)
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def as_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def mean(values: Iterable[object]) -> float:
    xs = [as_float(v) for v in values]
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.mean(xs)) if xs else math.nan


def std(values: Iterable[object]) -> float:
    xs = [as_float(v) for v in values]
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def pct_improvement(method_value: float, baseline_value: float, metric: str) -> float:
    if math.isnan(method_value) or math.isnan(baseline_value) or baseline_value == 0:
        return math.nan
    if LOWER_IS_BETTER[metric]:
        return (baseline_value - method_value) / abs(baseline_value) * 100.0
    return (method_value - baseline_value) / abs(baseline_value) * 100.0


def markdown_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_No rows._"
    display = df.head(max_rows).copy()
    for col in display.columns:
        display[col] = display[col].map(lambda v: "" if pd.isna(v) else str(v))
    headers = [str(c) for c in display.columns]
    values = display.values.tolist()
    widths = [
        max(len(headers[i]), *(len(str(row[i])) for row in values))
        for i in range(len(headers))
    ]
    out = [
        "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    out.extend(
        "| " + " | ".join(str(row[i]).ljust(widths[i]) for i in range(len(headers))) + " |"
        for row in values
    )
    if len(df) > max_rows:
        out.append(f"\n_Showing first {max_rows} of {len(df)} rows._")
    return "\n".join(out)


def parse_final_log(log_path: Path) -> tuple[dict[str, float], dict[str, object]]:
    text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""
    matches = list(FINAL_RE.finditer(text))
    metrics = {metric: math.nan for metric in MAIN_METRICS}
    metrics["reward_if_available"] = math.nan
    if matches:
        last = matches[-1].groupdict()
        metrics = {
            "travel_time": float(last["travel_time"]),
            "queue": float(last["queue"]),
            "delay": float(last["delay"]),
            "throughput": float(last["throughput"]),
            "reward_if_available": float(last["reward"]),
        }
    flags = {name: bool(pattern.search(text)) for name, pattern in ERROR_PATTERNS.items()}
    flags["episode_200_seen"] = bool(EPISODE_200_RE.search(text))
    flags["final_test_seen"] = bool(matches)
    flags["only_signal_control_seen"] = "only_signal_control=True" in text
    flags["disable_route_guidance_seen"] = "disable_route_guidance=True" in text
    flags["device_cuda_seen"] = "device=cuda" in text
    return metrics, flags


def load_new_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    status = pd.read_csv(STATUS_FILE, dtype=str, encoding="utf-8-sig").fillna("")
    status["demand_scale"] = pd.to_numeric(status["demand_scale"], errors="coerce")
    status["seed"] = pd.to_numeric(status["seed"], errors="coerce").astype("Int64")
    rows: list[dict[str, object]] = []
    integrity_rows: list[dict[str, object]] = []
    for _, row in status.iterrows():
        log_path = ROOT / str(row["log_path"])
        metrics, flags = parse_final_log(log_path)
        error_found = any(bool(flags[name]) for name in ERROR_PATTERNS)
        integrity_rows.append(
            {
                "source": "NEW_7G_B_200EP",
                "run_name": row["run_name"],
                "method": row["method"],
                "demand_scale": row["demand_scale"],
                "seed": int(row["seed"]),
                "status": row["status"],
                "log_exists": log_path.exists(),
                "episode_200_seen": flags["episode_200_seen"],
                "final_test_seen": flags["final_test_seen"],
                "error_found": error_found,
                "only_signal_control_seen": flags["only_signal_control_seen"],
                "disable_route_guidance_seen": flags["disable_route_guidance_seen"],
                "device_cuda_seen": flags["device_cuda_seen"],
                **{name: flags[name] for name in ERROR_PATTERNS},
                "log_path": rel(log_path),
            }
        )
        rows.append(
            {
                "method": row["method"],
                "engineering_method": row["method"],
                "demand_scale": row["demand_scale"],
                "seed": int(row["seed"]),
                "episodes": int(row["episodes"]),
                "steps": int(row["steps"]),
                "test_steps": int(row["test_steps"]),
                **metrics,
                "source": "NEW_7G_B_200EP",
                "status": row["status"],
                "prefix": row["prefix"],
                "log_path": rel(log_path),
                "notes": "new demand sensitivity run; final test metrics parsed from log",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(integrity_rows)


def load_reused_demand_1p0() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not BG_BY_SEED.exists():
        raise FileNotFoundError(f"Missing reused 7E summary: {BG_BY_SEED}")
    reused = pd.read_csv(BG_BY_SEED, dtype=str, encoding="utf-8-sig").fillna("")
    reused = reused[reused["method"].isin(METHOD_REUSE_MAP)].copy()
    rows: list[dict[str, object]] = []
    integrity_rows: list[dict[str, object]] = []
    for _, row in reused.iterrows():
        method = METHOD_REUSE_MAP[row["method"]]
        log_path = ROOT / str(row["log_path"])
        metrics, flags = parse_final_log(log_path)
        error_found = any(bool(flags[name]) for name in ERROR_PATTERNS)
        seed = int(float(row["seed"]))
        integrity_rows.append(
            {
                "source": "REUSED_7E_200EP",
                "run_name": row.get("prefix", ""),
                "method": method,
                "demand_scale": 1.0,
                "seed": seed,
                "status": row.get("status", ""),
                "log_exists": log_path.exists(),
                "episode_200_seen": flags["episode_200_seen"],
                "final_test_seen": flags["final_test_seen"],
                "error_found": error_found,
                "only_signal_control_seen": flags["only_signal_control_seen"],
                "disable_route_guidance_seen": flags["disable_route_guidance_seen"],
                "device_cuda_seen": flags["device_cuda_seen"],
                **{name: flags[name] for name in ERROR_PATTERNS},
                "log_path": rel(log_path),
            }
        )
        rows.append(
            {
                "method": method,
                "engineering_method": row["method"],
                "demand_scale": 1.0,
                "seed": seed,
                "episodes": 200,
                "steps": 3600,
                "test_steps": 3600,
                **metrics,
                "source": "REUSED_7E_200EP",
                "status": row.get("status", ""),
                "prefix": row.get("prefix", ""),
                "log_path": rel(log_path),
                "notes": "demand_1.0 reused from Stage 7E 200ep; final test metrics parsed from log",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(integrity_rows)


def validate_integrity(new_summary: pd.DataFrame, all_summary: pd.DataFrame, integrity: pd.DataFrame) -> tuple[bool, str]:
    issues: list[str] = []
    new_counts = new_summary["source"].value_counts().to_dict()
    if len(new_summary) != 27:
        issues.append(f"Expected 27 new runs, found {len(new_summary)}.")
    if set(pd.to_numeric(new_summary["demand_scale"]).round(1)) != {0.8, 1.2, 1.4}:
        issues.append("New runs include unexpected demand_scale values.")
    if len(all_summary) != 36:
        issues.append(f"Expected 36 total rows after reuse, found {len(all_summary)}.")
    grid = all_summary.groupby(["demand_scale", "method", "seed"]).size()
    if len(grid) != 36 or not (grid == 1).all():
        issues.append("Demand x method x seed grid is not exactly 4 x 3 x 3.")
    if set(all_summary["method"]) != set(METHOD_ORDER):
        issues.append(f"Unexpected method set: {sorted(all_summary['method'].unique())}.")
    bad = integrity[
        ~integrity["log_exists"].astype(bool)
        | ~integrity["episode_200_seen"].astype(bool)
        | ~integrity["final_test_seen"].astype(bool)
        | integrity["error_found"].astype(bool)
    ]
    if not bad.empty:
        issues.append("Integrity issues in: " + ", ".join(bad["run_name"].astype(str).tolist()))
    nan_metric = all_summary[MAIN_METRICS].apply(pd.to_numeric, errors="coerce").isna().any(axis=1)
    if nan_metric.any():
        issues.append("Missing main metrics in: " + ", ".join(all_summary.loc[nan_metric, "prefix"].astype(str).tolist()))
    lines = [
        "# 7G-B Demand Sensitivity 200ep Run Integrity Check",
        "",
        f"- New 7G-B rows: {len(new_summary)}",
        f"- New run source counts: {new_counts}",
        f"- Total rows after adding reused demand_1.0: {len(all_summary)}",
        f"- Reuse audit: `{rel(REUSE_AUDIT)}`",
        "",
        "## Status/Log Check",
        markdown_table(
            integrity[
                [
                    "source",
                    "method",
                    "demand_scale",
                    "seed",
                    "status",
                    "log_exists",
                    "episode_200_seen",
                    "final_test_seen",
                    "error_found",
                    "only_signal_control_seen",
                    "disable_route_guidance_seen",
                    "device_cuda_seen",
                ]
            ].sort_values(["demand_scale", "method", "seed"])
        ),
        "",
        "## Decision",
        "PASS" if not issues else "FAIL",
    ]
    if issues:
        lines.extend(["", "## Issues", *[f"- {issue}" for issue in issues]])
    return not issues, "\n".join(lines)


def build_mean_std(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for demand in DEMAND_ORDER:
        for method in METHOD_ORDER:
            group = summary[
                (np.isclose(pd.to_numeric(summary["demand_scale"], errors="coerce"), demand))
                & (summary["method"] == method)
            ]
            row: dict[str, object] = {
                "demand_scale": demand,
                "method": method,
                "n_seeds": int(group["seed"].nunique()),
            }
            for metric in MAIN_METRICS + ["reward_if_available"]:
                row[f"{metric}_mean"] = mean(group[metric])
                row[f"{metric}_std"] = std(group[metric])
                row[f"{metric}_min"] = float(pd.to_numeric(group[metric], errors="coerce").min())
                row[f"{metric}_max"] = float(pd.to_numeric(group[metric], errors="coerce").max())
            rows.append(row)
    mean_df = pd.DataFrame(rows)
    ranked: list[pd.DataFrame] = []
    for demand, group in mean_df.groupby("demand_scale", sort=False):
        g = group.copy()
        score = np.zeros(len(g), dtype=float)
        for metric in MAIN_METRICS:
            vals = pd.to_numeric(g[f"{metric}_mean"], errors="coerce")
            g[f"{metric}_rank"] = vals.rank(method="min", ascending=LOWER_IS_BETTER[metric])
            if vals.max() == vals.min():
                norm = pd.Series(np.ones(len(vals)), index=vals.index)
            elif LOWER_IS_BETTER[metric]:
                norm = (vals.max() - vals) / (vals.max() - vals.min())
            else:
                norm = (vals - vals.min()) / (vals.max() - vals.min())
            score += norm.fillna(0).to_numpy()
        g["main_metric_score"] = score / len(MAIN_METRICS)
        g["rank_by_main_metrics"] = g["main_metric_score"].rank(method="min", ascending=False).astype(int)
        ranked.append(g)
    return pd.concat(ranked, ignore_index=True).sort_values(["demand_scale", "rank_by_main_metrics"])


def build_improvements(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, object]] = []
    for demand in DEMAND_ORDER:
        demand_df = summary[np.isclose(pd.to_numeric(summary["demand_scale"], errors="coerce"), demand)]
        baseline = demand_df[demand_df["method"] == "PPO"].set_index("seed")
        for method in ["DBH-DRL(PPO)", "BG-PPO"]:
            method_df = demand_df[demand_df["method"] == method].set_index("seed")
            for seed in sorted(set(baseline.index) & set(method_df.index)):
                row = {
                    "demand_scale": demand,
                    "method": method,
                    "baseline": "PPO",
                    "seed": seed,
                }
                win_count = 0
                for metric in MAIN_METRICS:
                    value = pct_improvement(
                        as_float(method_df.loc[seed, metric]),
                        as_float(baseline.loc[seed, metric]),
                        metric,
                    )
                    row[f"{metric}_improvement_pct"] = value
                    if not math.isnan(value) and value > 0:
                        win_count += 1
                row["main_metric_win_count"] = win_count
                records.append(row)
    by_seed = pd.DataFrame(records)
    rows: list[dict[str, object]] = []
    for (demand, method), group in by_seed.groupby(["demand_scale", "method"], sort=False):
        row: dict[str, object] = {
            "demand_scale": demand,
            "method": method,
            "baseline": "PPO",
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in MAIN_METRICS:
            col = f"{metric}_improvement_pct"
            vals = pd.to_numeric(group[col], errors="coerce")
            row[f"{metric}_mean_improvement_pct"] = float(vals.mean())
            row[f"{metric}_std_improvement_pct"] = float(vals.std(ddof=1)) if len(vals.dropna()) > 1 else 0.0
            row[f"{metric}_seeds_improved"] = int((vals > 0).sum())
            row[f"{metric}_all_3_improved"] = int((vals > 0).sum()) == 3
            row[f"{metric}_mean_ge_0_5pct"] = float(vals.mean()) >= 0.5
        row["mean_main_metric_win_count"] = float(pd.to_numeric(group["main_metric_win_count"]).mean())
        rows.append(row)
    return by_seed, pd.DataFrame(rows)


def build_overall_stability(mean_df: pd.DataFrame, improvement_mean: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for method in METHOD_ORDER:
        group = mean_df[mean_df["method"] == method]
        row: dict[str, object] = {
            "method": method,
            "n_demand_levels": int(group["demand_scale"].nunique()),
            "rank1_demand_count": int((group["rank_by_main_metrics"] == 1).sum()),
            "mean_main_metric_score": float(pd.to_numeric(group["main_metric_score"]).mean()),
            "mean_rank_by_main_metrics": float(pd.to_numeric(group["rank_by_main_metrics"]).mean()),
        }
        if method != "PPO":
            imp = improvement_mean[improvement_mean["method"] == method]
            for metric in MAIN_METRICS:
                row[f"{metric}_mean_improvement_across_demands_pct"] = float(
                    pd.to_numeric(imp[f"{metric}_mean_improvement_pct"], errors="coerce").mean()
                )
                row[f"{metric}_positive_demand_count"] = int(
                    (pd.to_numeric(imp[f"{metric}_mean_improvement_pct"], errors="coerce") > 0).sum()
                )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["mean_rank_by_main_metrics", "method"])


def write_reports(
    integrity_report: str,
    summary: pd.DataFrame,
    mean_df: pd.DataFrame,
    ranking: pd.DataFrame,
    imp_mean: pd.DataFrame,
    stability: pd.DataFrame,
) -> None:
    write_text(SUMMARY_DIR / "7g_b_200ep_run_integrity_check.md", integrity_report)
    best_by_demand = ranking.sort_values(["demand_scale", "rank_by_main_metrics"]).groupby("demand_scale").head(1)
    dbh_imp = imp_mean[imp_mean["method"] == "DBH-DRL(PPO)"]
    bg_imp = imp_mean[imp_mean["method"] == "BG-PPO"]
    dbh_positive = {
        metric: int((pd.to_numeric(dbh_imp[f"{metric}_mean_improvement_pct"], errors="coerce") > 0).sum())
        for metric in MAIN_METRICS
    }
    bg_positive = {
        metric: int((pd.to_numeric(bg_imp[f"{metric}_mean_improvement_pct"], errors="coerce") > 0).sum())
        for metric in MAIN_METRICS
    }
    interpretation = [
        "# 7G-B Demand Sensitivity 200ep Interpretation",
        "",
        "This analysis combines 27 new demand-sensitivity 200ep runs with reused Stage 7E demand=1.0 200ep logs. Ranking uses travel_time, queue, delay, and throughput only. Reward is retained as an internal training metric and excluded from cross-method ranking.",
        "",
        "## Best Method by Demand Level",
        markdown_table(
            best_by_demand[
                [
                    "demand_scale",
                    "method",
                    "travel_time_mean",
                    "queue_mean",
                    "delay_mean",
                    "throughput_mean",
                    "rank_by_main_metrics",
                ]
            ].round(5)
        ),
        "",
        "## Improvement vs PPO",
        markdown_table(
            imp_mean[
                [
                    "demand_scale",
                    "method",
                    "travel_time_mean_improvement_pct",
                    "queue_mean_improvement_pct",
                    "delay_mean_improvement_pct",
                    "throughput_mean_improvement_pct",
                ]
            ].round(4)
        ),
        "",
        "## Cautious Reading",
        f"- DBH-DRL(PPO) has positive mean improvement over PPO in demand levels by metric: {dbh_positive}.",
        f"- BG-PPO has positive mean improvement over PPO in demand levels by metric: {bg_positive}.",
        "- Treat differences below 0.5% as small unless supported by consistent seed-level wins.",
        "- The demand=1.0 rows are reused from Stage 7E 200ep logs, not rerun in this stage.",
        "- This is a sensitivity analysis, not a final manuscript conclusion by itself.",
    ]
    write_text(SUMMARY_DIR / "demand_sensitivity_interpretation.md", "\n".join(interpretation))

    report = [
        "# 7G-B Demand Sensitivity 200ep Summary Report",
        "",
        "## Completion",
        "- New demand-scale runs: 27/27 completed.",
        "- Reused demand=1.0 runs: 9/9 from Stage 7E 200ep.",
        "- Total sensitivity grid: 36 rows = 4 demand levels x 3 methods x 3 seeds.",
        "",
        "## Methods",
        "- PPO: no behavior state.",
        "- DBH-DRL(PPO): PPO+Concat-BS engineering group, behavior-state-enhanced implementation.",
        "- BG-PPO: PPO+Gate engineering group, behavior-gated mechanism variant.",
        "",
        "## Main Metric Ranking",
        markdown_table(
            ranking[
                [
                    "demand_scale",
                    "method",
                    "travel_time_mean",
                    "queue_mean",
                    "delay_mean",
                    "throughput_mean",
                    "rank_by_main_metrics",
                ]
            ].round(5),
            max_rows=40,
        ),
        "",
        "## Cross-Demand Stability",
        markdown_table(stability.round(5), max_rows=20),
        "",
        "## Boundary",
        "- No new training is launched by this summary.",
        "- No coverage or network sensitivity training is launched.",
        "- No Word manuscript generation is performed.",
        "- No reward-based cross-method ranking is used.",
    ]
    write_text(SUMMARY_DIR / "7g_b_demand_sensitivity_200ep_summary_report.md", "\n".join(report))

    next_lines = [
        "# Next Action Recommendation",
        "",
        "Recommended next step: enter Stage 7G-C coverage sensitivity after reviewing this demand-sensitivity summary.",
        "",
        "Rationale:",
        "- Demand sensitivity is now complete for 200ep with demand=1.0 reused from existing 7E results.",
        "- Coverage sensitivity remains the key unresolved evidence item because DBH-DRL depends on external behavior-state availability.",
        "- Network sensitivity should remain deferred until mapping feasibility is resolved.",
        "- Do not enter Word manuscript generation until demand and coverage evidence are both reviewed.",
    ]
    write_text(SUMMARY_DIR / "7g_b_next_action_recommendation.md", "\n".join(next_lines))


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=300 if ext == "png" else None)
    plt.close(fig)


def plot_metric_trends(mean_df: pd.DataFrame) -> None:
    colors = {"PPO": "#4C78A8", "DBH-DRL(PPO)": "#59A14F", "BG-PPO": "#F28E2B"}
    for metric in MAIN_METRICS:
        fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
        for method in METHOD_ORDER:
            g = mean_df[mean_df["method"] == method].sort_values("demand_scale")
            ax.errorbar(
                g["demand_scale"],
                g[f"{metric}_mean"],
                yerr=g[f"{metric}_std"],
                marker="o",
                linewidth=1.8,
                capsize=3,
                label=method,
                color=colors[method],
            )
        ax.set_xlabel("Demand scale")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(f"Demand sensitivity: {METRIC_LABELS[metric]} (n=3)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        save_figure(fig, f"fig_7g_b_demand_{metric}")


def plot_improvement(imp_mean: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=160)
    axes = axes.ravel()
    for ax, metric in zip(axes, MAIN_METRICS):
        for method, color in [("DBH-DRL(PPO)", "#59A14F"), ("BG-PPO", "#F28E2B")]:
            g = imp_mean[imp_mean["method"] == method].sort_values("demand_scale")
            ax.plot(
                g["demand_scale"],
                g[f"{metric}_mean_improvement_pct"],
                marker="o",
                linewidth=1.8,
                label=method,
                color=color,
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle="--")
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("Demand scale")
        ax.set_ylabel("Mean improvement vs PPO (%)")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "fig_7g_b_improvement_vs_ppo")


def prohibited_wording_check(paths: Sequence[Path]) -> str:
    patterns = [
        "state-of-the-art",
        "significantly outperforms all",
        "显著优于所有",
        "全面碾压",
        "绝对最优",
        "reward ranking",
        "delete abnormal seed",
        "删除异常 seed",
        "fabricated",
        "伪造",
    ]
    hits: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for pattern in patterns:
            if pattern.lower() in text:
                hits.append(f"- `{rel(path)}` contains prohibited wording: {pattern}")
    result = "PASS" if not hits else "FAIL"
    return "\n".join(
        [
            "# 7G-B Prohibited Wording Check",
            "",
            f"Result: {result}",
            "",
            *(hits or ["No prohibited wording found in new 7G-B summary reports."]),
        ]
    )


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    new_summary, new_integrity = load_new_runs()
    reused_summary, reused_integrity = load_reused_demand_1p0()
    all_summary = pd.concat([new_summary, reused_summary], ignore_index=True, sort=False)
    integrity = pd.concat([new_integrity, reused_integrity], ignore_index=True, sort=False)
    all_summary = all_summary.sort_values(["demand_scale", "method", "seed"]).reset_index(drop=True)
    integrity = integrity.sort_values(["demand_scale", "method", "seed"]).reset_index(drop=True)

    ok, integrity_report = validate_integrity(new_summary, all_summary, integrity)
    integrity.to_csv(SUMMARY_DIR / "7g_b_200ep_run_integrity_detail.csv", index=False)
    write_text(SUMMARY_DIR / "7g_b_200ep_run_integrity_check.md", integrity_report)
    if not ok:
        raise SystemExit("Integrity check failed; stopped before summary. See 7g_b_200ep_run_integrity_check.md")

    mean_df = build_mean_std(all_summary)
    ranking = mean_df.copy()
    imp_by_seed, imp_mean = build_improvements(all_summary)
    stability = build_overall_stability(mean_df, imp_mean)

    all_summary.to_csv(SUMMARY_DIR / "summary_by_seed.csv", index=False)
    mean_df.to_csv(SUMMARY_DIR / "summary_mean_std.csv", index=False)
    ranking.to_csv(SUMMARY_DIR / "demand_sensitivity_ranking.csv", index=False)
    imp_by_seed.to_csv(SUMMARY_DIR / "improvement_vs_ppo_by_seed.csv", index=False)
    imp_mean.to_csv(SUMMARY_DIR / "improvement_vs_ppo_mean_std.csv", index=False)
    stability.to_csv(SUMMARY_DIR / "cross_demand_stability.csv", index=False)

    plot_metric_trends(mean_df)
    plot_improvement(imp_mean)

    write_reports(integrity_report, all_summary, mean_df, ranking, imp_mean, stability)
    report_paths = [
        SUMMARY_DIR / "demand_sensitivity_interpretation.md",
        SUMMARY_DIR / "7g_b_demand_sensitivity_200ep_summary_report.md",
        SUMMARY_DIR / "7g_b_next_action_recommendation.md",
    ]
    write_text(SUMMARY_DIR / "7g_b_200ep_prohibited_check.md", prohibited_wording_check(report_paths))

    print("7G-B demand sensitivity 200ep summary generated")
    print(f"summary_by_seed={SUMMARY_DIR / 'summary_by_seed.csv'}")
    print(f"summary_mean_std={SUMMARY_DIR / 'summary_mean_std.csv'}")
    print(f"ranking={SUMMARY_DIR / 'demand_sensitivity_ranking.csv'}")
    print(f"report={SUMMARY_DIR / '7g_b_demand_sensitivity_200ep_summary_report.md'}")


if __name__ == "__main__":
    main()
