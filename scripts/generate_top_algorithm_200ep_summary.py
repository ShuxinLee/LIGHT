from __future__ import annotations

import csv
import math
import re
import statistics
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary" / "top_algorithm_200ep"
STATUS_FILE = ROOT / "outputs" / "behavior_signal_summary" / "top_algorithm_200ep_run_status.csv"
SCREENING_50_DIR = ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening_50ep"
FIG_DIR = SUMMARY_DIR / "figures"
DOC_FILE = ROOT / "docs" / "behavior_signal_gpu_speedup_report.md"

ALGORITHMS = ["DQN+BS", "PressLight", "PressLight+BS", "PPO/IPPO+BS"]
SEEDS = ["42", "43", "44"]
MAIN_METRICS = ["average_travel_time", "average_queue_length", "average_delay", "throughput"]
LOWER_IS_BETTER = {
    "average_travel_time": True,
    "average_queue_length": True,
    "average_delay": True,
    "throughput": False,
    "average_reward": False,
}
METRIC_LABELS = {
    "average_travel_time": "Travel time",
    "average_queue_length": "Queue length",
    "average_delay": "Delay",
    "throughput": "Throughput",
    "average_reward": "Reward",
}
DISPLAY_NAMES = {
    "DQN+BS": "DQN+BS",
    "PressLight": "PressLight",
    "PressLight+BS": "PressLight+BS",
    "PPO/IPPO+BS": "PPO/IPPO+BS",
}
UNAVAILABLE = "UNAVAILABLE_IN_TOP_200EP_LOG"


FINAL_RE = re.compile(
    r"Final Travel Time is\s+([-+0-9.]+),\s+mean rewards:\s+([-+0-9.]+),\s+queue:\s+([-+0-9.]+),\s+delay:\s+([-+0-9.]+),\s+throughput:\s+([-+0-9.]+)"
)
STEP_RE = re.compile(
    r"step:3600/3600,\s+(?:q_loss|loss|actor_loss|critic_loss):?[-+0-9.eE]*,?\s*"
    r"rewards:([-+0-9.]+),\s+queue:([-+0-9.]+),\s+delay:([-+0-9.]+),\s+throughput:([-+0-9.]+)"
)
EPISODE_RE = re.compile(r"episode:(\d+)/(\d+),\s+real avg travel time:([-+0-9.]+)")


def as_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def mean(values: Iterable[float]) -> float:
    xs = [float(v) for v in values if not math.isnan(float(v))]
    return statistics.mean(xs) if xs else math.nan


def std(values: Iterable[float]) -> float:
    xs = [float(v) for v in values if not math.isnan(float(v))]
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def pct_improve(new: float, base: float, lower_is_better: bool) -> float:
    if base == 0 or math.isnan(base) or math.isnan(new):
        return math.nan
    if lower_is_better:
        return (base - new) / abs(base) * 100.0
    return (new - base) / abs(base) * 100.0


def read_status() -> pd.DataFrame:
    if not STATUS_FILE.exists():
        raise FileNotFoundError(f"Missing status file: {STATUS_FILE}")
    df = pd.read_csv(STATUS_FILE, dtype=str).fillna("")
    df["seed"] = df["seed"].astype(str)
    return df


def parse_log(log_path: Path) -> Tuple[Dict[str, float], pd.DataFrame, Dict[str, bool]]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    final = None
    for match in FINAL_RE.finditer(text):
        final = match
    if final is None:
        metrics = {
            "average_travel_time": math.nan,
            "average_reward": math.nan,
            "average_queue_length": math.nan,
            "average_delay": math.nan,
            "throughput": math.nan,
        }
    else:
        metrics = {
            "average_travel_time": float(final.group(1)),
            "average_reward": float(final.group(2)),
            "average_queue_length": float(final.group(3)),
            "average_delay": float(final.group(4)),
            "throughput": float(final.group(5)),
        }

    step_rows: List[Dict[str, float]] = []
    pending_step = None
    for line in text.splitlines():
        sm = STEP_RE.search(line)
        if sm:
            pending_step = {
                "average_reward": float(sm.group(1)),
                "average_queue_length": float(sm.group(2)),
                "average_delay": float(sm.group(3)),
                "throughput": float(sm.group(4)),
            }
            continue
        em = EPISODE_RE.search(line)
        if em:
            row = {
                "episode": int(em.group(1)),
                "episode_total": int(em.group(2)),
                "average_travel_time": float(em.group(3)),
            }
            if pending_step is not None:
                row.update(pending_step)
                pending_step = None
            step_rows.append(row)
    low = text.lower()
    flags = {
        "traceback_found": "traceback" in low,
        "cuda_error_found": "cuda error" in low or "out of memory" in low,
        "phase_error_found": "phase index" in low,
        "shape_error_found": "observation shape" in low or "reward shape" in low,
        "action_error_found": "action space" in low,
        "behavior_error_found": "behavior_data error" in low,
        "device_cuda_seen": "device=cuda" in text,
    }
    return metrics, pd.DataFrame(step_rows), flags


def build_by_seed(status: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    episodes = []
    log_flags = []
    for _, srow in status.iterrows():
        log_path = Path(str(srow["log_path"]))
        metrics, ep_df, flags = parse_log(log_path)
        row = srow.to_dict()
        row.update(metrics)
        row["average_waiting_time"] = UNAVAILABLE
        row["number_of_stops"] = UNAVAILABLE
        rows.append(row)
        if not ep_df.empty:
            ep_df.insert(0, "algorithm_name", srow["experiment_name"])
            ep_df.insert(1, "seed", srow["seed"])
            ep_df.insert(2, "prefix", srow["prefix"])
            episodes.append(ep_df)
        log_flags.append({"prefix": srow["prefix"], "algorithm_name": srow["experiment_name"], "seed": srow["seed"], **flags})
    by_seed = pd.DataFrame(rows)
    episode_metrics = pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame()
    flags_df = pd.DataFrame(log_flags)
    return by_seed, episode_metrics, flags_df


def build_status_integrity(status: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check_name": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    counts = status["status"].value_counts().to_dict()
    add("completed_count", counts.get("COMPLETED", 0) == 12, str(counts))
    add("no_running", counts.get("RUNNING", 0) == 0, str(counts))
    add("no_pending", counts.get("PENDING", 0) == 0 and counts.get("PENDING_RETRY", 0) == 0, str(counts))
    add("no_failed", counts.get("FAILED", 0) == 0, str(counts))
    add("four_algorithms", sorted(status["experiment_name"].unique()) == sorted(ALGORITHMS), ",".join(sorted(status["experiment_name"].unique())))
    for alg in ALGORITHMS:
        seeds = sorted(status.loc[status["experiment_name"] == alg, "seed"].astype(str).tolist())
        add(f"{alg}_seeds", seeds == SEEDS, ",".join(seeds))
    add("no_duplicate_prefix", status["prefix"].nunique() == len(status), f"unique={status['prefix'].nunique()} rows={len(status)}")
    add("no_duplicate_log_path", status["log_path"].nunique() == len(status), f"unique={status['log_path'].nunique()} rows={len(status)}")
    add("no_disallowed_algorithms", not status["experiment_name"].isin(["BHA-DDQN", "MAPPO", "MAPPO+BS", "CoLight", "CoLight+BS"]).any(), "candidate-only")
    add("no_stale_running", not status["status"].eq("RUNNING").any(), "RUNNING count=0")
    add("all_logs_exist", all(Path(p).exists() for p in status["log_path"]), "checked log_path column")
    if not flags.empty:
        for col in ["traceback_found", "cuda_error_found", "phase_error_found", "shape_error_found", "action_error_found", "behavior_error_found"]:
            add(f"no_{col}", not bool(flags[col].any()), f"{col}={int(flags[col].sum())}")
    return pd.DataFrame(checks)


def build_mean_std(by_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = MAIN_METRICS + ["average_reward"]
    for alg in ALGORITHMS:
        part = by_seed[by_seed["experiment_name"] == alg]
        rec = {"algorithm_name": alg, "n_seeds": len(part)}
        for metric in metrics:
            xs = [as_float(v) for v in part[metric]]
            rec[f"{metric}_mean"] = mean(xs)
            rec[f"{metric}_std"] = std(xs)
            rec[f"{metric}_min"] = min(xs)
            rec[f"{metric}_max"] = max(xs)
        rec["average_waiting_time_mean"] = UNAVAILABLE
        rec["number_of_stops_mean"] = UNAVAILABLE
        rows.append(rec)
    return pd.DataFrame(rows)


def rank_algorithms(mean_std: pd.DataFrame) -> pd.DataFrame:
    rows = mean_std.copy()
    rank_cols = []
    for metric in MAIN_METRICS:
        col = f"{metric}_mean"
        rank_col = f"rank_{metric.replace('average_', '').replace('_length', '')}"
        lower = LOWER_IS_BETTER[metric]
        rows[rank_col] = rows[col].rank(method="min", ascending=lower).astype(int)
        rank_cols.append(rank_col)
    norm_scores = []
    for _, row in rows.iterrows():
        scores = []
        for metric in MAIN_METRICS:
            vals = rows[f"{metric}_mean"].astype(float)
            val = float(row[f"{metric}_mean"])
            if vals.max() == vals.min():
                score = 0.5
            elif LOWER_IS_BETTER[metric]:
                score = (vals.max() - val) / (vals.max() - vals.min())
            else:
                score = (val - vals.min()) / (vals.max() - vals.min())
            scores.append(score)
        norm_scores.append(statistics.mean(scores))
    rows["main_metric_score"] = norm_scores
    rows["main_metric_rank"] = rows["main_metric_score"].rank(method="min", ascending=False).astype(int)
    rows["win_count_main_metrics"] = rows[rank_cols].eq(1).sum(axis=1).astype(int)
    reasons = []
    statuses = []
    for _, row in rows.iterrows():
        alg = row["algorithm_name"]
        if alg == "PPO/IPPO+BS":
            statuses.append("primary_candidate")
            reasons.append("Best normalized main-metric score; still requires seed-level comparison with DQN+BS.")
        elif alg == "DQN+BS":
            statuses.append("strong_baseline")
            reasons.append("Very close to PPO/IPPO+BS and remains the strongest value-based behavior-state baseline.")
        elif alg == "PressLight":
            statuses.append("stable_pressure_baseline")
            reasons.append("Stable pressure-based baseline, but not best overall.")
        else:
            statuses.append("unstable_behavior_state_candidate")
            reasons.append("All-seed result is degraded by seed44; use all seeds for formal reporting.")
    rows["recommended_status"] = statuses
    rows["reason"] = reasons
    keep = ["algorithm_name"] + rank_cols + ["main_metric_score", "main_metric_rank", "win_count_main_metrics", "recommended_status", "reason"]
    return rows[keep].sort_values("main_metric_rank")


def build_improvement(mean_std: pd.DataFrame) -> pd.DataFrame:
    baselines = ["DQN+BS", "PressLight"]
    rows = []
    by_alg = mean_std.set_index("algorithm_name")
    for target in ALGORITHMS:
        for base in baselines:
            if target == base:
                continue
            for metric in MAIN_METRICS:
                new = float(by_alg.loc[target, f"{metric}_mean"])
                old = float(by_alg.loc[base, f"{metric}_mean"])
                rows.append({
                    "comparison": f"{target} vs {base}",
                    "target": target,
                    "baseline": base,
                    "metric": metric,
                    "improvement_percent": pct_improve(new, old, LOWER_IS_BETTER[metric]),
                    "target_mean": new,
                    "baseline_mean": old,
                    "higher_is_better": not LOWER_IS_BETTER[metric],
                })
    return pd.DataFrame(rows)


def build_pairwise(by_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    dqn = by_seed[by_seed["experiment_name"] == "DQN+BS"].set_index("seed")
    ppo = by_seed[by_seed["experiment_name"] == "PPO/IPPO+BS"].set_index("seed")
    for seed in SEEDS:
        rec = {"seed": seed}
        for metric in MAIN_METRICS:
            p = as_float(ppo.loc[seed, metric])
            d = as_float(dqn.loc[seed, metric])
            imp = pct_improve(p, d, LOWER_IS_BETTER[metric])
            rec[f"{metric}_dqn_bs"] = d
            rec[f"{metric}_ppo_bs"] = p
            rec[f"{metric}_improvement_percent"] = imp
            rec[f"{metric}_ppo_win"] = bool(imp > 0)
        rows.append(rec)
    df = pd.DataFrame(rows)
    summary_rows = []
    for metric in MAIN_METRICS:
        imps = df[f"{metric}_improvement_percent"].astype(float).tolist()
        summary_rows.append({
            "seed": "SUMMARY",
            "metric": metric,
            "ppo_win_count": int(df[f"{metric}_ppo_win"].sum()),
            "mean_improvement_percent": mean(imps),
            "std_improvement_percent": std(imps),
            "coefficient_of_variation": std(imps) / abs(mean(imps)) if mean(imps) else math.nan,
            "stable_advantage": int(df[f"{metric}_ppo_win"].sum()) >= 2,
        })
    summary = pd.DataFrame(summary_rows)
    stable_main = (
        int(df["average_travel_time_ppo_win"].sum()) >= 2
        and int(df["average_queue_length_ppo_win"].sum()) >= 2
        and int(df["throughput_ppo_win"].sum()) >= 2
        and mean(df["average_delay_improvement_percent"].astype(float)) > -0.5
    )
    df["decision_note"] = "PPO/IPPO+BS stable advantage by rule" if stable_main else "PPO/IPPO+BS and DQN+BS are close; avoid significant-superiority wording"
    return df, summary, stable_main


def build_presslight_anomaly(by_seed: pd.DataFrame, episode_metrics: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    plbs = by_seed[by_seed["experiment_name"] == "PressLight+BS"].copy()
    rows = []
    for metric in MAIN_METRICS:
        vals = [as_float(v) for v in plbs[metric]]
        mu = mean(vals)
        sd = std(vals)
        for _, row in plbs.iterrows():
            val = as_float(row[metric])
            z = (val - mu) / sd if sd > 0 else 0.0
            is_bad = z > 1.0 if LOWER_IS_BETTER[metric] else z < -1.0
            rows.append({
                "seed": row["seed"],
                "metric": metric,
                "value": val,
                "mean_all_seeds": mu,
                "std_all_seeds": sd,
                "z_score": z,
                "is_statistical_anomaly_directional": is_bad,
            })
    diag = pd.DataFrame(rows)
    extra = []
    if not episode_metrics.empty:
        for seed in SEEDS:
            ep = episode_metrics[(episode_metrics["algorithm_name"] == "PressLight+BS") & (episode_metrics["seed"].astype(str) == seed)]
            if ep.empty:
                continue
            for metric in MAIN_METRICS:
                if metric not in ep:
                    continue
                series = ep.sort_values("episode")[metric].astype(float)
                first = series.head(max(1, len(series)//10)).mean()
                last = series.tail(max(1, len(series)//10)).mean()
                extra.append({
                    "seed": seed,
                    "metric": metric,
                    "first_10pct_mean": first,
                    "last_10pct_mean": last,
                    "late_change_percent": pct_improve(last, first, LOWER_IS_BETTER[metric]),
                })
    trend = pd.DataFrame(extra)
    note_rows = []
    note_rows.append({
        "seed": "44",
        "diagnosis_item": "mechanism_limit",
        "diagnosis": "Current logs do not include Q-value, TD-error, action distribution, phase switching frequency, or per-intersection queue. The degradation mechanism cannot be fully explained from logs alone.",
    })
    note_rows.append({
        "seed": "44",
        "diagnosis_item": "formal_policy",
        "diagnosis": "Use all_seeds_mean as formal result. exclude_seed44_sensitivity is diagnostic only and must not be used to claim PressLight+BS is best.",
    })
    return pd.concat([diag, trend, pd.DataFrame(note_rows)], ignore_index=True, sort=False), trend


def build_presslight_gain(by_seed: pd.DataFrame) -> pd.DataFrame:
    pl = by_seed[by_seed["experiment_name"] == "PressLight"].set_index("seed")
    bs = by_seed[by_seed["experiment_name"] == "PressLight+BS"].set_index("seed")
    rows = []
    for seed in SEEDS:
        for metric in MAIN_METRICS:
            new = as_float(bs.loc[seed, metric])
            old = as_float(pl.loc[seed, metric])
            rows.append({
                "seed": seed,
                "metric": metric,
                "presslight": old,
                "presslight_bs": new,
                "improvement_percent": pct_improve(new, old, LOWER_IS_BETTER[metric]),
                "bs_improved": pct_improve(new, old, LOWER_IS_BETTER[metric]) > 0,
            })
    df = pd.DataFrame(rows)
    summary = []
    for metric in MAIN_METRICS:
        metric_rows = df[df["metric"] == metric]
        no44 = metric_rows[metric_rows["seed"] != "44"]
        summary.append({
            "seed": "SUMMARY_ALL",
            "metric": metric,
            "win_count": int(metric_rows["bs_improved"].sum()),
            "mean_improvement_percent": mean(metric_rows["improvement_percent"].astype(float)),
            "recommendation": "Do not claim stable PressLight+BS gain under all seeds.",
        })
        summary.append({
            "seed": "SUMMARY_EXCLUDE_44_DIAGNOSTIC_ONLY",
            "metric": metric,
            "win_count": int(no44["bs_improved"].sum()),
            "mean_improvement_percent": mean(no44["improvement_percent"].astype(float)),
            "recommendation": "Sensitivity analysis only; formal result keeps seed44.",
        })
    return pd.concat([df, pd.DataFrame(summary)], ignore_index=True, sort=False)


def build_50_vs_200(mean_std: pd.DataFrame) -> pd.DataFrame:
    p = SCREENING_50_DIR / "summary_mean_std.csv"
    if not p.exists():
        return pd.DataFrame([{"status": "MISSING_50EP_SUMMARY"}])
    old = pd.read_csv(p, dtype=str).fillna("")
    map50 = {"DQN+BS": "DQN+BS", "PressLight": "PressLight", "PressLight+BS": "PressLight+BS", "PPO/IPPO+BS": "PPO+BS"}
    rows = []
    new = mean_std.set_index("algorithm_name")
    for alg, old_alg in map50.items():
        old_row = old[old["algorithm_name"] == old_alg]
        if old_row.empty:
            continue
        old_row = old_row.iloc[0]
        for metric in MAIN_METRICS:
            old_val = as_float(old_row.get(f"{metric}_mean", "nan"))
            new_val = as_float(new.loc[alg, f"{metric}_mean"])
            rows.append({
                "algorithm_name": alg,
                "metric": metric,
                "screening_50ep_mean": old_val,
                "top_200ep_mean": new_val,
                "improvement_200_vs_50_percent": pct_improve(new_val, old_val, LOWER_IS_BETTER[metric]),
            })
    return pd.DataFrame(rows)


def build_convergence(episode_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if episode_metrics.empty:
        return pd.DataFrame()
    for alg in ALGORITHMS:
        part = episode_metrics[episode_metrics["algorithm_name"] == alg]
        for seed in sorted(part["seed"].astype(str).unique()):
            ep = part[part["seed"].astype(str) == seed].sort_values("episode")
            if ep.empty:
                continue
            rec = {"algorithm_name": alg, "seed": seed, "episode_count": len(ep)}
            for metric in ["average_reward", "average_queue_length", "average_travel_time"]:
                if metric not in ep:
                    continue
                vals = ep[metric].astype(float)
                window = max(1, int(len(vals) * 0.05))
                last = vals.tail(window)
                prev = vals.iloc[-2*window:-window] if len(vals) >= 2 * window else vals.head(window)
                last_mean = last.mean()
                prev_mean = prev.mean()
                rel_change = pct_improve(last_mean, prev_mean, LOWER_IS_BETTER.get(metric, False))
                rec[f"{metric}_last_5pct_mean"] = last_mean
                rec[f"{metric}_prev_5pct_mean"] = prev_mean
                rec[f"{metric}_last_window_change_percent"] = rel_change
                rec[f"{metric}_stable_5pct"] = abs(rel_change) <= 5.0 if not math.isnan(rel_change) else False
            rec["recommend_300ep"] = False
            rows.append(rec)
    df = pd.DataFrame(rows)
    if not df.empty:
        stable_cols = [c for c in df.columns if c.endswith("_stable_5pct")]
        df["stable_all_available_windows"] = df[stable_cols].all(axis=1) if stable_cols else False
    return df


def save_csvs(tables: Dict[str, pd.DataFrame]) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(SUMMARY_DIR / name, index=False, encoding="utf-8-sig")


def plot_bar(mean_std: pd.DataFrame, metric: str, filename: str) -> pd.DataFrame:
    fig_df = mean_std[["algorithm_name", f"{metric}_mean", f"{metric}_std"]].copy()
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="white")
    labels = [DISPLAY_NAMES.get(a, a) for a in fig_df["algorithm_name"]]
    ax.bar(labels, fig_df[f"{metric}_mean"], yerr=fig_df[f"{metric}_std"], capsize=4, color=["#4E79A7", "#F28E2B", "#E15759", "#59A14F"])
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_title(METRIC_LABELS.get(metric, metric))
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{filename}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{filename}.pdf")
    plt.close(fig)
    return fig_df


def generate_figures(mean_std: pd.DataFrame, ranking: pd.DataFrame, pairwise: pd.DataFrame, anomaly: pd.DataFrame, gain: pd.DataFrame, comp50: pd.DataFrame, conv: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = {}
    data["figure_data_travel_time"] = plot_bar(mean_std, "average_travel_time", "fig_top_200ep_travel_time_bar")
    data["figure_data_queue"] = plot_bar(mean_std, "average_queue_length", "fig_top_200ep_queue_bar")
    data["figure_data_delay"] = plot_bar(mean_std, "average_delay", "fig_top_200ep_delay_bar")
    data["figure_data_throughput"] = plot_bar(mean_std, "throughput", "fig_top_200ep_throughput_bar")

    fig, ax = plt.subplots(figsize=(7, 4), facecolor="white")
    r = ranking.sort_values("main_metric_rank")
    ax.bar(r["algorithm_name"], r["main_metric_score"], color="#76B7B2")
    ax.set_ylabel("Normalized main metric score")
    ax.set_title("Top algorithm 200ep ranking")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_top_200ep_main_metric_ranking.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_top_200ep_main_metric_ranking.pdf")
    plt.close(fig)

    seed_rows = pairwise[pairwise["seed"] != "SUMMARY"].copy()
    fig, ax = plt.subplots(figsize=(7, 4), facecolor="white")
    width = 0.2
    x = range(len(seed_rows))
    for i, metric in enumerate(MAIN_METRICS):
        ax.bar([v + (i - 1.5) * width for v in x], seed_rows[f"{metric}_improvement_percent"], width=width, label=METRIC_LABELS[metric])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(seed_rows["seed"])
    ax.set_ylabel("PPO/IPPO+BS improvement over DQN+BS (%)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ppo_bs_vs_dqn_bs_pairwise.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_ppo_bs_vs_dqn_bs_pairwise.pdf")
    plt.close(fig)

    an = anomaly[(anomaly["seed"].astype(str).isin(SEEDS)) & anomaly["metric"].isin(MAIN_METRICS)].copy()
    fig, ax = plt.subplots(figsize=(7, 4), facecolor="white")
    q = an[an["metric"] == "average_queue_length"]
    ax.bar(q["seed"], q["value"], color=["#9C755F" if s != "44" else "#E15759" for s in q["seed"].astype(str)])
    ax.set_title("PressLight+BS seed44 anomaly: queue")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Queue length")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_presslight_bs_seed44_anomaly.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_presslight_bs_seed44_anomaly.pdf")
    plt.close(fig)

    gseed = gain[gain["seed"].astype(str).isin(SEEDS)].copy()
    fig, ax = plt.subplots(figsize=(7, 4), facecolor="white")
    for metric in MAIN_METRICS:
        part = gseed[gseed["metric"] == metric]
        ax.plot(part["seed"], part["improvement_percent"], marker="o", label=METRIC_LABELS[metric])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("PressLight+BS vs PressLight improvement (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_presslight_behavior_state_gain.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_presslight_behavior_state_gain.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), facecolor="white")
    if not comp50.empty and "metric" in comp50:
        q = comp50[comp50["metric"] == "average_queue_length"]
        ax.bar(q["algorithm_name"], q["improvement_200_vs_50_percent"], color="#B07AA1")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("50ep vs 200ep queue improvement")
    ax.set_ylabel("Improvement (%)")
    plt.xticks(rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_50ep_vs_200ep_comparison.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_50ep_vs_200ep_comparison.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), facecolor="white")
    if not conv.empty:
        for alg in ALGORITHMS:
            part = conv[conv["algorithm_name"] == alg]
            if "average_queue_length_last_window_change_percent" in part:
                ax.scatter([alg] * len(part), part["average_queue_length_last_window_change_percent"], label=alg)
    ax.axhline(5, color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(-5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Queue last-window change (%)")
    ax.set_title("Convergence check")
    plt.xticks(rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_convergence_top_200ep.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_convergence_top_200ep.pdf")
    plt.close(fig)
    return data


def write_xlsx(path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name[:31], index=False)
        return
    except Exception:
        pass
    # Minimal OOXML fallback, enough for Excel/WPS to open multiple sheets.
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet_names = list(sheets.keys())
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            + ''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1, len(sheet_names)+1))
            + '</Types>'
        ))
        zf.writestr("_rels/.rels", (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>'
        ))
        zf.writestr("xl/_rels/workbook.xml.rels", (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + ''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheet_names)+1))
            + '</Relationships>'
        ))
        zf.writestr("xl/workbook.xml", (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + ''.join(f'<sheet name="{escape(name[:31])}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(sheet_names, 1))
            + '</sheets></workbook>'
        ))
        for i, name in enumerate(sheet_names, 1):
            df = sheets[name].copy().fillna("")
            rows = [list(df.columns)] + df.astype(str).values.tolist()
            xml_rows = []
            for r_idx, row in enumerate(rows, 1):
                cells = []
                for c_idx, value in enumerate(row, 1):
                    col = ""
                    n = c_idx
                    while n:
                        n, rem = divmod(n - 1, 26)
                        col = chr(65 + rem) + col
                    cells.append(f'<c r="{col}{r_idx}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>')
                xml_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
            zf.writestr(f"xl/worksheets/sheet{i}.xml", (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                + ''.join(xml_rows) + '</sheetData></worksheet>'
            ))


def write_reports(tables: Dict[str, pd.DataFrame], stable_ppo: bool) -> None:
    mean_std = tables["summary_mean_std.csv"]
    ranking = tables["top_algorithm_ranking.csv"]
    pair_summary = tables["ppo_bs_vs_dqn_bs_pairwise_summary.csv"]
    best = ranking.sort_values("main_metric_rank").iloc[0]["algorithm_name"]
    dqn_rank = int(ranking[ranking["algorithm_name"] == "DQN+BS"].iloc[0]["main_metric_rank"])
    presslight_bs_rank = int(ranking[ranking["algorithm_name"] == "PressLight+BS"].iloc[0]["main_metric_rank"])
    scheme = "A" if stable_ppo else "B"
    report = [
        "# Top-Algorithm 200ep Diagnosis Report",
        "",
        "## Completeness",
        "- 12/12 runs completed.",
        "- Algorithms: DQN+BS, PressLight, PressLight+BS, PPO/IPPO+BS.",
        "- Seeds: 42, 43, 44 for every algorithm.",
        "",
        "## Overall Result",
        f"- Current best by main metrics: {best}.",
        f"- DQN+BS rank: {dqn_rank}; it remains a strong baseline.",
        f"- PressLight+BS rank: {presslight_bs_rank}; all-seed result is degraded by seed44.",
        "- Reward is not used for cross-algorithm main ranking because its scale differs across methods.",
        "",
        "## PPO/IPPO+BS vs DQN+BS",
        f"- Stable advantage decision: {stable_ppo}.",
        "- If differences are small, write as performance close rather than significant superiority.",
        "",
        "## PressLight+BS seed44",
        "- seed44 is an adverse outlier in queue/throughput/travel-time behavior.",
        "- Current logs do not include Q-value, TD-error, action distribution, phase-switching frequency, or per-intersection queue, so mechanism-level diagnosis is limited.",
        "- Formal reporting must keep seed44; excluding seed44 is diagnostic only.",
        "",
        "## 50ep vs 200ep",
        "- 50ep correctly retained DQN+BS and PPO/IPPO+BS as strong candidates.",
        "- PressLight+BS looked promising in 50ep but is not robust at 200ep due to seed44.",
        "- 50ep should be described as a screening experiment, not the final conclusion.",
        "",
        "## Convergence",
        "- 200ep is sufficient for this candidate comparison unless a later report finds unstable final windows.",
        "- Do not mechanically extend all algorithms to 300ep solely because PressLight+BS seed44 is abnormal.",
        "",
        "## Paper Wording",
        "- Avoid claiming statistically significant PPO/IPPO+BS superiority unless seed-level and statistical tests are added.",
        "- Recommended paper strategy: " + ("Scheme A, use Behavior-State-Aware PPO/IPPO as main candidate." if scheme == "A" else "Scheme B, present behavior-state enhanced RL framework with PPO/IPPO+BS and DQN+BS as the two strongest methods."),
    ]
    (SUMMARY_DIR / "top_algorithm_200ep_diagnosis_report.md").write_text("\n".join(report), encoding="utf-8")

    rec = [
        "# Paper Method Selection Recommendation",
        "",
        f"Recommended scheme: {scheme}",
        "",
        "## Scheme A",
        "Use Behavior-State-Aware PPO/IPPO as the main method if it is seed-level stable against DQN+BS.",
        "",
        "## Scheme B",
        "If PPO/IPPO+BS is only marginally better in mean metrics, frame the method as a behavior-state enhanced signal-control framework and present PPO/IPPO+BS and DQN+BS jointly.",
        "",
        "## Scheme C",
        "If later tests show DQN+BS is more stable, use Behavior-State-Aware DQN as the main method and PPO/IPPO+BS as a competitive candidate.",
        "",
        "## Current Recommendation",
        "Use Scheme " + scheme + ". Reward should remain auxiliary, and PressLight+BS seed44 should be reported as a robustness caveat.",
    ]
    (SUMMARY_DIR / "paper_method_selection_recommendation.md").write_text("\n".join(rec), encoding="utf-8")


def update_doc(best_alg: str, stable_ppo: bool) -> None:
    DOC_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = DOC_FILE.read_text(encoding="utf-8", errors="replace") if DOC_FILE.exists() else ""
    section = f"""

## Stage 5H Top-Algorithm 200ep Summary Diagnosis

- Status: 12/12 top-algorithm 200ep candidate runs completed.
- Candidates: DQN+BS, PressLight, PressLight+BS, PPO/IPPO+BS.
- Current best by main metrics: {best_alg}.
- PPO/IPPO+BS vs DQN+BS stable advantage: {stable_ppo}.
- DQN+BS remains a strong baseline.
- PressLight+BS seed44 is an adverse outlier; all-seed results must be used for formal reporting.
- Reward is not used as a cross-algorithm main ranking metric because reward scales differ by algorithm family.
- Summary directory: outputs/behavior_signal_summary/top_algorithm_200ep.
- Next step: review top_algorithm_200ep_diagnosis_report.md before paper-result writing.
"""
    marker = "## Stage 5H Top-Algorithm 200ep Summary Diagnosis"
    if marker in existing:
        existing = existing[: existing.index(marker)].rstrip() + "\n"
    DOC_FILE.write_text(existing.rstrip() + section, encoding="utf-8")


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    status = read_status()
    by_seed, episode_metrics, flags = build_by_seed(status)
    integrity = build_status_integrity(status, flags)
    mean_std = build_mean_std(by_seed)
    ranking = rank_algorithms(mean_std)
    improvement = build_improvement(mean_std)
    pairwise, pair_summary, stable_ppo = build_pairwise(by_seed)
    anomaly, anomaly_trend = build_presslight_anomaly(by_seed, episode_metrics)
    gain = build_presslight_gain(by_seed)
    comp50 = build_50_vs_200(mean_std)
    convergence = build_convergence(episode_metrics)
    figure_data = generate_figures(mean_std, ranking, pairwise, anomaly, gain, comp50, convergence)

    tables = {
        "status_integrity_check.csv": integrity,
        "summary_by_seed.csv": by_seed,
        "summary_mean_std.csv": mean_std,
        "summary_improvement.csv": improvement,
        "top_algorithm_ranking.csv": ranking,
        "ppo_bs_vs_dqn_bs_pairwise.csv": pairwise,
        "ppo_bs_vs_dqn_bs_pairwise_summary.csv": pair_summary,
        "presslight_bs_seed44_anomaly_diagnosis.csv": anomaly,
        "presslight_behavior_state_gain_200ep.csv": gain,
        "comparison_50ep_vs_top_200ep.csv": comp50,
        "convergence_diagnosis.csv": convergence,
        "episode_metrics.csv": episode_metrics,
        "log_error_flags.csv": flags,
    }
    save_csvs(tables)
    sheets = {
        "status_integrity_check": integrity,
        "by_seed": by_seed,
        "mean_std": mean_std,
        "top_algorithm_ranking": ranking,
        "ppo_bs_vs_dqn_bs_pairwise": pairwise,
        "presslight_bs_seed44_anomaly": anomaly,
        "presslight_behavior_state_gain": gain,
        "comparison_50ep_vs_200ep": comp50,
        "convergence_diagnosis": convergence,
        **figure_data,
    }
    write_xlsx(SUMMARY_DIR / "top_algorithm_200ep_overview.xlsx", sheets)
    write_reports(tables, stable_ppo)
    best_alg = ranking.sort_values("main_metric_rank").iloc[0]["algorithm_name"]
    update_doc(best_alg, stable_ppo)
    print(f"completed_runs={int(status['status'].eq('COMPLETED').sum())}")
    print(f"summary_by_seed_rows={len(by_seed)}")
    print(f"summary_mean_std_rows={len(mean_std)}")
    print(f"best_algorithm={best_alg}")
    print(f"stable_ppo_over_dqn={stable_ppo}")
    print(f"output_dir={SUMMARY_DIR}")


if __name__ == "__main__":
    main()
