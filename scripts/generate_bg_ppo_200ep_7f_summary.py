"""Generate Stage 7F BG-PPO 200ep summaries, diagnostics, and figures.

This script is read-only with respect to training artifacts. It parses the
completed 7E logs and diagnostics, compares them with existing 200ep formal
baselines, and writes cautious CSV/Excel/Markdown outputs. It does not launch
training and does not modify algorithm, action, reward, or route logic.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary" / "bg_ppo_200ep"
RUN_DIR = ROOT / "outputs" / "behavior_signal_bg_ppo_200ep" / "changsha"
LOG_DIR = RUN_DIR / "logs"
DIAG_DIR = RUN_DIR / "diagnostics"
FIG_DIR = SUMMARY_DIR / "figures"
STATUS_FILE = SUMMARY_DIR / "bg_ppo_200ep_run_status.csv"
FINAL_RESULTS_DIR = ROOT / "outputs" / "behavior_signal_summary" / "final_paper_results"

METHOD_MAP = {
    "exp_bg_01_ppo_base_200ep": "PPO",
    "exp_bg_02_ppo_concat_bs_200ep": "PPO+Concat-BS",
    "exp_bg_03_ppo_gate_200ep": "PPO+Gate",
    "exp_bg_04_ppo_gate_random_bs_200ep": "PPO+Gate Random-BS",
    "exp_bg_05_ppo_gate_time_shift_bs_200ep": "PPO+Gate Time-Shift-BS",
    "exp_bg_06_ppo_gate_space_shuffle_bs_200ep": "PPO+Gate Space-Shuffle-BS",
}
METHOD_ORDER = list(METHOD_MAP.values())
EXPECTED_CONFIGS = list(METHOD_MAP)
EXPECTED_SEEDS = ["42", "43", "44"]
MAIN_METRICS = ["travel_time", "queue", "delay", "throughput"]
LOWER_IS_BETTER = {"travel_time": True, "queue": True, "delay": True, "throughput": False}
METRIC_LABELS = {
    "travel_time": "Travel time",
    "queue": "Queue length",
    "delay": "Delay",
    "throughput": "Throughput",
}

STEP_RE = re.compile(
    r"step:3600/3600,.*?rewards:(?P<reward>[-+0-9.eE]+),\s*"
    r"queue:(?P<queue>[-+0-9.eE]+),\s*"
    r"delay:(?P<delay>[-+0-9.eE]+),\s*"
    r"throughput:(?P<throughput>[-+0-9.eE]+)",
    re.IGNORECASE,
)
EPISODE_RE = re.compile(
    r"episode:(?P<episode>\d+)/(?P<total>\d+),\s*real avg travel time:(?P<travel_time>[-+0-9.eE]+)",
    re.IGNORECASE,
)
ERROR_PATTERNS = {
    "Killed": re.compile(r"\bkilled\b", re.IGNORECASE),
    "TypeError": re.compile(r"typeerror", re.IGNORECASE),
    "CUDA/OOM": re.compile(r"cuda.*error|out of memory|oom", re.IGNORECASE),
    "traceback": re.compile(r"traceback", re.IGNORECASE),
    "phase index error": re.compile(r"phase index|phase.*error|index out of range", re.IGNORECASE),
    "observation shape error": re.compile(r"observation shape|shape mismatch|dimension mismatch", re.IGNORECASE),
    "action space error": re.compile(r"action space|invalid action", re.IGNORECASE),
    "reward shape error": re.compile(r"reward shape|reward.*error", re.IGNORECASE),
    "behavior_data error": re.compile(r"behavior_data.*error|behavior.*exception", re.IGNORECASE),
}


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def as_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def mean(values: Iterable[float]) -> float:
    xs = [as_float(v) for v in values]
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.mean(xs)) if xs else math.nan


def std(values: Iterable[float]) -> float:
    xs = [as_float(v) for v in values]
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def pct_improvement(method: float, baseline: float, metric: str) -> float:
    if math.isnan(method) or math.isnan(baseline) or baseline == 0:
        return math.nan
    if LOWER_IS_BETTER[metric]:
        return (baseline - method) / abs(baseline) * 100.0
    return (method - baseline) / abs(baseline) * 100.0


def markdown_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_No rows._"
    display = df.head(max_rows).copy()
    for col in display.columns:
        display[col] = display[col].map(lambda v: "" if pd.isna(v) else str(v))
    headers = [str(c) for c in display.columns]
    values = display.values.tolist()
    widths = [max(len(headers[i]), *(len(str(row[i])) for row in values)) for i in range(len(headers))]
    out = [
        "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    out.extend("| " + " | ".join(str(row[i]).ljust(widths[i]) for i in range(len(headers))) + " |" for row in values)
    if len(df) > max_rows:
        out.append(f"\n_Showing first {max_rows} of {len(df)} rows._")
    return "\n".join(out)


def resolve_log_path(path_text: str, prefix: str) -> Path:
    path = Path(str(path_text))
    if path.exists():
        return path
    candidate = LOG_DIR / f"{prefix}.log"
    return candidate


def parse_log(log_path: Path) -> tuple[Dict[str, float], pd.DataFrame, Dict[str, bool], Dict[str, object]]:
    text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""
    rows: List[Dict[str, float]] = []
    pending_step: Dict[str, float] | None = None
    for line in text.splitlines():
        sm = STEP_RE.search(line)
        if sm:
            pending_step = {k: float(v) for k, v in sm.groupdict().items()}
            continue
        em = EPISODE_RE.search(line)
        if em:
            row: Dict[str, float] = {
                "episode": int(em.group("episode")),
                "episode_total": int(em.group("total")),
                "travel_time": float(em.group("travel_time")),
            }
            if pending_step:
                row.update(pending_step)
                pending_step = None
            rows.append(row)
    episode_df = pd.DataFrame(rows)
    if not episode_df.empty:
        final = episode_df.sort_values("episode").iloc[-1]
        metrics = {metric: as_float(final.get(metric)) for metric in ["travel_time", "queue", "delay", "throughput", "reward"]}
    else:
        metrics = {metric: math.nan for metric in ["travel_time", "queue", "delay", "throughput", "reward"]}
    flags = {name: bool(pattern.search(text)) for name, pattern in ERROR_PATTERNS.items()}
    flags["episode_200_seen"] = bool((episode_df.get("episode", pd.Series(dtype=int)) == 200).any()) if not episode_df.empty else False
    flags["test_step_seen"] = bool(STEP_RE.search(text))
    flags["device_cuda_seen"] = "device=cuda" in text
    flags["only_signal_control_seen"] = "only_signal_control=True" in text
    flags["disable_route_guidance_seen"] = "disable_route_guidance=True" in text
    info = {
        "episode_count": int(len(episode_df)),
        "last_episode": int(episode_df["episode"].max()) if not episode_df.empty else 0,
        "metrics_source": "episode_200_step3600" if flags["episode_200_seen"] else "last_available_episode",
    }
    return metrics, episode_df, flags, info


def build_integrity_and_summary() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    status = pd.read_csv(STATUS_FILE, dtype=str, encoding="utf-8-sig").fillna("")
    status["seed"] = status["seed"].astype(str)
    status["method"] = status["config"].map(METHOD_MAP).fillna(status["config"])
    integrity_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    episode_tables: Dict[str, pd.DataFrame] = {}

    for _, row in status.iterrows():
        prefix = row["prefix"]
        log_path = resolve_log_path(row.get("log_path", ""), prefix)
        output_dir = Path(row.get("output_dir", ""))
        metrics, episode_df, flags, info = parse_log(log_path)
        if not episode_df.empty:
            episode_df = episode_df.copy()
            episode_df["method"] = row["method"]
            episode_df["config"] = row["config"]
            episode_df["seed"] = row["seed"]
            episode_df["prefix"] = prefix
            episode_tables[prefix] = episode_df
        error_any = any(flags[name] for name in ERROR_PATTERNS)
        integrity_rows.append(
            {
                "experiment_id": row["experiment_id"],
                "method": row["method"],
                "config": row["config"],
                "seed": row["seed"],
                "prefix": prefix,
                "status": row["status"],
                "log_path": rel(log_path),
                "log_exists": log_path.exists(),
                "output_dir": row.get("output_dir", ""),
                "output_dir_recorded": bool(row.get("output_dir", "")),
                "episode_200_seen": flags["episode_200_seen"],
                "last_episode": info["last_episode"],
                "test_seen": flags["test_step_seen"],
                "error_found": error_any,
                **{k.replace(" ", "_").replace("/", "_").lower(): v for k, v in flags.items() if k in ERROR_PATTERNS},
                "device_cuda_seen": flags["device_cuda_seen"],
                "only_signal_control_seen": flags["only_signal_control_seen"],
                "disable_route_guidance_seen": flags["disable_route_guidance_seen"],
            }
        )
        notes = []
        if not flags["episode_200_seen"]:
            notes.append("episode_200_missing")
        if error_any:
            notes.append("error_pattern_found")
        notes.append(info["metrics_source"])
        summary_rows.append(
            {
                "method": row["method"],
                "config": row["config"],
                "seed": row["seed"],
                "travel_time": metrics["travel_time"],
                "queue": metrics["queue"],
                "delay": metrics["delay"],
                "throughput": metrics["throughput"],
                "reward_if_available": metrics["reward"],
                "average_waiting_time": "UNAVAILABLE_IN_LOG",
                "number_of_stops": "UNAVAILABLE_IN_LOG",
                "status": row["status"],
                "notes": ";".join(notes),
                "prefix": prefix,
                "log_path": rel(log_path),
            }
        )
    integrity = pd.DataFrame(integrity_rows)
    summary = pd.DataFrame(summary_rows)
    return status, integrity, summary, episode_tables


def check_integrity(status: pd.DataFrame, integrity: pd.DataFrame) -> tuple[bool, str]:
    issues: List[str] = []
    if len(status) != 18:
        issues.append(f"Expected 18 status rows, found {len(status)}.")
    config_seed = status.groupby(["config", "seed"]).size()
    if (config_seed != 1).any() or len(config_seed) != 18:
        issues.append("Config × seed grid is not exactly 6 × 3.")
    counts = status["status"].value_counts().to_dict()
    if counts.get("COMPLETED", 0) != 18:
        issues.append(f"COMPLETED count is {counts.get('COMPLETED', 0)}, expected 18.")
    for bad_status in ["FAILED", "RUNNING", "PENDING", "PENDING_RETRY", "PAUSED_USER_SHUTDOWN"]:
        if counts.get(bad_status, 0):
            issues.append(f"{bad_status} count is {counts.get(bad_status, 0)}, expected 0.")
    required_checks = [
        ("log_exists", "missing logs"),
        ("output_dir_recorded", "missing output_dir records"),
        ("episode_200_seen", "missing episode 200"),
        ("test_seen", "missing step/test metrics"),
    ]
    for col, label in required_checks:
        bad = integrity[~integrity[col].astype(bool)]
        if not bad.empty:
            issues.append(f"{label}: {', '.join(bad['prefix'].astype(str).tolist())}")
    error_cols = [c for c in integrity.columns if c.endswith("_error") or c in {"killed", "typeerror", "traceback", "cuda_oom"}]
    bad_errors = []
    for col in error_cols:
        if col in integrity.columns:
            bad = integrity[integrity[col].astype(bool)]
            if not bad.empty:
                bad_errors.append(f"{col}: {', '.join(bad['prefix'].astype(str).tolist())}")
    issues.extend(bad_errors)
    text = [
        "# 7F Run Integrity Check",
        "",
        f"- Status file: `{rel(STATUS_FILE)}`",
        f"- Total rows: {len(status)}",
        f"- Status counts: {counts}",
        f"- Expected methods: {', '.join(METHOD_ORDER)}",
        f"- Expected seeds: {', '.join(EXPECTED_SEEDS)}",
        "",
        "## Per-Run Check",
        markdown_table(
            integrity[
                [
                    "method",
                    "seed",
                    "status",
                    "log_exists",
                    "episode_200_seen",
                    "last_episode",
                    "test_seen",
                    "error_found",
                    "device_cuda_seen",
                ]
            ]
        ),
        "",
        "## Decision",
        "PASS" if not issues else "FAIL",
    ]
    if issues:
        text.extend(["", "## Issues", *[f"- {issue}" for issue in issues]])
    return not issues, "\n".join(text)


def build_mean_std(summary: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for method in METHOD_ORDER:
        group = summary[summary["method"] == method]
        row: Dict[str, object] = {"method": method, "n_seeds": int(group["seed"].nunique())}
        for metric in MAIN_METRICS + ["reward_if_available"]:
            row[f"{metric}_mean"] = mean(group[metric])
            row[f"{metric}_std"] = std(group[metric])
            row[f"{metric}_min"] = float(pd.to_numeric(group[metric], errors="coerce").min())
            row[f"{metric}_max"] = float(pd.to_numeric(group[metric], errors="coerce").max())
        row["average_waiting_time_mean"] = "UNAVAILABLE_IN_LOG"
        row["number_of_stops_mean"] = "UNAVAILABLE_IN_LOG"
        row["notes"] = "OK"
        rows.append(row)
    mean_df = pd.DataFrame(rows)
    rank_score = np.zeros(len(mean_df), dtype=float)
    for metric in MAIN_METRICS:
        rank_col = f"{metric}_rank"
        mean_col = f"{metric}_mean"
        mean_df[rank_col] = mean_df[mean_col].rank(method="min", ascending=LOWER_IS_BETTER[metric])
        vals = pd.to_numeric(mean_df[mean_col], errors="coerce")
        if vals.max() == vals.min():
            norm = pd.Series(np.ones(len(vals)), index=vals.index)
        elif LOWER_IS_BETTER[metric]:
            norm = (vals.max() - vals) / (vals.max() - vals.min())
        else:
            norm = (vals - vals.min()) / (vals.max() - vals.min())
        rank_score += norm.fillna(0).to_numpy()
    mean_df["main_metric_score"] = rank_score / len(MAIN_METRICS)
    mean_df["rank_by_main_metrics"] = mean_df["main_metric_score"].rank(method="min", ascending=False).astype(int)
    return mean_df.sort_values("rank_by_main_metrics")


def build_ranking(mean_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["method"]
    for metric in MAIN_METRICS:
        cols.extend([f"{metric}_mean", f"{metric}_rank"])
    cols.extend(["main_metric_score", "rank_by_main_metrics"])
    out = mean_df[cols].copy()
    out["rank_note"] = out["method"].map(lambda m: "reward excluded from ranking")
    return out.sort_values("rank_by_main_metrics")


def gain_records(summary: pd.DataFrame, method: str, baseline: str, comparison: str) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    left = summary[summary["method"] == method].set_index("seed")
    right = summary[summary["method"] == baseline].set_index("seed")
    for seed in sorted(set(left.index) & set(right.index), key=str):
        row: Dict[str, object] = {"comparison": comparison, "method": method, "baseline": baseline, "seed": seed}
        wins = 0
        for metric in MAIN_METRICS:
            value = pct_improvement(as_float(left.loc[seed, metric]), as_float(right.loc[seed, metric]), metric)
            row[f"{metric}_improvement_pct"] = value
            if not math.isnan(value) and value > 0:
                wins += 1
        row["main_metric_win_count"] = wins
        records.append(row)
    return pd.DataFrame(records)


def summarize_gain(gain_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for comparison, group in gain_df.groupby("comparison", sort=False):
        row = {"comparison": comparison, "n_seeds": int(group["seed"].nunique())}
        for metric in MAIN_METRICS:
            col = f"{metric}_improvement_pct"
            vals = pd.to_numeric(group[col], errors="coerce")
            row[f"{metric}_mean_improvement_pct"] = float(vals.mean())
            row[f"{metric}_std_improvement_pct"] = float(vals.std(ddof=1)) if len(vals.dropna()) > 1 else 0.0
            row[f"{metric}_seeds_improved"] = int((vals > 0).sum())
            row[f"{metric}_all_3_improved"] = int((vals > 0).sum()) == 3
            row[f"{metric}_mean_ge_0_5pct"] = float(vals.mean()) >= 0.5
        rows.append(row)
    return pd.DataFrame(rows)


def write_ablation(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    gains = pd.concat(
        [
            gain_records(summary, "PPO+Concat-BS", "PPO", "PPO+Concat-BS vs PPO"),
            gain_records(summary, "PPO+Gate", "PPO+Concat-BS", "PPO+Gate vs PPO+Concat-BS"),
            gain_records(summary, "PPO+Gate", "PPO", "PPO+Gate vs PPO"),
        ],
        ignore_index=True,
    )
    gain_summary = summarize_gain(gains)
    lines = [
        "# Ablation Interpretation",
        "",
        "Improvement uses lower-is-better formulas for travel_time, queue, and delay; throughput uses higher-is-better. Reward is excluded.",
        "",
        markdown_table(gain_summary.round(4)),
        "",
    ]
    gate_vs_concat = gain_summary[gain_summary["comparison"] == "PPO+Gate vs PPO+Concat-BS"]
    if not gate_vs_concat.empty:
        positives = [
            metric
            for metric in MAIN_METRICS
            if as_float(gate_vs_concat.iloc[0][f"{metric}_mean_improvement_pct"]) >= 0.5
        ]
        if positives:
            lines.append(f"PPO+Gate shows >=0.5% mean improvement over PPO+Concat-BS on: {', '.join(positives)}.")
        else:
            lines.append("PPO+Gate does not show >=0.5% mean improvement over PPO+Concat-BS on the main metrics; gate-specific gain should not be overstated.")
    return gains, gain_summary, "\n".join(lines)


def write_placebo(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    gains = pd.concat(
        [
            gain_records(summary, "PPO+Gate", "PPO+Gate Random-BS", "PPO+Gate vs Random-BS"),
            gain_records(summary, "PPO+Gate", "PPO+Gate Time-Shift-BS", "PPO+Gate vs Time-Shift-BS"),
            gain_records(summary, "PPO+Gate", "PPO+Gate Space-Shuffle-BS", "PPO+Gate vs Space-Shuffle-BS"),
        ],
        ignore_index=True,
    )
    gain_summary = summarize_gain(gains)
    outperformed_placebos = 0
    for _, row in gain_summary.iterrows():
        metric_wins = sum(as_float(row[f"{m}_mean_improvement_pct"]) > 0 for m in MAIN_METRICS)
        if metric_wins >= 2:
            outperformed_placebos += 1
    lines = [
        "# Placebo Interpretation",
        "",
        "Positive values mean real PPO+Gate is better than the placebo on that metric. Reward is excluded.",
        "",
        markdown_table(gain_summary.round(4)),
        "",
        f"Real PPO+Gate is better than at least two main metrics in {outperformed_placebos}/3 placebo comparisons.",
    ]
    if outperformed_placebos >= 2:
        lines.append("This supports a cautious claim that the real behavior state contains useful signal beyond at least two perturbation controls.")
    else:
        lines.append("Placebo evidence is weak or mixed; do not claim that the real behavior state is clearly superior to all perturbations.")
    return gains, gain_summary, "\n".join(lines)


def sample_or_aggregate_csv(path: Path, chunksize: int = 250_000) -> dict:
    if not path.exists():
        return {"exists": False}
    info: Dict[str, object] = {
        "exists": True,
        "rows": 0,
        "usable_rows": 0,
        "nonstandard_rows": 0,
        "columns": "",
    }
    numeric_sums: Dict[str, float] = defaultdict(float)
    numeric_counts: Dict[str, int] = defaultdict(int)
    numeric_mins: Dict[str, float] = {}
    numeric_maxs: Dict[str, float] = {}
    value_counts: Dict[str, Counter] = defaultdict(Counter)
    first_cols: list[str] | None = None
    try:
        for chunk in pd.read_csv(path, chunksize=chunksize, on_bad_lines="skip"):
            info["rows"] = int(info["rows"]) + len(chunk)
            if first_cols is None:
                first_cols = list(chunk.columns)
            work_chunk = chunk
            if "algorithm" in chunk.columns:
                valid_algo = chunk["algorithm"].astype(str).eq("bcg_ppo")
                info["nonstandard_rows"] = int(info["nonstandard_rows"]) + int((~valid_algo).sum())
                work_chunk = chunk.loc[valid_algo].copy()
            info["usable_rows"] = int(info["usable_rows"]) + len(work_chunk)
            if work_chunk.empty:
                continue
            for col in work_chunk.columns:
                lower = col.lower()
                if any(key in lower for key in ["gate", "entropy", "aggressive", "trip", "queue", "delay", "reward", "phase", "action", "switch"]):
                    vals = pd.to_numeric(work_chunk[col], errors="coerce")
                    valid = vals.dropna()
                    if not valid.empty:
                        numeric_sums[col] += float(valid.sum())
                        numeric_counts[col] += int(valid.count())
                        numeric_mins[col] = min(numeric_mins.get(col, float(valid.min())), float(valid.min()))
                        numeric_maxs[col] = max(numeric_maxs.get(col, float(valid.max())), float(valid.max()))
                if lower in {
                    "method",
                    "config",
                    "prefix",
                    "algorithm",
                    "perturbation",
                    "perturbation_type",
                    "perturbation_mode",
                    "intersection_id",
                    "is_perturbed",
                    "selected_phase",
                    "original_intersection",
                    "used_intersection",
                }:
                    value_counts[col].update(work_chunk[col].astype(str).value_counts().head(20).to_dict())
    except Exception as exc:
        info["read_error"] = str(exc)
    info["columns"] = ",".join(first_cols or [])
    info["numeric"] = {
        col: {
            "mean": numeric_sums[col] / numeric_counts[col],
            "min": numeric_mins[col],
            "max": numeric_maxs[col],
            "count": numeric_counts[col],
        }
        for col in numeric_counts
    }
    info["value_counts"] = {col: dict(counter.most_common(20)) for col, counter in value_counts.items()}
    return info


def mechanism_diagnostics() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    files = {
        "gate": DIAG_DIR / "gate_diagnostics.csv",
        "action": DIAG_DIR / "action_diagnostics.csv",
        "perturbation": DIAG_DIR / "perturbation_diagnostics.csv",
        "intersection": DIAG_DIR / "intersection_metric_diagnostics.csv",
        "graph_attention": DIAG_DIR / "graph_attention_diagnostics.csv",
    }
    summaries = {name: sample_or_aggregate_csv(path) for name, path in files.items() if name != "graph_attention"}
    graph_note = "GRAPH_DISABLED_BY_DESIGN" if not files["graph_attention"].exists() else rel(files["graph_attention"])

    def numeric_table(name: str) -> pd.DataFrame:
        data = summaries.get(name, {}).get("numeric", {})
        return pd.DataFrame(
            [{"source": name, "summary_type": "numeric", "metric": k, **v} for k, v in data.items()]
        )

    def value_table(name: str) -> pd.DataFrame:
        data = summaries.get(name, {}).get("value_counts", {})
        rows: list[dict[str, object]] = []
        for field, counts in data.items():
            for value, count in counts.items():
                rows.append(
                    {
                        "source": name,
                        "summary_type": "value_count",
                        "metric": field,
                        "value": value,
                        "count": count,
                    }
                )
        return pd.DataFrame(rows)

    def combine_summary(name: str) -> pd.DataFrame:
        tables = [numeric_table(name), value_table(name)]
        tables = [table for table in tables if not table.empty]
        return pd.concat(tables, ignore_index=True, sort=False) if tables else pd.DataFrame()

    gate_summary = combine_summary("gate")
    action_summary = combine_summary("action")
    perturb_summary = combine_summary("perturbation")
    inter_summary = combine_summary("intersection")
    lines = [
        "# Mechanism Diagnostics Summary",
        "",
        f"- Diagnostics directory: `{rel(DIAG_DIR)}`",
        f"- Graph attention: {graph_note}",
        "",
        "## Availability",
    ]
    for name, info in summaries.items():
        if not info.get("exists"):
            lines.append(f"- {name}: UNAVAILABLE_IN_LOG")
        elif info.get("read_error"):
            lines.append(f"- {name}: read error: {info['read_error']}")
        else:
            lines.append(
                f"- {name}: rows={info.get('rows')}, usable_rows={info.get('usable_rows')}, "
                f"nonstandard_rows_excluded={info.get('nonstandard_rows')}, columns={info.get('columns')}"
            )
            if info.get("value_counts"):
                counted = ", ".join(sorted(info["value_counts"].keys()))
                lines.append(f"  - categorical summaries: {counted}")
    lines.extend(
        [
            "",
            "## Cautious Findings",
            "- Gate/action/perturbation conclusions are based on logged diagnostics only.",
            "- If gate-related numeric columns have nonzero min-max ranges, gate is not constant in the logged data.",
            "- Placebo perturbation validity should be read from perturbation diagnostics and placebo metric comparison together.",
            "- Fallback behavior and default-state effects are reported only when corresponding columns are present.",
        ]
    )
    if not gate_summary.empty:
        variable_gate = gate_summary[(gate_summary["metric"].str.contains("gate", case=False, na=False)) & (gate_summary["max"] > gate_summary["min"])]
        if not variable_gate.empty:
            lines.append("- PPO+Gate generated non-constant gate values in the logged diagnostics.")
        else:
            lines.append("- Gate columns were not variable or not identifiable; do not claim adaptive gating from this log alone.")
    return summaries, gate_summary, action_summary, perturb_summary, inter_summary, "\n".join(lines)


def load_existing_formal() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    by_seed = FINAL_RESULTS_DIR / "final_summary_by_seed.csv"
    mean_std = FINAL_RESULTS_DIR / "final_summary_mean_std.csv"
    ranking = FINAL_RESULTS_DIR / "final_main_metric_ranking.csv"
    return (
        pd.read_csv(by_seed) if by_seed.exists() else pd.DataFrame(),
        pd.read_csv(mean_std) if mean_std.exists() else pd.DataFrame(),
        pd.read_csv(ranking) if ranking.exists() else pd.DataFrame(),
    )


def formal_comparison(summary: pd.DataFrame, mean_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    old_by_seed, old_mean, _ = load_existing_formal()
    new_by_seed = summary.copy()
    new_by_seed["source"] = "7E_BG_PPO_200ep"
    old_rows: List[Dict[str, object]] = []
    if not old_by_seed.empty:
        for _, row in old_by_seed.iterrows():
            old_rows.append(
                {
                    "source": "existing_final_200ep",
                    "method": row.get("experiment_name", row.get("Method", row.get("method", ""))),
                    "config": row.get("config", ""),
                    "seed": str(row.get("seed", "")),
                    "travel_time": row.get("average_travel_time", row.get("travel_time", math.nan)),
                    "queue": row.get("average_queue_length", row.get("queue", math.nan)),
                    "delay": row.get("average_delay", row.get("delay", math.nan)),
                    "throughput": row.get("throughput", math.nan),
                    "reward_if_available": row.get("average_reward", math.nan),
                    "status": row.get("status", ""),
                    "notes": "existing formal 200ep; config equivalence not assumed",
                }
            )
    combined = pd.concat([pd.DataFrame(old_rows), new_by_seed], ignore_index=True, sort=False)

    mean_rows: List[Dict[str, object]] = []
    for (source, method), group in combined.groupby(["source", "method"], dropna=False):
        row = {"source": source, "method": method, "n_seeds": int(group["seed"].nunique())}
        for metric in MAIN_METRICS + ["reward_if_available"]:
            row[f"{metric}_mean"] = mean(group[metric])
            row[f"{metric}_std"] = std(group[metric])
        row["version_note"] = "DIFFERENT_RUN_VERSION unless config audit confirms equivalence"
        mean_rows.append(row)
    comp_mean = pd.DataFrame(mean_rows)
    if comp_mean.empty:
        ranking = pd.DataFrame()
    else:
        score = np.zeros(len(comp_mean), dtype=float)
        for metric in MAIN_METRICS:
            vals = pd.to_numeric(comp_mean[f"{metric}_mean"], errors="coerce")
            if vals.max() == vals.min():
                norm = pd.Series(np.ones(len(vals)), index=vals.index)
            elif LOWER_IS_BETTER[metric]:
                norm = (vals.max() - vals) / (vals.max() - vals.min())
            else:
                norm = (vals - vals.min()) / (vals.max() - vals.min())
            comp_mean[f"{metric}_rank"] = vals.rank(method="min", ascending=LOWER_IS_BETTER[metric])
            score += norm.fillna(0).to_numpy()
        comp_mean["main_metric_score"] = score / len(MAIN_METRICS)
        comp_mean["main_rank"] = comp_mean["main_metric_score"].rank(method="min", ascending=False).astype(int)
        ranking = comp_mean.sort_values("main_rank")
    gate_row = ranking[ranking["method"] == "PPO+Gate"] if not ranking.empty else pd.DataFrame()
    lines = [
        "# Formal Comparison with Existing 200ep Baselines",
        "",
        "Reward is excluded from ranking. Existing PPO/IPPO and PPO/IPPO+BS are not automatically merged with 7E PPO variants; they are marked as potentially different run versions unless configs are audited.",
        "",
        markdown_table(ranking[["source", "method", "n_seeds", "travel_time_mean", "queue_mean", "delay_mean", "throughput_mean", "main_rank"]].round(4) if not ranking.empty else ranking),
        "",
    ]
    if not gate_row.empty:
        lines.append(f"PPO+Gate formal comparison rank: {int(gate_row.iloc[0]['main_rank'])}. This should be interpreted against strong baselines without using reward as a main ranking metric.")
    return combined, comp_mean, ranking, "\n".join(lines)


def seed_robustness(summary: pd.DataFrame, mean_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    rows: List[Dict[str, object]] = []
    for method, group in summary.groupby("method", sort=False):
        row = {"method": method, "n_seeds": int(group["seed"].nunique())}
        for metric in MAIN_METRICS:
            vals = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals.dropna()) > 1 else 0.0
            row[f"{metric}_cv"] = abs(row[f"{metric}_std"] / row[f"{metric}_mean"]) if row[f"{metric}_mean"] else math.nan
            row[f"{metric}_best_seed"] = group.loc[vals.idxmin() if LOWER_IS_BETTER[metric] else vals.idxmax(), "seed"] if not vals.dropna().empty else ""
            row[f"{metric}_worst_seed"] = group.loc[vals.idxmax() if LOWER_IS_BETTER[metric] else vals.idxmin(), "seed"] if not vals.dropna().empty else ""
        rows.append(row)
    robust = pd.DataFrame(rows)
    text = "\n".join(
        [
            "# Seed Robustness Interpretation",
            "",
            "n=3 seeds provides limited statistical power. Use paired wins, mean/std, and CV as descriptive evidence rather than significance claims.",
            "",
            markdown_table(robust.round(5)),
        ]
    )
    return robust, text


def plot_main_metrics(mean_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_df = mean_df.set_index("method").loc[METHOD_ORDER].reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    axes = axes.ravel()
    short_names = ["PPO", "PPO+Concat", "PPO+Gate", "Random", "Time-shift", "Space-shuffle"]
    for ax, metric in zip(axes, MAIN_METRICS):
        means = plot_df[f"{metric}_mean"]
        errs = plot_df[f"{metric}_std"]
        ax.bar(short_names, means, yerr=errs, color="#4C78A8", edgecolor="black", linewidth=0.5, capsize=3)
        ax.set_title(f"{METRIC_LABELS[metric]} (n=3)")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "fig_7f_bg_main_metrics_bar")


def plot_gain(gain_summary: pd.DataFrame, name: str, title: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if gain_summary.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 5), dpi=160)
    x = np.arange(len(gain_summary))
    width = 0.18
    for idx, metric in enumerate(MAIN_METRICS):
        ax.bar(x + (idx - 1.5) * width, gain_summary[f"{metric}_mean_improvement_pct"], width, label=METRIC_LABELS[metric])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(gain_summary["comparison"], rotation=20, ha="right")
    ax.set_ylabel("Mean improvement (%)")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=4)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, name)


def plot_seed_stability(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    axes = axes.ravel()
    short = {
        "PPO": "PPO",
        "PPO+Concat-BS": "Concat",
        "PPO+Gate": "Gate",
        "PPO+Gate Random-BS": "Random",
        "PPO+Gate Time-Shift-BS": "Time",
        "PPO+Gate Space-Shuffle-BS": "Space",
    }
    for ax, metric in zip(axes, MAIN_METRICS):
        data = [pd.to_numeric(summary[summary["method"] == m][metric], errors="coerce").dropna().values for m in METHOD_ORDER]
        ax.boxplot(data, labels=[short[m] for m in METHOD_ORDER], patch_artist=True)
        ax.set_title(f"{METRIC_LABELS[metric]} seed stability")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "fig_7f_seed_stability")


def plot_numeric_distribution(df: pd.DataFrame, name: str, title: str) -> None:
    if df.empty:
        return
    if "summary_type" in df.columns:
        df = df[df["summary_type"].eq("numeric")].copy()
    df = df[pd.to_numeric(df.get("mean"), errors="coerce").notna()].copy()
    if df.empty:
        return
    subset = df[df["metric"].str.contains("gate|action|phase", case=False, na=False)].head(12)
    if subset.empty:
        subset = df.head(12)
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    ax.bar(subset["metric"], subset["mean"], color="#59A14F", edgecolor="black", linewidth=0.5)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, name)


def plot_formal_comparison(ranking: pd.DataFrame) -> None:
    if ranking.empty:
        return
    preferred = [
        "PPO+Gate",
        "PPO/IPPO+BS",
        "PPO/IPPO",
        "DQN+BS",
        "PressLight",
        "PressLight+BS",
    ]
    plot_df = ranking[ranking["method"].isin(preferred)].copy()
    if plot_df.empty:
        plot_df = ranking.head(8).copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    axes = axes.ravel()
    for ax, metric in zip(axes, MAIN_METRICS):
        ax.bar(plot_df["method"], plot_df[f"{metric}_mean"], color="#F28E2B", edgecolor="black", linewidth=0.5)
        ax.set_title(f"{METRIC_LABELS[metric]} comparison")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "fig_7f_formal_comparison_with_existing_baselines")


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=300 if ext == "png" else None)
    plt.close(fig)


def write_overview_excel(
    integrity: pd.DataFrame,
    summary: pd.DataFrame,
    mean_df: pd.DataFrame,
    ranking: pd.DataFrame,
    ablation: pd.DataFrame,
    ablation_summary: pd.DataFrame,
    placebo: pd.DataFrame,
    placebo_summary: pd.DataFrame,
    formal_comp: pd.DataFrame,
    formal_comp_mean: pd.DataFrame,
    formal_ranking: pd.DataFrame,
    robust: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(SUMMARY_DIR / "bg_ppo_200ep_overview.xlsx") as writer:
        integrity.to_excel(writer, sheet_name="integrity", index=False)
        summary.to_excel(writer, sheet_name="summary_by_seed", index=False)
        mean_df.to_excel(writer, sheet_name="summary_mean_std", index=False)
        ranking.to_excel(writer, sheet_name="ranking", index=False)
        ablation.to_excel(writer, sheet_name="ablation_by_seed", index=False)
        ablation_summary.to_excel(writer, sheet_name="ablation_mean_std", index=False)
        placebo.to_excel(writer, sheet_name="placebo_by_seed", index=False)
        placebo_summary.to_excel(writer, sheet_name="placebo_mean_std", index=False)
        formal_comp.to_excel(writer, sheet_name="formal_comparison", index=False)
        formal_comp_mean.to_excel(writer, sheet_name="formal_mean_std", index=False)
        formal_ranking.to_excel(writer, sheet_name="formal_ranking", index=False)
        robust.to_excel(writer, sheet_name="seed_robustness", index=False)


def prohibited_wording_check(paths: Sequence[Path]) -> str:
    patterns = [
        "显著优于所有方法",
        "全面碾压",
        "绝对最优",
        "证明算法先进性",
        "state-of-the-art",
        "reward 主排名",
        "waiting_time 改善",
        "stops 改善",
        "删除异常 seed",
        "忽略 placebo",
        "伪造训练曲线",
        "Graph 有效",
        "Confidence 有效",
        "BCG-PPO Full 是主方法",
        "50ep 结果作为最终结论",
    ]
    hits: List[str] = []
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in patterns:
            if pat.lower() in text.lower():
                hits.append(f"- `{rel(path)}` contains prohibited wording: {pat}")
    result = "PASS" if not hits else "FAIL"
    return "\n".join(["# Prohibited Wording Check", "", f"Result: {result}", "", *(hits or ["No prohibited wording found."])])


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    status, integrity, summary, episode_tables = build_integrity_and_summary()
    ok, integrity_report = check_integrity(status, integrity)
    integrity.to_csv(SUMMARY_DIR / "run_integrity_detail.csv", index=False)
    write_text(SUMMARY_DIR / "7f_run_integrity_check.md", integrity_report)
    if not ok:
        raise SystemExit("Integrity check failed; summary generation stopped. See 7f_run_integrity_check.md")

    summary = summary.sort_values(["config", "seed"])
    mean_df = build_mean_std(summary)
    ranking = build_ranking(mean_df)
    summary.to_csv(SUMMARY_DIR / "summary_by_seed.csv", index=False)
    mean_df.to_csv(SUMMARY_DIR / "summary_mean_std.csv", index=False)
    ranking.to_csv(SUMMARY_DIR / "main_metric_ranking.csv", index=False)

    ranking_text = "\n".join(
        [
            "# Main Metric Ranking Explanation",
            "",
            "Ranking uses travel_time, queue, delay, and throughput. Reward is excluded. Lower is better for travel_time, queue, and delay; higher is better for throughput.",
            "",
            markdown_table(ranking.round(5)),
            "",
            "n=3 seeds is not enough for strong significance claims. Use this as descriptive ranking only.",
        ]
    )
    write_text(SUMMARY_DIR / "main_metric_ranking_explanation.md", ranking_text)

    ablation, ablation_summary, ablation_text = write_ablation(summary)
    ablation.to_csv(SUMMARY_DIR / "ablation_gain_by_seed.csv", index=False)
    ablation_summary.to_csv(SUMMARY_DIR / "ablation_gain_mean_std.csv", index=False)
    write_text(SUMMARY_DIR / "ablation_interpretation.md", ablation_text)

    placebo, placebo_summary, placebo_text = write_placebo(summary)
    placebo.to_csv(SUMMARY_DIR / "placebo_effect_by_seed.csv", index=False)
    placebo_summary.to_csv(SUMMARY_DIR / "placebo_effect_mean_std.csv", index=False)
    write_text(SUMMARY_DIR / "placebo_interpretation.md", placebo_text)

    _, gate_summary, action_summary, perturb_summary, inter_summary, mechanism_text = mechanism_diagnostics()
    gate_summary.to_csv(SUMMARY_DIR / "gate_summary.csv", index=False)
    action_summary.to_csv(SUMMARY_DIR / "action_behavior_summary.csv", index=False)
    perturb_summary.to_csv(SUMMARY_DIR / "perturbation_verification_summary.csv", index=False)
    inter_summary.to_csv(SUMMARY_DIR / "intersection_metric_summary.csv", index=False)
    write_text(SUMMARY_DIR / "mechanism_diagnostics_summary.md", mechanism_text)

    formal_comp, formal_mean, formal_ranking, formal_text = formal_comparison(summary, mean_df)
    formal_comp.to_csv(SUMMARY_DIR / "formal_comparison_with_existing_200ep.csv", index=False)
    formal_mean.to_csv(SUMMARY_DIR / "formal_comparison_mean_std.csv", index=False)
    formal_ranking.to_csv(SUMMARY_DIR / "formal_comparison_ranking.csv", index=False)
    write_text(SUMMARY_DIR / "formal_comparison_interpretation.md", formal_text)

    robust, robust_text = seed_robustness(summary, mean_df)
    robust.to_csv(SUMMARY_DIR / "seed_robustness_analysis.csv", index=False)
    write_text(SUMMARY_DIR / "seed_robustness_interpretation.md", robust_text)

    plot_main_metrics(mean_df)
    plot_gain(ablation_summary, "fig_7f_ablation_gain", "Ablation gain, BG-PPO 200ep")
    plot_gain(placebo_summary, "fig_7f_placebo_effect", "Placebo effect, BG-PPO 200ep")
    plot_seed_stability(summary)
    plot_numeric_distribution(gate_summary, "fig_7f_gate_distribution", "Gate diagnostic summary")
    plot_numeric_distribution(action_summary, "fig_7f_action_distribution", "Action diagnostic summary")
    plot_formal_comparison(formal_ranking)

    write_overview_excel(
        integrity,
        summary,
        mean_df,
        ranking,
        ablation,
        ablation_summary,
        placebo,
        placebo_summary,
        formal_comp,
        formal_mean,
        formal_ranking,
        robust,
    )

    top = ranking.iloc[0]["method"] if not ranking.empty else "UNKNOWN"
    gate_rank = int(ranking[ranking["method"] == "PPO+Gate"]["rank_by_main_metrics"].iloc[0])
    placebo_support = "mixed"
    if not placebo_summary.empty:
        support_count = 0
        for _, row in placebo_summary.iterrows():
            if sum(as_float(row[f"{m}_mean_improvement_pct"]) > 0 for m in MAIN_METRICS) >= 2:
                support_count += 1
        placebo_support = f"{support_count}/3 placebo comparisons favor real PPO+Gate on at least two main metrics"
    recommendation = (
        "recommend_as_main_method"
        if gate_rank == 1 and (("2/3" in placebo_support) or ("3/3" in placebo_support))
        else "recommend_as_behavior_state_variant"
        if gate_rank <= 3
        else "need_more_experiments"
    )
    if gate_rank > 3:
        recommendation = "not_recommended_as_main_method"

    report = "\n".join(
        [
            "# BG-PPO 200ep Summary Report",
            "",
            "## 1. Experiment Completion",
            "18/18 Stage 7E BG-PPO 200ep runs completed with no FAILED/RUNNING/PENDING rows.",
            "",
            "## 2. Methods",
            "\n".join(f"- {m}" for m in METHOD_ORDER),
            "",
            "## 3. Main Results",
            markdown_table(mean_df[["method", "n_seeds", "travel_time_mean", "queue_mean", "delay_mean", "throughput_mean", "rank_by_main_metrics"]].round(5)),
            "",
            f"Top descriptive method by the four main metrics: {top}. PPO+Gate rank: {gate_rank}. Reward is excluded from ranking.",
            "",
            "## 4. Ablation Analysis",
            ablation_text,
            "",
            "## 5. Placebo Validation",
            placebo_text,
            "",
            "## 6. Mechanism Diagnostics",
            mechanism_text,
            "",
            "## 7. Comparison with Existing 200ep Baselines",
            formal_text,
            "",
            "## 8. Whether PPO+Gate Can Be the Paper's Main Method",
            f"Recommendation: `{recommendation}`.",
            "This is a descriptive decision under n=3 seeds and single-network evidence, not a statistical significance claim.",
            "",
            "## 9. Recommended Paper Framing",
            "If PPO+Gate is competitive and placebo evidence supports real behavior information, frame it as a behavior-gated state-enhancement method. If it improves PPO but not strong baselines, frame the paper around behavior-state augmentation and algorithm suitability rather than strongest algorithm claims.",
            "",
            "## 10. Risks and Caveats",
            "- Single road network.",
            "- n=3 seeds.",
            "- Behavior coverage and mapping uncertainty remain important.",
            "- Placebo controls may weaken or strengthen the behavior-state claim depending on observed metrics.",
            "- DQN+BS, PPO/IPPO+BS, and PressLight variants remain necessary external baselines.",
        ]
    )
    write_text(SUMMARY_DIR / "bg_ppo_200ep_summary_report.md", report)

    next_stage = "\n".join(
        [
            "# Next Stage Recommendation",
            "",
            f"Decision: `{recommendation}`.",
            "",
            f"- PPO+Gate main-metric rank: {gate_rank}",
            f"- Placebo support: {placebo_support}",
            "- Continue Part C only if the comparison and placebo evidence support a behavior-gated contribution.",
            "- Demand sensitivity: recommended if PPO+Gate is close to strong baselines but not robustly better.",
            "- Behavior coverage sensitivity: recommended because behavior subset coverage remains a known limitation.",
            "- Synthetic network: optional, useful for isolating mechanism but not a substitute for Changsha.",
            "- More seeds: recommended before strong claims.",
            "- Behavior mapping redesign: recommended if placebo evidence is weak.",
            "- Graph/Confidence mainline: delete or keep as future work unless separately validated.",
            "- Suggested method name: Behavior-Gated PPO for signal control.",
            "- Suggested title: Behavior-gated reinforcement learning for signal control under heterogeneous driving styles.",
            "- Boundary: do not claim universal superiority; report descriptive improvements and caveats.",
        ]
    )
    write_text(SUMMARY_DIR / "next_stage_recommendation.md", next_stage)

    report_paths = [
        SUMMARY_DIR / "main_metric_ranking_explanation.md",
        SUMMARY_DIR / "ablation_interpretation.md",
        SUMMARY_DIR / "placebo_interpretation.md",
        SUMMARY_DIR / "mechanism_diagnostics_summary.md",
        SUMMARY_DIR / "formal_comparison_interpretation.md",
        SUMMARY_DIR / "seed_robustness_interpretation.md",
        SUMMARY_DIR / "bg_ppo_200ep_summary_report.md",
        SUMMARY_DIR / "next_stage_recommendation.md",
    ]
    write_text(SUMMARY_DIR / "prohibited_wording_check.md", prohibited_wording_check(report_paths))

    print("7F summary generated")
    print(f"summary_by_seed={SUMMARY_DIR / 'summary_by_seed.csv'}")
    print(f"summary_mean_std={SUMMARY_DIR / 'summary_mean_std.csv'}")
    print(f"main_metric_ranking={SUMMARY_DIR / 'main_metric_ranking.csv'}")
    print(f"recommendation={recommendation}")


if __name__ == "__main__":
    main()
