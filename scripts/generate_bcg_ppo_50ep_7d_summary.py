"""Generate Stage 7D BCG-PPO 50ep screening summaries and diagnostics.

This script is intentionally read-only with respect to training artifacts. It
parses completed logs and diagnostics, then writes screening-level summaries,
figures, and reports. It does not launch training and does not modify algorithm,
action, reward, route, or environment logic.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary" / "bcg_ppo_50ep"
RUN_DIR = ROOT / "outputs" / "behavior_signal_bcg_ppo_50ep" / "changsha"
DIAG_DIR = RUN_DIR / "diagnostics"
FIG_DIR = SUMMARY_DIR / "figures"
STATUS_FILE = SUMMARY_DIR / "bcg_ppo_50ep_run_status.csv"

METHOD_MAP = {
    "exp_bcg_01_ppo_base": "PPO",
    "exp_bcg_02_ppo_concat_bs": "PPO+Concat-BS",
    "exp_bcg_03_ppo_gate": "PPO+Gate",
    "exp_bcg_04_ppo_gate_confidence": "PPO+Gate+Conf",
    "exp_bcg_05_ppo_graph_no_confidence": "PPO+Gate+Graph",
    "exp_bcg_06_bcg_ppo_full": "BCG-PPO Full",
    "exp_bcg_07_bcg_ppo_random_behavior": "BCG-PPO Random-BS",
    "exp_bcg_08_bcg_ppo_time_shift_behavior": "BCG-PPO Time-Shift-BS",
    "exp_bcg_09_bcg_ppo_space_shuffle_behavior": "BCG-PPO Space-Shuffle-BS",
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

FINAL_RE = re.compile(
    r"Final Travel Time is\s+(?P<travel_time>[-+0-9.eE]+),\s*"
    r"mean rewards:\s*(?P<reward>[-+0-9.eE]+),\s*"
    r"queue:\s*(?P<queue>[-+0-9.eE]+),\s*"
    r"delay:\s*(?P<delay>[-+0-9.eE]+),\s*"
    r"throughput:\s*(?P<throughput>[-+0-9.eE]+)",
    re.IGNORECASE,
)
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
    "killed": re.compile(r"\bkilled\b", re.IGNORECASE),
    "type_error": re.compile(r"typeerror", re.IGNORECASE),
    "traceback": re.compile(r"traceback", re.IGNORECASE),
    "cuda_oom": re.compile(r"cuda.*error|out of memory|oom", re.IGNORECASE),
    "phase_error": re.compile(r"phase index|phase.*error|index out of range", re.IGNORECASE),
    "shape_error": re.compile(r"observation shape|reward shape|shape mismatch|dimension mismatch", re.IGNORECASE),
    "action_error": re.compile(r"action space|invalid action", re.IGNORECASE),
    "reward_error": re.compile(r"reward.*error|reward.*shape", re.IGNORECASE),
    "behavior_error": re.compile(r"behavior_data.*error|behavior.*exception", re.IGNORECASE),
}


def clean_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def mean(values: Iterable[float]) -> float:
    xs = [clean_float(v) for v in values]
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.mean(xs)) if xs else math.nan


def std(values: Iterable[float]) -> float:
    xs = [clean_float(v) for v in values]
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def pct_improvement(method: float, baseline: float, metric: str) -> float:
    if math.isnan(method) or math.isnan(baseline) or baseline == 0:
        return math.nan
    if LOWER_IS_BETTER[metric]:
        return (baseline - method) / abs(baseline) * 100.0
    return (method - baseline) / abs(baseline) * 100.0


def rank_values(df: pd.DataFrame, metric: str) -> pd.Series:
    ascending = LOWER_IS_BETTER[metric]
    return df[metric].rank(method="min", ascending=ascending)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> str:
    """Render a compact markdown table without requiring optional tabulate."""
    if df.empty:
        return "_No rows._"
    display = df.copy()
    for col in display.columns:
        display[col] = display[col].map(lambda v: "" if pd.isna(v) else str(v))
    headers = [str(col) for col in display.columns]
    rows = display.values.tolist()
    widths = [
        max(len(headers[idx]), *(len(str(row[idx])) for row in rows))
        for idx in range(len(headers))
    ]
    header_line = "| " + " | ".join(headers[idx].ljust(widths[idx]) for idx in range(len(headers))) + " |"
    sep_line = "| " + " | ".join("-" * widths[idx] for idx in range(len(headers))) + " |"
    body = [
        "| " + " | ".join(str(row[idx]).ljust(widths[idx]) for idx in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body])


def read_status() -> pd.DataFrame:
    if not STATUS_FILE.exists():
        raise FileNotFoundError(f"Missing status file: {STATUS_FILE}")
    status = pd.read_csv(STATUS_FILE, dtype=str, encoding="utf-8-sig").fillna("")
    status["seed"] = status["seed"].astype(str)
    status["method"] = status["config"].map(METHOD_MAP).fillna(status["config"])
    return status


def resolve_log_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def parse_log(log_path: Path) -> tuple[Dict[str, float], pd.DataFrame, Dict[str, bool], Dict[str, object]]:
    text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""
    final_match = None
    step_records: List[Dict[str, float]] = []
    pending_step: Dict[str, float] | None = None
    for line in text.splitlines():
        fm = FINAL_RE.search(line)
        if fm:
            final_match = fm
        sm = STEP_RE.search(line)
        if sm:
            pending_step = {k: float(v) for k, v in sm.groupdict().items()}
            continue
        em = EPISODE_RE.search(line)
        if em:
            row = {
                "episode": int(em.group("episode")),
                "episode_total": int(em.group("total")),
                "travel_time": float(em.group("travel_time")),
            }
            if pending_step:
                row.update(pending_step)
                pending_step = None
            step_records.append(row)
    if final_match:
        metrics = {k: float(v) for k, v in final_match.groupdict().items()}
        notes = "final_test_metrics_from_log"
    elif step_records:
        last = step_records[-1]
        metrics = {m: clean_float(last.get(m)) for m in ["travel_time", "queue", "delay", "throughput", "reward"]}
        notes = "final_line_missing_using_last_episode"
    else:
        metrics = {m: math.nan for m in ["travel_time", "queue", "delay", "throughput", "reward"]}
        notes = "missing_metrics"
    flags = {name: bool(pattern.search(text)) for name, pattern in ERROR_PATTERNS.items()}
    flags["episode_50_seen"] = any(r.get("episode") == 50 and r.get("episode_total") == 50 for r in step_records)
    flags["final_line_seen"] = final_match is not None
    flags["device_cuda_seen"] = "device=cuda" in text
    flags["only_signal_control_seen"] = "only_signal_control=True" in text
    flags["disable_route_guidance_seen"] = "disable_route_guidance=True" in text
    info = {
        "notes": notes,
        "episode_count": len(step_records),
        "last_episode": max((r["episode"] for r in step_records), default=0),
    }
    return metrics, pd.DataFrame(step_records), flags, info


def build_integrity_and_summary(status: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    episode_frames: List[pd.DataFrame] = []
    for _, row in status.iterrows():
        log_path = resolve_log_path(row.get("log_path", ""))
        metrics, episodes, flags, info = parse_log(log_path)
        output_dir_value = str(row.get("output_dir", ""))
        summary = {
            "method": row["method"],
            "config": row["config"],
            "seed": row["seed"],
            "prefix": row["prefix"],
            "travel_time": metrics["travel_time"],
            "queue": metrics["queue"],
            "delay": metrics["delay"],
            "throughput": metrics["throughput"],
            "reward_if_available": metrics["reward"],
            "average_waiting_time": "UNAVAILABLE",
            "number_of_stops": "UNAVAILABLE",
            "status": row["status"],
            "log_path": rel(log_path),
            "output_dir": output_dir_value,
            "notes": info["notes"],
            "episode_count": info["episode_count"],
            "last_episode": info["last_episode"],
            **flags,
        }
        rows.append(summary)
        if not episodes.empty:
            episodes.insert(0, "method", row["method"])
            episodes.insert(1, "config", row["config"])
            episodes.insert(2, "seed", row["seed"])
            episodes.insert(3, "prefix", row["prefix"])
            episode_frames.append(episodes)
    by_seed = pd.DataFrame(rows)
    episode_df = pd.concat(episode_frames, ignore_index=True) if episode_frames else pd.DataFrame()

    def check(name: str, ok: bool, detail: str, severity: str = "FAIL") -> Dict[str, object]:
        return {"check": name, "status": "PASS" if ok else severity, "detail": detail}

    counts = status["status"].value_counts().to_dict()
    expected_pairs = {(c, s) for c in EXPECTED_CONFIGS for s in EXPECTED_SEEDS}
    observed_pairs = {(str(r["config"]), str(r["seed"])) for _, r in status.iterrows()}
    integrity = [
        check("row_count_27", len(status) == 27, f"rows={len(status)}"),
        check("nine_configs_three_seeds", observed_pairs == expected_pairs, f"missing={sorted(expected_pairs - observed_pairs)} extra={sorted(observed_pairs - expected_pairs)}"),
        check("completed_27", counts.get("COMPLETED", 0) + counts.get("COMPLETED_RECOVERED", 0) == 27, str(counts)),
        check("failed_0", counts.get("FAILED", 0) == 0 and counts.get("FAILED_NOT_READY", 0) == 0, str(counts)),
        check("running_0", counts.get("RUNNING", 0) == 0 and counts.get("RUNNING_VERIFIED", 0) == 0, str(counts)),
        check("pending_0", counts.get("PENDING", 0) == 0 and counts.get("PENDING_RETRY", 0) == 0, str(counts)),
        check("log_path_present", bool(status["log_path"].astype(str).str.len().min() > 0), "log_path column non-empty"),
        check("output_dir_present", bool(status["output_dir"].astype(str).str.len().min() > 0), "output_dir column non-empty"),
        check("result_log_exists", bool(by_seed["log_path"].map(lambda p: (ROOT / p).exists()).all()), "result file defined as completed run log"),
        check("episode_50_seen_all", bool(by_seed["episode_50_seen"].all()), f"missing={by_seed.loc[~by_seed['episode_50_seen'], 'prefix'].tolist()}"),
        check("final_test_metrics_all", bool(by_seed["final_line_seen"].all()), f"missing={by_seed.loc[~by_seed['final_line_seen'], 'prefix'].tolist()}"),
        check("no_killed", not bool(by_seed["killed"].any()), f"count={int(by_seed['killed'].sum())}"),
        check("no_type_error", not bool(by_seed["type_error"].any()), f"count={int(by_seed['type_error'].sum())}"),
        check("no_traceback", not bool(by_seed["traceback"].any()), f"count={int(by_seed['traceback'].sum())}"),
        check("no_cuda_oom", not bool(by_seed["cuda_oom"].any()), f"count={int(by_seed['cuda_oom'].sum())}"),
        check("no_phase_shape_action_reward_behavior_errors", not bool(by_seed[["phase_error", "shape_error", "action_error", "reward_error", "behavior_error"]].any().any()), "phase/shape/action/reward/behavior flags"),
        check("output_dir_exists", bool(by_seed["output_dir"].map(lambda p: (ROOT / p).exists()).all()), "some runners log only to shared logs; not required for metric extraction", "WARN"),
    ]
    integrity_df = pd.DataFrame(integrity)
    return integrity_df, by_seed, episode_df


def summarize_mean_std(by_seed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    for method in METHOD_ORDER:
        part = by_seed[by_seed["method"] == method]
        rec: Dict[str, object] = {"method": method, "n_seeds": len(part)}
        for metric in MAIN_METRICS:
            rec[f"{metric}_mean"] = mean(part[metric])
            rec[f"{metric}_std"] = std(part[metric])
        rec["reward_mean_if_available"] = mean(part["reward_if_available"])
        rec["reward_std_if_available"] = std(part["reward_if_available"])
        rec["notes"] = "50ep screening; reward not used for main ranking"
        rows.append(rec)
    mean_std = pd.DataFrame(rows)
    rank_df = mean_std[["method"]].copy()
    for metric in MAIN_METRICS:
        rank_df[f"{metric}_value"] = mean_std[f"{metric}_mean"]
        rank_df[f"{metric}_rank"] = rank_values(rank_df.rename(columns={f"{metric}_value": metric}), metric)
    rank_cols = [f"{m}_rank" for m in MAIN_METRICS]
    rank_df["composite_rank_score"] = rank_df[rank_cols].mean(axis=1)
    rank_df["main_metric_rank"] = rank_df["composite_rank_score"].rank(method="min", ascending=True).astype(int)
    rank_df = rank_df.sort_values(["main_metric_rank", "composite_rank_score", "method"]).reset_index(drop=True)
    rank_map = dict(zip(rank_df["method"], rank_df["main_metric_rank"]))
    mean_std["rank_by_main_metrics"] = mean_std["method"].map(rank_map)
    mean_std = mean_std.sort_values(["rank_by_main_metrics", "method"]).reset_index(drop=True)
    return mean_std, rank_df


def build_method_mapping() -> None:
    lines = ["# BCG-PPO 50ep Method Name Mapping", "", "| Config | Display name |", "|---|---|"]
    for config, method in METHOD_MAP.items():
        lines.append(f"| `{config}` | {method} |")
    write_text(SUMMARY_DIR / "method_name_mapping.md", "\n".join(lines))


def comparison_rows(by_seed: pd.DataFrame, comparisons: Sequence[tuple[str, str, str]], mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    for label, method, baseline in comparisons:
        for seed in EXPECTED_SEEDS:
            m = by_seed[(by_seed["method"] == method) & (by_seed["seed"].astype(str) == seed)]
            b = by_seed[(by_seed["method"] == baseline) & (by_seed["seed"].astype(str) == seed)]
            if m.empty or b.empty:
                continue
            mr, br = m.iloc[0], b.iloc[0]
            rec: Dict[str, object] = {"comparison": label, "method": method, "baseline": baseline, "seed": seed}
            wins = 0
            for metric in MAIN_METRICS:
                improvement = pct_improvement(clean_float(mr[metric]), clean_float(br[metric]), metric)
                rec[f"{metric}_improvement_pct"] = improvement
                rec[f"{metric}_improved"] = bool(improvement > 0) if not math.isnan(improvement) else False
                wins += int(rec[f"{metric}_improved"])
            rec["main_metrics_improved_count"] = wins
            rec["all_main_metrics_improved"] = wins == len(MAIN_METRICS)
            rows.append(rec)
    by_seed_gain = pd.DataFrame(rows)
    mean_rows: List[Dict[str, object]] = []
    if not by_seed_gain.empty:
        for label, part in by_seed_gain.groupby("comparison", sort=False):
            rec = {"comparison": label, "method": part["method"].iloc[0], "baseline": part["baseline"].iloc[0], "n_seeds": len(part)}
            for metric in MAIN_METRICS:
                vals = part[f"{metric}_improvement_pct"].astype(float)
                rec[f"{metric}_improvement_mean_pct"] = mean(vals)
                rec[f"{metric}_improvement_std_pct"] = std(vals)
                rec[f"{metric}_seeds_improved"] = int(part[f"{metric}_improved"].sum())
                rec[f"{metric}_all_3_seeds_improved"] = int(part[f"{metric}_improved"].sum()) == 3
            rec["screening_note"] = "50ep screening evidence; no statistical significance test"
            mean_rows.append(rec)
    return by_seed_gain, pd.DataFrame(mean_rows)


def summarize_csv_chunks(path: Path, usecols: list[str] | None = None, chunksize: int = 250_000):
    if not path.exists():
        return None
    return pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False)


def mechanism_diagnostics() -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}
    # Gate/confidence summary and samples for plotting.
    gate_path = DIAG_DIR / "gate_diagnostics.csv"
    gate_rows = []
    gate_sample = []
    gate_sample_rows = 0
    if gate_path.exists():
        for chunk in pd.read_csv(gate_path, chunksize=250_000, low_memory=False):
            for col in ["gate_mean", "gate_std", "confidence", "trip_count", "behavior_entropy"]:
                if col in chunk:
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            remaining_sample_rows = 120_000 - gate_sample_rows
            if remaining_sample_rows > 0 and len(chunk):
                sample = chunk.sample(min(len(chunk), remaining_sample_rows), random_state=7)
                gate_sample_rows += len(sample)
                gate_sample.append(sample)
            chunk["is_default_bool"] = chunk.get("is_default", False).astype(str).str.lower().isin(["true", "1"])
            for group_name, part in [("all", chunk), ("fallback", chunk[chunk["is_default_bool"]]), ("valid", chunk[~chunk["is_default_bool"]])]:
                if part.empty:
                    continue
                gate_rows.append(
                    {
                        "group": group_name,
                        "rows": len(part),
                        "gate_mean": part["gate_mean"].mean(),
                        "gate_std": part["gate_mean"].std(),
                        "gate_min": part["gate_mean"].min(),
                        "gate_max": part["gate_mean"].max(),
                        "confidence_mean": part["confidence"].mean(),
                        "confidence_min": part["confidence"].min(),
                        "confidence_max": part["confidence"].max(),
                        "entropy_mean": part["behavior_entropy"].mean() if "behavior_entropy" in part else math.nan,
                    }
                )
        gate_summary = pd.DataFrame(gate_rows).groupby("group", as_index=False).agg(
            rows=("rows", "sum"),
            gate_mean=("gate_mean", "mean"),
            gate_std=("gate_std", "mean"),
            gate_min=("gate_min", "min"),
            gate_max=("gate_max", "max"),
            confidence_mean=("confidence_mean", "mean"),
            confidence_min=("confidence_min", "min"),
            confidence_max=("confidence_max", "max"),
            entropy_mean=("entropy_mean", "mean"),
        )
        if gate_sample:
            sample_df = pd.concat(gate_sample, ignore_index=True)
            sample_df.to_csv(SUMMARY_DIR / "gate_confidence_sample.csv", index=False)
        gate_summary.to_csv(SUMMARY_DIR / "gate_confidence_summary.csv", index=False)
        outputs["gate"] = gate_summary
    else:
        outputs["gate"] = pd.DataFrame([{"status": "UNAVAILABLE_IN_LOG", "file": str(gate_path)}])
        outputs["gate"].to_csv(SUMMARY_DIR / "gate_confidence_summary.csv", index=False)

    # Attention pair summary.
    attention_path = DIAG_DIR / "graph_attention_diagnostics.csv"
    if attention_path.exists():
        group = defaultdict(lambda: {"sum": 0.0, "count": 0, "neighbor_count": 0})
        neighbor_sum = defaultdict(float)
        neighbor_count = defaultdict(int)
        for chunk in pd.read_csv(attention_path, chunksize=250_000, low_memory=False):
            chunk["attention_weight"] = pd.to_numeric(chunk["attention_weight"], errors="coerce").fillna(0.0)
            chunk["is_neighbor_num"] = pd.to_numeric(chunk.get("is_neighbor", 0), errors="coerce").fillna(0).astype(int)
            pair = chunk.groupby(["source_intersection", "target_intersection", "is_neighbor_num"])["attention_weight"].agg(["sum", "count"]).reset_index()
            for _, row in pair.iterrows():
                key = (row["source_intersection"], row["target_intersection"], int(row["is_neighbor_num"]))
                group[key]["sum"] += float(row["sum"])
                group[key]["count"] += int(row["count"])
                group[key]["neighbor_count"] += int(row["is_neighbor_num"])
            by_neighbor = chunk.groupby("is_neighbor_num")["attention_weight"].agg(["sum", "count"])
            for idx, row in by_neighbor.iterrows():
                neighbor_sum[int(idx)] += float(row["sum"])
                neighbor_count[int(idx)] += int(row["count"])
        rows = []
        for (src, tgt, is_neighbor), val in group.items():
            rows.append(
                {
                    "source_intersection": src,
                    "target_intersection": tgt,
                    "is_neighbor": is_neighbor,
                    "mean_attention_weight": val["sum"] / max(val["count"], 1),
                    "n": val["count"],
                }
            )
        attention_summary = pd.DataFrame(rows).sort_values("mean_attention_weight", ascending=False)
        attention_summary.to_csv(SUMMARY_DIR / "attention_summary.csv", index=False)
        neighbor_rows = [
            {
                "is_neighbor": key,
                "mean_attention_weight": neighbor_sum[key] / max(neighbor_count[key], 1),
                "n": neighbor_count[key],
            }
            for key in sorted(neighbor_sum)
        ]
        pd.DataFrame(neighbor_rows).to_csv(SUMMARY_DIR / "attention_neighbor_summary.csv", index=False)
        outputs["attention"] = attention_summary
    else:
        outputs["attention"] = pd.DataFrame([{"status": "UNAVAILABLE_IN_LOG", "file": str(attention_path)}])
        outputs["attention"].to_csv(SUMMARY_DIR / "attention_summary.csv", index=False)

    # Action distribution and switching.
    action_path = DIAG_DIR / "action_diagnostics.csv"
    if action_path.exists():
        phase_counts: Counter[str] = Counter()
        switch_sum = 0.0
        switch_count = 0
        entropy_sum = 0.0
        entropy_count = 0
        for chunk in pd.read_csv(action_path, chunksize=250_000, low_memory=False):
            for phase, count in chunk["selected_phase"].astype(str).value_counts().items():
                phase_counts[phase] += int(count)
            if "phase_switch" in chunk:
                vals = pd.to_numeric(chunk["phase_switch"], errors="coerce").dropna()
                switch_sum += float(vals.sum())
                switch_count += int(vals.count())
            if "action_entropy" in chunk:
                vals = pd.to_numeric(chunk["action_entropy"], errors="coerce").dropna()
                entropy_sum += float(vals.sum())
                entropy_count += int(vals.count())
        total = sum(phase_counts.values())
        action_summary = pd.DataFrame(
            [
                {
                    "selected_phase": phase,
                    "count": count,
                    "share": count / max(total, 1),
                    "phase_switch_rate_global": switch_sum / max(switch_count, 1),
                    "action_entropy_mean": entropy_sum / entropy_count if entropy_count else math.nan,
                }
                for phase, count in sorted(phase_counts.items(), key=lambda item: item[0])
            ]
        )
        action_summary.to_csv(SUMMARY_DIR / "action_behavior_summary.csv", index=False)
        outputs["action"] = action_summary
    else:
        outputs["action"] = pd.DataFrame([{"status": "UNAVAILABLE_IN_LOG", "file": str(action_path)}])
        outputs["action"].to_csv(SUMMARY_DIR / "action_behavior_summary.csv", index=False)

    # Perturbation verification.
    perturb_path = DIAG_DIR / "perturbation_diagnostics.csv"
    if perturb_path.exists():
        counts = defaultdict(lambda: {"rows": 0, "perturbed": 0})
        for chunk in pd.read_csv(perturb_path, chunksize=250_000, low_memory=False):
            chunk["is_perturbed_bool"] = chunk.get("is_perturbed", False).astype(str).str.lower().isin(["true", "1"])
            grouped = chunk.groupby("perturbation_mode")["is_perturbed_bool"].agg(["count", "sum"]).reset_index()
            for _, row in grouped.iterrows():
                mode = str(row["perturbation_mode"])
                counts[mode]["rows"] += int(row["count"])
                counts[mode]["perturbed"] += int(row["sum"])
        perturb_summary = pd.DataFrame(
            [
                {
                    "perturbation_mode": mode,
                    "rows": val["rows"],
                    "perturbed_rows": val["perturbed"],
                    "perturbed_share": val["perturbed"] / max(val["rows"], 1),
                }
                for mode, val in sorted(counts.items())
            ]
        )
        perturb_summary.to_csv(SUMMARY_DIR / "perturbation_verification_summary.csv", index=False)
        outputs["perturb"] = perturb_summary
    else:
        outputs["perturb"] = pd.DataFrame([{"status": "UNAVAILABLE_IN_LOG", "file": str(perturb_path)}])
        outputs["perturb"].to_csv(SUMMARY_DIR / "perturbation_verification_summary.csv", index=False)

    # Intersection metric availability.
    intersection_path = DIAG_DIR / "intersection_metric_diagnostics.csv"
    if intersection_path.exists():
        inter_rows = []
        for chunk in pd.read_csv(intersection_path, chunksize=250_000, low_memory=False):
            for col in ["queue", "delay"]:
                if col in chunk:
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            if "intersection_id" in chunk:
                grouped = chunk.groupby("intersection_id").agg(queue_mean=("queue", "mean"), delay_mean=("delay", "mean")).reset_index()
                inter_rows.append(grouped)
        if inter_rows:
            inter = pd.concat(inter_rows).groupby("intersection_id", as_index=False).mean(numeric_only=True)
        else:
            inter = pd.DataFrame([{"status": "UNAVAILABLE_IN_LOG", "detail": "no numeric intersection metrics"}])
        inter.to_csv(SUMMARY_DIR / "intersection_metric_summary.csv", index=False)
    return outputs


def make_figures(mean_std: pd.DataFrame, ranking: pd.DataFrame, ablation_mean: pd.DataFrame, placebo_mean: pd.DataFrame) -> List[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )
    palette = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51", "#0072B2", "#56B4E9", "#8C8C8C", "#CC79A7"]
    outputs: List[str] = []

    def save(fig, stem: str) -> None:
        for ext in ["png", "pdf", "svg"]:
            path = FIG_DIR / f"{stem}.{ext}"
            fig.savefig(path, bbox_inches="tight", dpi=300)
            outputs.append(rel(path))
        plt.close(fig)

    # Main metrics.
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, metric in zip(axes.ravel(), MAIN_METRICS):
        means = mean_std.set_index("method").loc[METHOD_ORDER, f"{metric}_mean"]
        errs = mean_std.set_index("method").loc[METHOD_ORDER, f"{metric}_std"]
        ax.bar(range(len(METHOD_ORDER)), means, yerr=errs, color=palette, capsize=3, edgecolor="white", linewidth=0.6)
        ax.set_title(f"{METRIC_LABELS[metric]} (50ep screening)")
        ax.set_xticks(range(len(METHOD_ORDER)))
        ax.set_xticklabels(METHOD_ORDER, rotation=45, ha="right")
        ax.set_ylabel(METRIC_LABELS[metric])
    fig.tight_layout()
    save(fig, "fig_7c_main_metrics_bar")

    # Ablation gain.
    if not ablation_mean.empty:
        plot_df = ablation_mean.copy()
        plot_df["mean_main_gain_pct"] = plot_df[[f"{m}_improvement_mean_pct" for m in MAIN_METRICS]].mean(axis=1)
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        ax.barh(plot_df["comparison"], plot_df["mean_main_gain_pct"], color="#2A9D8F")
        ax.axvline(0, color="#555555", linewidth=0.8)
        ax.set_xlabel("Mean improvement across main metrics (%)")
        ax.set_title("Ablation gains (50ep screening)")
        fig.tight_layout()
        save(fig, "fig_7c_ablation_gain")

    # Placebo effect.
    if not placebo_mean.empty:
        plot_df = placebo_mean.copy()
        plot_df["mean_main_gain_pct"] = plot_df[[f"{m}_improvement_mean_pct" for m in MAIN_METRICS]].mean(axis=1)
        fig, ax = plt.subplots(figsize=(7.0, 3.2))
        ax.barh(plot_df["comparison"], plot_df["mean_main_gain_pct"], color="#E76F51")
        ax.axvline(0, color="#555555", linewidth=0.8)
        ax.set_xlabel("Full vs placebo improvement (%)")
        ax.set_title("Placebo effect (50ep screening)")
        fig.tight_layout()
        save(fig, "fig_7c_placebo_effect")

    # Seed stability.
    by_seed_path = SUMMARY_DIR / "summary_by_seed.csv"
    if by_seed_path.exists():
        by_seed = pd.read_csv(by_seed_path)
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        data = [by_seed.loc[by_seed["method"] == method, "travel_time"].astype(float).values for method in METHOD_ORDER]
        ax.boxplot(data, labels=METHOD_ORDER, showmeans=True)
        ax.set_xticklabels(METHOD_ORDER, rotation=45, ha="right")
        ax.set_ylabel("Travel time")
        ax.set_title("Seed stability in travel time (50ep screening)")
        fig.tight_layout()
        save(fig, "fig_7c_seed_stability")

    # Gate/confidence distribution.
    sample_path = SUMMARY_DIR / "gate_confidence_sample.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path, usecols=lambda c: c in {"gate_mean", "confidence"}).dropna()
        if not sample.empty:
            sample = sample.sample(min(len(sample), 80_000), random_state=7)
            fig, ax = plt.subplots(figsize=(6.0, 3.5))
            ax.hist(sample["gate_mean"], bins=40, alpha=0.65, label="gate_mean", color="#2A9D8F", density=True)
            ax.hist(sample["confidence"], bins=40, alpha=0.45, label="confidence", color="#E9C46A", density=True)
            ax.set_title("Gate and confidence distribution (50ep screening)")
            ax.set_xlabel("Value")
            ax.set_ylabel("Density")
            ax.legend()
            fig.tight_layout()
            save(fig, "fig_7c_gate_confidence_distribution")

    # Attention heatmap.
    att_path = SUMMARY_DIR / "attention_summary.csv"
    if att_path.exists():
        attention = pd.read_csv(att_path)
        if {"source_intersection", "target_intersection", "mean_attention_weight"}.issubset(attention.columns) and not attention.empty:
            pivot = attention.pivot_table(index="source_intersection", columns="target_intersection", values="mean_attention_weight", aggfunc="mean").fillna(0)
            fig, ax = plt.subplots(figsize=(7.5, 6.2))
            im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns, rotation=90, fontsize=7)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index, fontsize=7)
            ax.set_title("Mean graph attention heatmap (50ep screening)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            save(fig, "fig_7c_graph_attention_heatmap")

    # Action distribution.
    action_path = SUMMARY_DIR / "action_behavior_summary.csv"
    if action_path.exists():
        action = pd.read_csv(action_path)
        if {"selected_phase", "share"}.issubset(action.columns) and not action.empty:
            fig, ax = plt.subplots(figsize=(5.5, 3.3))
            ax.bar(action["selected_phase"].astype(str), action["share"], color="#0072B2")
            ax.set_xlabel("Selected phase")
            ax.set_ylabel("Share")
            ax.set_title("Action distribution (50ep screening)")
            fig.tight_layout()
            save(fig, "fig_7c_action_distribution")

    return outputs


def write_excel(sheets: Dict[str, pd.DataFrame]) -> Path:
    path = SUMMARY_DIR / "bcg_ppo_50ep_overview.xlsx"
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name, df in sheets.items():
                safe_name = name[:31]
                df.to_excel(writer, sheet_name=safe_name, index=False)
                ws = writer.book[safe_name]
                ws.freeze_panes = "A2"
                for col in ws.columns:
                    max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col)
                    ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 2, 10), 48)
    except Exception:
        # Fallback keeps the required workbook deliverable available in most envs.
        with pd.ExcelWriter(path) as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name[:31], index=False)
    return path


def write_reports(
    integrity: pd.DataFrame,
    mean_std: pd.DataFrame,
    ranking: pd.DataFrame,
    ablation_mean: pd.DataFrame,
    placebo_mean: pd.DataFrame,
    mech: Dict[str, pd.DataFrame],
    figures: List[str],
) -> None:
    build_method_mapping()
    write_text(SUMMARY_DIR / "7d_run_integrity_check.md", markdown_table(integrity))

    # Ablation interpretation.
    lines = [
        "# BCG-PPO 50ep Ablation Interpretation",
        "",
        "This is screening-level evidence only. No statistical significance test was performed.",
        "",
    ]
    if ablation_mean.empty:
        lines.append("Ablation data are unavailable.")
    else:
        for _, row in ablation_mean.iterrows():
            gains = ", ".join(f"{m}: {row[f'{m}_improvement_mean_pct']:.2f}%" for m in MAIN_METRICS)
            seed_flags = ", ".join(f"{m}: {int(row[f'{m}_seeds_improved'])}/3" for m in MAIN_METRICS)
            lines.append(f"- **{row['comparison']}**: mean gains [{gains}], seeds improved [{seed_flags}].")
    write_text(SUMMARY_DIR / "ablation_interpretation.md", "\n".join(lines))

    # Placebo interpretation.
    lines = [
        "# BCG-PPO 50ep Placebo Interpretation",
        "",
        "This checks whether true behavior state outperforms random, time-shifted, or spatially shuffled behavior. If placebo variants are close to or better than Full, behavior-state authenticity evidence is insufficient.",
        "",
    ]
    if placebo_mean.empty:
        lines.append("Placebo comparison data are unavailable.")
    else:
        for _, row in placebo_mean.iterrows():
            gains = ", ".join(f"{m}: {row[f'{m}_improvement_mean_pct']:.2f}%" for m in MAIN_METRICS)
            seed_flags = ", ".join(f"{m}: {int(row[f'{m}_seeds_improved'])}/3" for m in MAIN_METRICS)
            lines.append(f"- **{row['comparison']}**: Full vs placebo mean gains [{gains}], seeds improved [{seed_flags}].")
    write_text(SUMMARY_DIR / "placebo_interpretation.md", "\n".join(lines))

    # Mechanism diagnostics summary.
    gate = mech.get("gate", pd.DataFrame())
    attention = mech.get("attention", pd.DataFrame())
    action = mech.get("action", pd.DataFrame())
    perturb = mech.get("perturb", pd.DataFrame())
    mechanism_lines = [
        "# BCG-PPO 50ep Mechanism Diagnostics Summary",
        "",
        "Unavailable diagnostics are explicitly marked and no missing evidence is fabricated.",
        "",
        "## Gate and confidence",
    ]
    if not gate.empty and "group" in gate.columns:
        mechanism_lines.append(markdown_table(gate))
        all_gate = gate[gate["group"] == "all"]
        if not all_gate.empty:
            mechanism_lines.append(f"- gate is non-constant if global gate_std is above zero: observed approx {float(all_gate['gate_std'].iloc[0]):.6f}.")
    else:
        mechanism_lines.append("UNAVAILABLE_IN_LOG")
    mechanism_lines.extend(["", "## Graph attention"])
    if not attention.empty and "mean_attention_weight" in attention.columns:
        top = attention.head(10)
        mechanism_lines.append(markdown_table(top))
        mechanism_lines.append("- Full attention diagnostics are summarized in `attention_summary.csv`; the heatmap figure uses mean source-target weights.")
    else:
        mechanism_lines.append("UNAVAILABLE_IN_LOG")
    mechanism_lines.extend(["", "## Action diagnostics"])
    if not action.empty and "selected_phase" in action.columns:
        mechanism_lines.append(markdown_table(action))
    else:
        mechanism_lines.append("UNAVAILABLE_IN_LOG")
    mechanism_lines.extend(["", "## Perturbation verification"])
    if not perturb.empty and "perturbation_mode" in perturb.columns:
        mechanism_lines.append(markdown_table(perturb))
    else:
        mechanism_lines.append("UNAVAILABLE_IN_LOG")
    mechanism_lines.extend(
        [
            "",
            "## Cautions",
            "- Diagnostics are aggregated across screening logs and should be treated as mechanism evidence, not final proof.",
            "- If confidence or perturbation evidence is weak, 200ep escalation should be conservative.",
        ]
    )
    write_text(SUMMARY_DIR / "mechanism_diagnostics_summary.md", "\n".join(mechanism_lines))

    # Summary report and recommendation.
    best_method = ranking.iloc[0]["method"] if not ranking.empty else "UNAVAILABLE"
    full_rank = ranking.loc[ranking["method"] == "BCG-PPO Full", "main_metric_rank"]
    full_rank_text = str(int(full_rank.iloc[0])) if not full_rank.empty else "UNAVAILABLE"
    full_top2 = bool(not full_rank.empty and int(full_rank.iloc[0]) <= 2)
    concat_cmp = ablation_mean[ablation_mean["comparison"] == "BCG-PPO Full vs PPO+Concat-BS"] if not ablation_mean.empty else pd.DataFrame()
    full_vs_concat_positive = bool(not concat_cmp.empty and concat_cmp[[f"{m}_improvement_mean_pct" for m in MAIN_METRICS]].mean(axis=1).iloc[0] > 0)
    placebo_ok = False
    if not placebo_mean.empty:
        positive_placebo = 0
        for _, row in placebo_mean.iterrows():
            avg_gain = mean([row[f"{m}_improvement_mean_pct"] for m in MAIN_METRICS])
            if avg_gain > 0:
                positive_placebo += 1
        placebo_ok = positive_placebo >= 2
    if full_top2 and full_vs_concat_positive and placebo_ok:
        decision = "enter_200ep_full_bcg"
        groups = ["PPO", "PPO+Concat-BS", "PPO+Gate+Conf", "BCG-PPO Full"]
    elif best_method == "PPO+Gate+Conf":
        decision = "enter_200ep_best_variant"
        groups = ["PPO", "PPO+Concat-BS", "PPO+Gate", "PPO+Gate+Conf"]
    elif best_method == "PPO+Gate":
        decision = "enter_200ep_best_variant"
        groups = ["PPO", "PPO+Concat-BS", "PPO+Gate"]
    elif best_method == "PPO+Concat-BS":
        decision = "downgrade_to_concat_bs_or_hold"
        groups = ["PPO", "PPO+Concat-BS"]
    else:
        decision = "hold_and_fix_method"
        groups = [best_method, "PPO", "PPO+Concat-BS"]

    report_lines = [
        "# BCG-PPO 50ep Summary and Mechanism Diagnosis",
        "",
        "## 1. Experiment completion",
        "- 27/27 runs completed.",
        "- No failed, running, pending, stale-running, or config-invalid rows remain.",
        "",
        "## 2. Compared methods",
        ", ".join(METHOD_ORDER),
        "",
        "## 3. Main performance ranking",
        markdown_table(ranking),
        "",
        "Reward is not used for the main cross-algorithm ranking.",
        "",
        "## 4. Ablation analysis",
        f"See `{rel(SUMMARY_DIR / 'ablation_interpretation.md')}` and CSV tables.",
        "",
        "## 5. Placebo validation",
        f"See `{rel(SUMMARY_DIR / 'placebo_interpretation.md')}` and CSV tables.",
        "",
        "## 6. Mechanism diagnostics",
        f"See `{rel(SUMMARY_DIR / 'mechanism_diagnostics_summary.md')}`.",
        "",
        "## 7. Screening-level conclusion",
        f"The top screening rank by the four main metrics is **{best_method}**. This is a 50ep screening result and should not be written as a final paper conclusion.",
        f"BCG-PPO Full composite rank: {full_rank_text}.",
        "",
        "## 8. Whether to enter 200ep",
        f"Recommendation: `{decision}`.",
        "",
        "## 9. Recommended 200ep groups",
        "\n".join(f"- {g}" for g in groups[:5]),
        "",
        "## 10. Risks and caveats",
        "- 50ep is screening evidence, not final evidence.",
        "- Only three seeds were used.",
        "- Single Changsha4x4 network.",
        "- Low behavior coverage and fallback behavior may weaken behavior-state evidence.",
        "- Placebo comparisons must be reported even if unfavorable.",
    ]
    write_text(SUMMARY_DIR / "bcg_ppo_50ep_summary_report.md", "\n".join(report_lines))

    next_lines = [
        "# Next Stage Recommendation after BCG-PPO 50ep Screening",
        "",
        f"- recommended_action: `{decision}`",
        f"- recommended_200ep_groups: {', '.join(groups[:5])}",
        "- seeds: 42, 43, 44",
        "- episodes: 200 if escalation is approved",
        "- include DQN+BS / PPO+BS / PressLight controls only if comparing against broader formal baselines.",
        "- do not start 200ep automatically.",
        "- consider behavior coverage sensitivity and demand sensitivity before final claims.",
        "- if placebo variants are competitive, strengthen behavior data/mapping before treating BCG as the main method.",
    ]
    write_text(SUMMARY_DIR / "next_stage_recommendation.md", "\n".join(next_lines))

    prohibited_terms = [
        "significantly outperforms all methods",
        "comprehensively crushes",
        "absolute best",
        "proves algorithm superiority",
        "reward main ranking",
        "waiting_time improvement",
        "stops improvement",
        "deleted abnormal seed",
        "ignore placebo",
        "fabricated training curve",
        "final experiment conclusion",
    ]
    generated_reports = [
        SUMMARY_DIR / "bcg_ppo_50ep_summary_report.md",
        SUMMARY_DIR / "ablation_interpretation.md",
        SUMMARY_DIR / "placebo_interpretation.md",
        SUMMARY_DIR / "mechanism_diagnostics_summary.md",
        SUMMARY_DIR / "next_stage_recommendation.md",
    ]
    findings = []
    for path in generated_reports:
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for term in prohibited_terms:
            findings.append({"file": rel(path), "term": term, "found": term.lower() in text})
    prohibited = pd.DataFrame(findings)
    prohibited.to_csv(SUMMARY_DIR / "prohibited_wording_check.csv", index=False)
    lines = [
        "# Prohibited Wording Check",
        "",
        markdown_table(prohibited),
        "",
        "No report should claim final superiority from 50ep screening or use reward as the main ranking metric.",
    ]
    write_text(SUMMARY_DIR / "prohibited_wording_check.md", "\n".join(lines))


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    status = read_status()
    integrity, by_seed, episode_df = build_integrity_and_summary(status)
    integrity.to_csv(SUMMARY_DIR / "7d_run_integrity_check.csv", index=False)
    write_text(SUMMARY_DIR / "7d_run_integrity_check.md", markdown_table(integrity))
    hard_fail = integrity[(integrity["status"] == "FAIL")]
    if not hard_fail.empty:
        print("Integrity check failed; summary generation stopped.")
        print(hard_fail.to_string(index=False))
        return

    by_seed[[
        "method",
        "config",
        "seed",
        "travel_time",
        "queue",
        "delay",
        "throughput",
        "reward_if_available",
        "status",
        "notes",
        "log_path",
    ]].to_csv(SUMMARY_DIR / "summary_by_seed.csv", index=False)
    if not episode_df.empty:
        episode_df.to_csv(SUMMARY_DIR / "episode_metrics.csv", index=False)

    mean_std, ranking = summarize_mean_std(by_seed)
    mean_std.to_csv(SUMMARY_DIR / "summary_mean_std.csv", index=False)
    ranking.to_csv(SUMMARY_DIR / "main_metric_ranking.csv", index=False)

    ablation_comparisons = [
        ("PPO+Concat-BS vs PPO", "PPO+Concat-BS", "PPO"),
        ("PPO+Gate vs PPO+Concat-BS", "PPO+Gate", "PPO+Concat-BS"),
        ("PPO+Gate+Conf vs PPO+Gate", "PPO+Gate+Conf", "PPO+Gate"),
        ("PPO+Gate+Graph vs PPO+Gate", "PPO+Gate+Graph", "PPO+Gate"),
        ("BCG-PPO Full vs PPO+Gate+Conf", "BCG-PPO Full", "PPO+Gate+Conf"),
        ("BCG-PPO Full vs PPO+Concat-BS", "BCG-PPO Full", "PPO+Concat-BS"),
        ("BCG-PPO Full vs PPO", "BCG-PPO Full", "PPO"),
    ]
    ablation_by_seed, ablation_mean = comparison_rows(by_seed, ablation_comparisons, "ablation")
    ablation_by_seed.to_csv(SUMMARY_DIR / "ablation_gain_by_seed.csv", index=False)
    ablation_mean.to_csv(SUMMARY_DIR / "ablation_gain_mean_std.csv", index=False)

    placebo_comparisons = [
        ("BCG-PPO Full vs BCG-PPO Random-BS", "BCG-PPO Full", "BCG-PPO Random-BS"),
        ("BCG-PPO Full vs BCG-PPO Time-Shift-BS", "BCG-PPO Full", "BCG-PPO Time-Shift-BS"),
        ("BCG-PPO Full vs BCG-PPO Space-Shuffle-BS", "BCG-PPO Full", "BCG-PPO Space-Shuffle-BS"),
    ]
    placebo_by_seed, placebo_mean = comparison_rows(by_seed, placebo_comparisons, "placebo")
    placebo_by_seed.to_csv(SUMMARY_DIR / "placebo_effect_by_seed.csv", index=False)
    placebo_mean.to_csv(SUMMARY_DIR / "placebo_effect_mean_std.csv", index=False)

    mech = mechanism_diagnostics()
    figures = make_figures(mean_std, ranking, ablation_mean, placebo_mean)
    sheets = {
        "integrity": integrity,
        "summary_by_seed": by_seed.drop(columns=[c for c in by_seed.columns if c.endswith("_error")], errors="ignore"),
        "summary_mean_std": mean_std,
        "main_ranking": ranking,
        "ablation_mean": ablation_mean,
        "placebo_mean": placebo_mean,
        "gate_confidence": mech.get("gate", pd.DataFrame()),
        "attention_top": mech.get("attention", pd.DataFrame()).head(200),
        "action_summary": mech.get("action", pd.DataFrame()),
        "perturbation": mech.get("perturb", pd.DataFrame()),
    }
    workbook_path = write_excel(sheets)
    write_reports(integrity, mean_std, ranking, ablation_mean, placebo_mean, mech, figures)

    print("7D BCG-PPO 50ep summary generated.")
    print(f"summary_by_seed={SUMMARY_DIR / 'summary_by_seed.csv'}")
    print(f"summary_mean_std={SUMMARY_DIR / 'summary_mean_std.csv'}")
    print(f"main_metric_ranking={SUMMARY_DIR / 'main_metric_ranking.csv'}")
    print(f"workbook={workbook_path}")
    print(f"figures={FIG_DIR}")


if __name__ == "__main__":
    main()
