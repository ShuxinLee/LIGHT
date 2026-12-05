"""Collect behavior-signal experiment logs into CSV summaries.

The collector is intentionally tolerant: it scans common LibSignal output
locations, reads detail logs and step JSONL files when present, and leaves
missing metrics as NaN with warnings instead of failing the whole summary.
"""

from __future__ import annotations

import argparse
import os
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "behavior_signal_summary"
FORMAL_OUTPUT_DIR = OUTPUT_DIR / "formal"
DETAIL_COLUMNS = [
    "model",
    "mode",
    "step",
    "average_travel_time",
    "loss",
    "average_reward",
    "average_queue_length",
    "average_delay",
    "throughput",
    "emv_travel_time",
    "emv_waiting_time",
    "emv_avg_speed",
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
EXPERIMENT_NAMES = {
    "1_fixedtime_signal_only": "FixedTime",
    "2_maxpressure_signal_only": "MaxPressure",
    "3_dqn_signal_only": "DQN",
    "4_dqn_behavior_state": "DQN + Behavior State",
    "5_dqn_behavior_state_reward": "DQN + Behavior State + Reward",
    "6_bha_ddqn_full": "BHA-DDQN",
}
BRF_FINAL_RE = re.compile(
    r"Final Travel Time is\s+(?P<average_travel_time>[-+]?\d+(?:\.\d+)?),\s*"
    r"mean rewards:\s*(?P<average_reward>[-+]?\d+(?:\.\d+)?),\s*"
    r"queue:\s*(?P<average_queue_length>[-+]?\d+(?:\.\d+)?),\s*"
    r"delay:\s*(?P<average_delay>[-+]?\d+(?:\.\d+)?),\s*"
    r"throughput:\s*(?P<throughput>[-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def candidate_roots(
    extra_roots: Iterable[str],
    mode: str = "small",
    input_dir: Optional[str] = None,
    city: Optional[str] = None,
) -> List[Path]:
    if input_dir:
        primary = ROOT / input_dir if not Path(input_dir).is_absolute() else Path(input_dir)
        roots = [primary]
        roots.extend(Path(item) for item in extra_roots)
        return [root for root in roots if root.exists()]

    roots = [
        ROOT / "data" / "output_data" / "tsc",
        ROOT / "data_with_emv" / "output_data" / "tsc",
        ROOT / "outputs",
        ROOT / "logs",
        ROOT / "batch_logs",
        ROOT / "final_result",
    ]
    if mode == "formal":
        if city:
            roots.insert(0, ROOT / "outputs" / "behavior_signal_formal" / city)
        roots.insert(0, ROOT / "outputs" / "behavior_signal_formal")
    if mode == "formal_gpu":
        if city:
            roots.insert(0, ROOT / "outputs" / "behavior_signal_formal_gpu" / city)
        roots.insert(0, ROOT / "outputs" / "behavior_signal_formal_gpu")
    roots.extend(Path(item) for item in extra_roots)
    return [root for root in roots if root.exists()]


def iter_result_files(root: Path) -> Iterable[Path]:
    if root.name == "tsc" and root.parent.name == "output_data":
        patterns = [
            "sumo_exp_*/*/small_*/logger/*_DTL.log",
            "sumo_exp_*/*/small_*/logger/*_STEP.jsonl",
            "sumo_exp_*/*/small_*/**/*.csv",
            "sumo_exp_*/*/formal_*/logger/*_DTL.log",
            "sumo_exp_*/*/formal_*/logger/*_STEP.jsonl",
            "sumo_exp_*/*/formal_*/**/*.csv",
            "sumo_exp_*/*/behavior_signal*/logger/*_DTL.log",
            "sumo_exp_*/*/behavior_signal*/logger/*_STEP.jsonl",
            "sumo_exp_*/*/behavior_signal*/**/*.csv",
        ]
        seen = set()
        for pattern in patterns:
            for path in root.glob(pattern):
                if path in seen or not path.is_file():
                    continue
                seen.add(path)
                yield path
        return

    skip_dirs = {".git", "__pycache__", "model", "replay", "dataset", "raw_data"}
    for current, dirs, files in os.walk(root):
        dirs[:] = [item for item in dirs if item not in skip_dirs]
        current_path = Path(current)
        for file_name in files:
            path = current_path / file_name
            lower_name = file_name.lower()
            lower_path = str(path).lower()
            if lower_name.endswith("_dtl.log") or lower_name.endswith("_step.jsonl") or lower_name.endswith("_brf.log"):
                yield path
            elif lower_name.endswith(".csv") and (
                "behavior_signal" in lower_path
                or "small_" in lower_path
                or "formal_" in lower_path
                or "summary" in lower_name
                or "result" in lower_name
                or "metric" in lower_name
            ):
                yield path


def infer_experiment(path: Path) -> str:
    text = str(path).replace("\\", "/")
    match = re.search(r"/formal_[^/\\]*?(\d_[^/\\]+?)_seed\d+(?:/|$)", text)
    if match:
        return match.group(1)
    match = re.search(r"/preflight_[^/\\]*?(\d_[^/\\]+?)(?:/|$)", text)
    if match:
        return match.group(1)
    match = re.search(r"/formal_(\d_[^/\\]+?)_seed\d+(?:/|$)", text)
    if match:
        return match.group(1)
    match = re.search(r"behavior_signal_(\d_[^/\\]+?)_seed\d+", text)
    if match:
        return match.group(1)
    match = re.search(r"sumo_exp_(\d_[^/\\]+)", text)
    if match:
        return match.group(1)
    match = re.search(r"/small_(\d_[^/\\]+?)(?:/|$)", text)
    if match:
        return match.group(1)
    for part in path.parts:
        if part.startswith("exp_"):
            return part
    return "unknown"


def normalize_experiment_id(value: object) -> str:
    text = str(value).lower().replace("\\", "/")
    ordered_patterns = [
        ("5_dqn_behavior_state_reward", "5_dqn_behavior_state_reward"),
        ("4_dqn_behavior_state", "4_dqn_behavior_state"),
        ("6_bha_ddqn", "6_bha_ddqn_full"),
        ("3_dqn", "3_dqn_signal_only"),
        ("2_maxpressure", "2_maxpressure_signal_only"),
        ("1_fixedtime", "1_fixedtime_signal_only"),
    ]
    for pattern, experiment_id in ordered_patterns:
        if pattern in text:
            return experiment_id
    return str(value)


def experiment_name(experiment_id: object) -> str:
    return EXPERIMENT_NAMES.get(str(experiment_id), str(experiment_id))


def infer_seed(path: Path) -> float:
    match = re.search(r"seed(\d+)", str(path))
    return float(match.group(1)) if match else math.nan


def parse_float(value: object) -> float:
    if value in (None, "", "NA", "nan"):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def parse_detail_log(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split("\t")
        if len(parts) < 9:
            continue
        record = dict(zip(DETAIL_COLUMNS, parts + [""] * (len(DETAIL_COLUMNS) - len(parts))))
        record["source_file"] = str(path)
        record["experiment"] = infer_experiment(path)
        record["seed"] = infer_seed(path)
        record["record_kind"] = "detail"
        rows.append(record)
    return rows


def parse_brf_log(path: Path) -> List[Dict[str, object]]:
    """Parse the final one-line aggregate written by LibSignal BRF logs."""
    rows: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = BRF_FINAL_RE.search(line)
        if not match:
            continue
        record: Dict[str, object] = match.groupdict()
        record["source_file"] = str(path)
        record["experiment"] = infer_experiment(path)
        record["seed"] = infer_seed(path)
        record["record_kind"] = "brf_final"
        rows.append(record)
    return rows


def parse_step_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        record["source_file"] = str(path)
        record["experiment"] = infer_experiment(path)
        record["seed"] = infer_seed(path)
        record["record_kind"] = "step"
        rows.append(record)
    return rows


def matches_mode(path: Path, mode: str) -> bool:
    if mode == "all":
        return True
    lower_path = str(path).lower()
    if mode == "formal" and ("preflight_" in lower_path or "formal_gpu" in lower_path or "behavior_signal_formal_gpu" in lower_path):
        return False
    if mode == "formal":
        return "formal_" in lower_path or "behavior_signal_formal" in lower_path
    if mode == "formal_gpu":
        return ("formal_gpu" in lower_path or "behavior_signal_formal_gpu" in lower_path) and "preflight_" not in lower_path
    if "formal_" in lower_path or "behavior_signal_formal" in lower_path:
        return False
    return "small_" in lower_path or "behavior_signal" in lower_path


def collect_rows(roots: List[Path], mode: str = "small", city: Optional[str] = None) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for root in roots:
        for path in iter_result_files(root):
            if city and city.lower() not in str(path).lower():
                continue
            if OUTPUT_DIR in path.parents:
                continue
            if not matches_mode(path, mode):
                continue
            lower_name = path.name.lower()
            if lower_name.endswith("_dtl.log"):
                rows.extend(parse_detail_log(path))
            elif lower_name.endswith("_brf.log"):
                rows.extend(parse_brf_log(path))
            elif lower_name.endswith("_step.jsonl"):
                rows.extend(parse_step_jsonl(path))
            elif lower_name.endswith(".csv"):
                try:
                    frame = pd.read_csv(path)
                except Exception as exc:
                    print(f"[WARN] Could not read CSV {path}: {exc}")
                    continue
                frame["source_file"] = str(path)
                frame["experiment"] = frame.get("experiment", infer_experiment(path))
                frame["seed"] = frame.get("seed", infer_seed(path))
                rows.extend(frame.to_dict("records"))
    return pd.DataFrame(rows)


def normalize_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["experiment", "experiment_id", "experiment_name", "seed", *SUMMARY_METRICS])

    rename_candidates = {
        "queue": "average_queue_length",
        "delay": "average_delay",
        "waiting_time": "average_waiting_time",
        "travel_time": "average_travel_time",
        "real_avg_travel_time": "average_travel_time",
        "rewards": "average_reward",
        "reward": "average_reward",
        "stops": "number_of_stops",
        "stopped_vehicle_count": "number_of_stops",
        # The step logger stores total waiting time at each simulation second.
        # For summary compatibility we report its per-step mean under the
        # existing metric name, and document that convention in the report.
        "total_waiting_time": "average_waiting_time",
    }
    for old, new in rename_candidates.items():
        if old in frame.columns and new not in frame.columns:
            frame[new] = frame[old]

    for metric in SUMMARY_METRICS:
        if metric not in frame.columns:
            print(f"[WARN] Metric '{metric}' not found; filling NaN")
            frame[metric] = math.nan
        frame[metric] = frame[metric].map(parse_float)

    if "experiment" not in frame.columns:
        frame["experiment"] = "unknown"
    if "seed" not in frame.columns:
        frame["seed"] = math.nan
    if "record_kind" not in frame.columns:
        frame["record_kind"] = "unknown"
    frame["experiment_id"] = frame["experiment"].map(normalize_experiment_id)
    frame["experiment_name"] = frame["experiment_id"].map(experiment_name)
    return frame[["experiment", "experiment_id", "experiment_name", "seed", *SUMMARY_METRICS, "source_file", "record_kind"]]


def aggregate_by_seed(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["experiment_id", "experiment_name", "seed", *SUMMARY_METRICS, "source_file", "n_records"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    rows: List[Dict[str, object]] = []
    for (experiment_id, name, seed), group in frame.groupby(["experiment_id", "experiment_name", "seed"], dropna=False):
        record: Dict[str, object] = {
            "experiment_id": experiment_id,
            "experiment_name": name,
            "seed": seed,
            "source_file": ";".join(sorted({str(v) for v in group["source_file"] if pd.notna(v)}))[:32000],
            "n_records": int(group.shape[0]),
        }
        brf_rows = group[group["record_kind"] == "brf_final"]
        step_rows = group[group["record_kind"] == "step"]
        for metric in SUMMARY_METRICS:
            if metric in {"number_of_stops", "average_waiting_time"} and not step_rows.empty:
                values = step_rows[metric].dropna()
            elif not brf_rows.empty:
                values = brf_rows[metric].dropna()
                if values.empty:
                    values = group[metric].dropna()
            else:
                values = group[metric].dropna()
            record[metric] = values.mean() if not values.empty else math.nan
        rows.append(record)
    return pd.DataFrame(rows, columns=columns)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        columns = ["experiment_id", "experiment_name"]
        for metric in SUMMARY_METRICS:
            columns.extend([f"{metric}_mean", f"{metric}_std", f"{metric}_min", f"{metric}_max", f"{metric}_n_seeds"])
        return pd.DataFrame(columns=columns)
    rows: List[Dict[str, object]] = []
    for (experiment_id, name), group in frame.groupby(["experiment_id", "experiment_name"], dropna=False):
        row: Dict[str, object] = {"experiment_id": experiment_id, "experiment_name": name}
        for metric in SUMMARY_METRICS:
            values = group[metric].dropna()
            row[f"{metric}_mean"] = values.mean() if not values.empty else math.nan
            row[f"{metric}_std"] = values.std() if len(values) > 1 else 0.0 if len(values) == 1 else math.nan
            row[f"{metric}_min"] = values.min() if not values.empty else math.nan
            row[f"{metric}_max"] = values.max() if not values.empty else math.nan
            row[f"{metric}_n_seeds"] = int(values.shape[0])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_improvement(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute formal relative improvements without inventing missing metrics."""
    columns = [
        "comparison",
        "experiment",
        "experiment_name",
        "baseline_experiment",
        "baseline_experiment_name",
        "metric",
        "improvement_percent",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    by_experiment = frame.groupby("experiment_id", dropna=False)[SUMMARY_METRICS].mean()
    experiments = list(by_experiment.index)

    def find_experiment(experiment_id: str) -> Optional[str]:
        for experiment in experiments:
            if str(experiment) == experiment_id:
                return str(experiment)
        return None

    fixed = find_experiment("1_fixedtime_signal_only")
    dqn = find_experiment("3_dqn_signal_only")
    dqn_behavior_reward = find_experiment("5_dqn_behavior_state_reward")
    bha = find_experiment("6_bha_ddqn_full")

    rows: List[Dict[str, object]] = []
    comparisons = []
    if fixed:
        comparisons.extend(("vs_fixedtime", str(experiment), fixed) for experiment in experiments if str(experiment) != fixed)
    else:
        print("[WARN] FixedTime baseline not found; skipping vs_fixedtime improvements")
    if dqn:
        comparisons.extend(("vs_dqn_baseline", str(experiment), dqn) for experiment in experiments if str(experiment) != dqn)
    else:
        print("[WARN] DQN baseline not found; skipping vs_dqn_baseline improvements")
    if bha and dqn_behavior_reward:
        comparisons.append(("bha_vs_dqn_behavior_state_reward", bha, dqn_behavior_reward))
    else:
        print("[WARN] Missing BHA-DDQN or DQN behavior reward baseline; skipping direct BHA comparison")

    cost_metrics = {
        "average_queue_length",
        "average_delay",
        "average_waiting_time",
        "average_travel_time",
        "number_of_stops",
    }
    benefit_metrics = {"throughput", "average_reward"}
    for comparison, experiment, baseline in comparisons:
        for metric in SUMMARY_METRICS:
            value = by_experiment.loc[experiment, metric]
            baseline_value = by_experiment.loc[baseline, metric]
            if pd.isna(value) or pd.isna(baseline_value) or baseline_value == 0:
                improvement = math.nan
            elif metric in cost_metrics:
                improvement = (baseline_value - value) / abs(baseline_value) * 100.0
            elif metric in benefit_metrics:
                improvement = (value - baseline_value) / abs(baseline_value) * 100.0
            else:
                improvement = math.nan
            rows.append(
                {
                    "comparison": comparison,
                    "experiment": experiment,
                    "experiment_name": experiment_name(experiment),
                    "baseline_experiment": baseline,
                    "baseline_experiment_name": experiment_name(baseline),
                    "metric": metric,
                    "improvement_percent": improvement,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="*", default=[], help="Additional output roots to scan")
    parser.add_argument("--mode", choices=["small", "formal", "formal_gpu", "all"], default="small")
    parser.add_argument("--city", default=None, help="Optional city filter, for example changsha")
    parser.add_argument("--input_dir", default=None, help="Primary output directory to scan")
    parser.add_argument("--output_dir", default=None, help="Directory for summary CSV files")
    args = parser.parse_args()

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.mode == "formal":
        output_dir = FORMAL_OUTPUT_DIR
    elif args.mode == "formal_gpu":
        output_dir = OUTPUT_DIR / "formal_changsha_gpu"
    else:
        output_dir = OUTPUT_DIR
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    roots = candidate_roots(args.roots, mode=args.mode, input_dir=args.input_dir, city=args.city)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not roots:
        print("[WARN] No output roots found; writing empty summaries")

    raw = collect_rows(roots, mode=args.mode, city=args.city)
    normalized = normalize_metrics(raw)
    by_seed = aggregate_by_seed(normalized)
    mean_std = summarize(by_seed)

    by_seed.to_csv(output_dir / "summary_by_seed.csv", index=False, encoding="utf-8-sig")
    mean_std.to_csv(output_dir / "summary_mean_std.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] Wrote {output_dir / 'summary_by_seed.csv'}")
    print(f"[OK] Wrote {output_dir / 'summary_mean_std.csv'}")

    if args.mode in {"formal", "formal_gpu"}:
        improvement = compute_improvement(by_seed)
        improvement.to_csv(output_dir / "summary_improvement.csv", index=False, encoding="utf-8-sig")
        print(f"[OK] Wrote {output_dir / 'summary_improvement.csv'}")


if __name__ == "__main__":
    main()
