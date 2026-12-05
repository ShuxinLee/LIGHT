"""Select a behavior time window for Changsha4x4 formal GPU experiments.

This script only scans the formal behavior mix and the fixed intersection-grid
mapping. It does not fabricate missing behavior rows and does not start any
training run.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BEHAVIOR = ROOT / "data/behavior/changsha/grid_time_style_distribution_wide_formal.csv"
DEFAULT_MAPPING = ROOT / "data/behavior/changsha/intersection_grid_mapping.csv"
DEFAULT_CANDIDATES = ROOT / "outputs/behavior_signal_summary/changsha4x4_behavior_time_window_candidates.csv"
DEFAULT_REPORT = ROOT / "outputs/behavior_signal_summary/changsha4x4_behavior_time_window_report.txt"
DEFAULT_BEST = ROOT / "outputs/behavior_signal_summary/changsha4x4_behavior_time_window_best.txt"
EPS = 1e-12


def normalize_time(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(r"\+08$", "+08:00", regex=True)
    parsed = pd.to_datetime(text, errors="coerce", utc=True)
    return parsed.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)


def key_pair(grid_x: object, grid_y: object) -> Tuple[int, int]:
    return int(float(grid_x)), int(float(grid_y))


def entropy(row: pd.Series) -> float:
    values = [
        float(row.get("calm_share", 0.0)),
        float(row.get("neutral_share", 0.0)),
        float(row.get("aggressive_share", 0.0)),
    ]
    return float(-sum(value * math.log(value + EPS) for value in values))


def is_peak_time(start_time: pd.Timestamp) -> bool:
    hour_value = start_time.hour + start_time.minute / 60.0
    return 7.0 <= hour_value <= 9.0 or 17.0 <= hour_value <= 19.0


def load_mapped_records(
    behavior_file: Path,
    mapping_file: Path,
    chunksize: int,
) -> Tuple[pd.DataFrame, Set[Tuple[int, int]]]:
    mapping = pd.read_csv(mapping_file)
    mapped_pairs = {key_pair(row.grid_x, row.grid_y) for row in mapping.itertuples(index=False)}
    usecols = [
        "grid_x",
        "grid_y",
        "time_bin",
        "total_trip_count",
        "calm_share",
        "neutral_share",
        "aggressive_share",
    ]
    pieces: List[pd.DataFrame] = []
    for chunk in pd.read_csv(behavior_file, usecols=usecols, chunksize=chunksize):
        chunk["grid_x_norm"] = chunk["grid_x"].astype(float).astype(int)
        chunk["grid_y_norm"] = chunk["grid_y"].astype(float).astype(int)
        pair_mask = [
            (grid_x, grid_y) in mapped_pairs
            for grid_x, grid_y in zip(chunk["grid_x_norm"], chunk["grid_y_norm"])
        ]
        filtered = chunk.loc[pair_mask].copy()
        if filtered.empty:
            continue
        filtered["time_bin_norm"] = normalize_time(filtered["time_bin"])
        filtered = filtered.dropna(subset=["time_bin_norm"])
        filtered["behavior_entropy"] = filtered.apply(entropy, axis=1)
        pieces.append(
            filtered[
                [
                    "grid_x_norm",
                    "grid_y_norm",
                    "time_bin_norm",
                    "total_trip_count",
                    "aggressive_share",
                    "behavior_entropy",
                ]
            ]
        )
    if pieces:
        records = pd.concat(pieces, ignore_index=True)
    else:
        records = pd.DataFrame(
            columns=[
                "grid_x_norm",
                "grid_y_norm",
                "time_bin_norm",
                "total_trip_count",
                "aggressive_share",
                "behavior_entropy",
            ]
        )
    return records, mapped_pairs


def evaluate_windows(records: pd.DataFrame, mapped_pairs: Set[Tuple[int, int]]) -> pd.DataFrame:
    by_time: Dict[pd.Timestamp, pd.DataFrame] = {
        time_bin: group.copy() for time_bin, group in records.groupby("time_bin_norm")
    }
    candidate_times = sorted(by_time.keys())
    rows = []
    total_possible = len(mapped_pairs) * 5
    for start_time in candidate_times:
        window_times = [start_time + pd.Timedelta(minutes=15 * offset) for offset in range(5)]
        window_parts = [by_time[time_bin] for time_bin in window_times if time_bin in by_time]
        if window_parts:
            window = pd.concat(window_parts, ignore_index=True)
        else:
            window = pd.DataFrame(columns=records.columns)
        grid_pairs = set(zip(window["grid_x_norm"].astype(int), window["grid_y_norm"].astype(int)))
        grid_time_pairs = set(
            zip(
                window["grid_x_norm"].astype(int),
                window["grid_y_norm"].astype(int),
                window["time_bin_norm"],
            )
        )
        covered = len(grid_time_pairs)
        total_trip_count = float(window["total_trip_count"].fillna(0).sum()) if not window.empty else 0.0
        rows.append(
            {
                "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": window_times[-1].strftime("%Y-%m-%d %H:%M:%S"),
                "covered_grid_count": len(grid_pairs),
                "mapped_grid_count": len(mapped_pairs),
                "covered_grid_time_pairs": covered,
                "total_possible_grid_time_pairs": total_possible,
                "coverage_ratio": covered / total_possible if total_possible else 0.0,
                "total_trip_count": total_trip_count,
                "mean_aggressive_share": float(window["aggressive_share"].mean()) if not window.empty else 0.0,
                "mean_behavior_entropy": float(window["behavior_entropy"].mean()) if not window.empty else 0.0,
                "is_peak_window": is_peak_time(start_time),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--behavior_file", default=str(DEFAULT_BEHAVIOR))
    parser.add_argument("--mapping_file", default=str(DEFAULT_MAPPING))
    parser.add_argument("--candidates_output", default=str(DEFAULT_CANDIDATES))
    parser.add_argument("--report_output", default=str(DEFAULT_REPORT))
    parser.add_argument("--best_output", default=str(DEFAULT_BEST))
    parser.add_argument("--chunksize", type=int, default=200_000)
    args = parser.parse_args()

    behavior_file = Path(args.behavior_file)
    mapping_file = Path(args.mapping_file)
    candidates_output = Path(args.candidates_output)
    report_output = Path(args.report_output)
    best_output = Path(args.best_output)
    candidates_output.parent.mkdir(parents=True, exist_ok=True)

    records, mapped_pairs = load_mapped_records(behavior_file, mapping_file, args.chunksize)
    candidates = evaluate_windows(records, mapped_pairs)
    if not candidates.empty:
        candidates = candidates.sort_values(
            by=["coverage_ratio", "is_peak_window", "total_trip_count"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
    candidates.to_csv(candidates_output, index=False, encoding="utf-8")

    best = candidates.iloc[0].to_dict() if not candidates.empty else {}
    if best:
        best_output.write_text(str(best["start_time"]) + "\n", encoding="utf-8")
    else:
        best_output.write_text("", encoding="utf-8")

    report_lines = [
        "Changsha4x4 behavior time window selection report",
        f"behavior_file={behavior_file}",
        f"mapping_file={mapping_file}",
        f"mapped_grid_count={len(mapped_pairs)}",
        f"mapped_record_rows={len(records)}",
        f"candidate_window_count={len(candidates)}",
        f"candidates_output={candidates_output}",
        f"best_output={best_output}",
    ]
    if best:
        report_lines.extend(
            [
                f"best_simulation_start_time={best['start_time']}",
                f"best_coverage_ratio={best['coverage_ratio']}",
                f"best_covered_grid_count={best['covered_grid_count']}",
                f"best_covered_grid_time_pairs={best['covered_grid_time_pairs']}",
                f"best_total_possible_grid_time_pairs={best['total_possible_grid_time_pairs']}",
                f"best_total_trip_count={best['total_trip_count']}",
                f"best_is_peak_window={best['is_peak_window']}",
            ]
        )
    else:
        report_lines.append("best_simulation_start_time=NOT_FOUND")
    report_output.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
