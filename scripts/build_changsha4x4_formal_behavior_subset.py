"""Build a formal Changsha4x4 behavior subset from the full behavior mix.

The subset keeps mapped grids in a selected one-hour simulation window. Missing
grid-time rows are reported, not fabricated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Set, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BEHAVIOR = ROOT / "data/behavior/changsha/grid_time_style_distribution_wide_formal.csv"
DEFAULT_MAPPING = ROOT / "data/behavior/changsha/intersection_grid_mapping.csv"
DEFAULT_BEST = ROOT / "outputs/behavior_signal_summary/changsha4x4_behavior_time_window_best.txt"
DEFAULT_OUTPUT = ROOT / "data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_subset.csv"
DEFAULT_MISSING = ROOT / "outputs/behavior_signal_summary/changsha4x4_formal_behavior_subset_missing.csv"
DEFAULT_REPORT = ROOT / "outputs/behavior_signal_summary/changsha4x4_formal_behavior_subset_report.txt"
KEEP_COLUMNS = [
    "grid_x",
    "grid_y",
    "time_bin",
    "total_trip_count",
    "calm_count",
    "neutral_count",
    "aggressive_count",
    "calm_share",
    "neutral_share",
    "aggressive_share",
]


def normalize_time(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(r"\+08$", "+08:00", regex=True)
    parsed = pd.to_datetime(text, errors="coerce", utc=True)
    return parsed.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)


def key_pair(grid_x: object, grid_y: object) -> Tuple[int, int]:
    return int(float(grid_x)), int(float(grid_y))


def build_window(start_time: str) -> List[pd.Timestamp]:
    start = pd.Timestamp(start_time)
    return [start + pd.Timedelta(minutes=15 * offset) for offset in range(5)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--behavior_file", default=str(DEFAULT_BEHAVIOR))
    parser.add_argument("--mapping_file", default=str(DEFAULT_MAPPING))
    parser.add_argument("--simulation_start_time", default="")
    parser.add_argument("--best_file", default=str(DEFAULT_BEST))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--missing_output", default=str(DEFAULT_MISSING))
    parser.add_argument("--report_output", default=str(DEFAULT_REPORT))
    parser.add_argument("--chunksize", type=int, default=200_000)
    args = parser.parse_args()

    behavior_file = Path(args.behavior_file)
    mapping_file = Path(args.mapping_file)
    output_path = Path(args.output)
    missing_output = Path(args.missing_output)
    report_output = Path(args.report_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    missing_output.parent.mkdir(parents=True, exist_ok=True)

    simulation_start_time = args.simulation_start_time.strip()
    if not simulation_start_time:
        best_file = Path(args.best_file)
        simulation_start_time = best_file.read_text(encoding="utf-8").strip()
    if not simulation_start_time:
        raise ValueError("simulation_start_time is empty and no best time was found.")

    mapping = pd.read_csv(mapping_file)
    mapped_pairs: Set[Tuple[int, int]] = {
        key_pair(row.grid_x, row.grid_y) for row in mapping.itertuples(index=False)
    }
    target_times = set(build_window(simulation_start_time))
    first = True
    output_rows = 0
    total_trip_count = 0.0
    seen_pairs: Set[Tuple[int, int]] = set()
    seen_grid_times: Set[Tuple[int, int, pd.Timestamp]] = set()
    share_sum_bad_rows = 0

    for chunk in pd.read_csv(behavior_file, chunksize=args.chunksize):
        chunk["grid_x_norm"] = chunk["grid_x"].astype(float).astype(int)
        chunk["grid_y_norm"] = chunk["grid_y"].astype(float).astype(int)
        pair_mask = pd.Series([
            (grid_x, grid_y) in mapped_pairs
            for grid_x, grid_y in zip(chunk["grid_x_norm"], chunk["grid_y_norm"])
        ], index=chunk.index)
        time_values = normalize_time(chunk["time_bin"])
        time_mask = time_values.isin(target_times)
        filtered = chunk.loc[pair_mask & time_mask].copy()
        if filtered.empty:
            continue
        filtered["time_bin"] = normalize_time(filtered["time_bin"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        for column in KEEP_COLUMNS:
            if column not in filtered.columns:
                filtered[column] = 0
        share_sum = filtered[["calm_share", "neutral_share", "aggressive_share"]].sum(axis=1)
        share_sum_bad_rows += int((share_sum.sub(1.0).abs() > 1e-6).sum())
        filtered[KEEP_COLUMNS].to_csv(
            output_path,
            mode="w" if first else "a",
            header=first,
            index=False,
            encoding="utf-8",
        )
        first = False
        output_rows += int(filtered.shape[0])
        total_trip_count += float(filtered["total_trip_count"].fillna(0).sum())
        for row in filtered[["grid_x", "grid_y", "time_bin"]].itertuples(index=False):
            pair = key_pair(row.grid_x, row.grid_y)
            timestamp = pd.Timestamp(row.time_bin)
            seen_pairs.add(pair)
            seen_grid_times.add((pair[0], pair[1], timestamp))

    missing_rows = []
    for pair in sorted(mapped_pairs):
        for time_bin in sorted(target_times):
            if (pair[0], pair[1], time_bin) not in seen_grid_times:
                missing_rows.append(
                    {
                        "grid_x": pair[0],
                        "grid_y": pair[1],
                        "time_bin": time_bin.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
    pd.DataFrame(missing_rows, columns=["grid_x", "grid_y", "time_bin"]).to_csv(
        missing_output, index=False, encoding="utf-8"
    )

    total_possible = len(mapped_pairs) * len(target_times)
    coverage_ratio = len(seen_grid_times) / total_possible if total_possible else 0.0
    output_size = output_path.stat().st_size if output_path.exists() else 0
    report_lines = [
        "Changsha4x4 formal behavior subset report",
        f"behavior_file={behavior_file}",
        f"mapping_file={mapping_file}",
        f"output_file={output_path}",
        f"missing_output={missing_output}",
        f"simulation_start_time={simulation_start_time}",
        f"mapped_grid_count={len(mapped_pairs)}",
        f"covered_grid_count={len(seen_pairs)}",
        f"covered_grid_time_pairs={len(seen_grid_times)}",
        f"total_possible_grid_time_pairs={total_possible}",
        f"coverage_ratio={coverage_ratio}",
        f"total_trip_count={total_trip_count}",
        f"missing_grid_time_count={len(missing_rows)}",
        f"share_sum_bad_rows={share_sum_bad_rows}",
        f"subset_rows={output_rows}",
        f"subset_size_bytes={output_size}",
    ]
    report_output.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
