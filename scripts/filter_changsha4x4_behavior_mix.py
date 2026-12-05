"""Filter Changsha formal behavior mix for the changsha4x4 signal network.

The output keeps only mapped behavior grids and the formal simulation time
window. It does not fabricate missing grid-time rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Set, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/behavior/changsha/grid_time_style_distribution_wide_formal.csv"
DEFAULT_MAPPING = ROOT / "data/behavior/changsha/intersection_grid_mapping.csv"
DEFAULT_OUTPUT = ROOT / "data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_filtered.csv"
DEFAULT_REPORT = ROOT / "outputs/behavior_signal_summary/changsha4x4_behavior_filter_report.txt"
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


def key_pair(grid_x: object, grid_y: object) -> Tuple[str, str]:
    return str(int(float(grid_x))) if str(grid_x).strip() else "", str(int(float(grid_y))) if str(grid_y).strip() else ""


def build_time_window(simulation_start_time: str) -> Set[pd.Timestamp]:
    start = pd.Timestamp(simulation_start_time)
    begin = start - pd.Timedelta(minutes=15)
    end = start + pd.Timedelta(minutes=75)
    return set(pd.date_range(begin, end, freq="15min"))


def line_count(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--simulation_start_time", default="2022-02-07 07:15:00")
    parser.add_argument("--chunksize", type=int, default=200_000)
    args = parser.parse_args()

    input_path = Path(args.input)
    mapping_path = Path(args.mapping)
    output_path = Path(args.output)
    report_path = DEFAULT_REPORT
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(mapping_path)
    mapped_pairs = {key_pair(row.grid_x, row.grid_y) for row in mapping.itertuples(index=False)}
    target_times = build_time_window(args.simulation_start_time)

    first = True
    input_rows = line_count(input_path)
    output_rows = 0
    seen_pairs = set()
    seen_times = set()
    seen_grid_times = set()
    share_sum_bad = 0

    for chunk in pd.read_csv(input_path, chunksize=args.chunksize):
        chunk_pairs = list(zip(chunk["grid_x"].map(lambda value: key_pair(value, 0)[0]), chunk["grid_y"].map(lambda value: key_pair(0, value)[1])))
        pair_mask = pd.Series([pair in mapped_pairs for pair in chunk_pairs], index=chunk.index)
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
        share_sum_bad += int((share_sum.sub(1.0).abs() > 1e-6).sum())
        filtered[KEEP_COLUMNS].to_csv(
            output_path,
            mode="w" if first else "a",
            header=first,
            index=False,
            encoding="utf-8",
        )
        first = False
        output_rows += int(filtered.shape[0])
        for row in filtered[["grid_x", "grid_y", "time_bin"]].itertuples(index=False):
            pair = key_pair(row.grid_x, row.grid_y)
            seen_pairs.add(pair)
            seen_times.add(pd.Timestamp(row.time_bin))
            seen_grid_times.add((pair[0], pair[1], pd.Timestamp(row.time_bin)))

    missing_pairs = sorted(mapped_pairs - seen_pairs)
    missing_times = sorted(target_times - seen_times)
    missing_grid_times = []
    for pair in sorted(mapped_pairs):
        for time_bin in sorted(target_times):
            if (pair[0], pair[1], time_bin) not in seen_grid_times:
                missing_grid_times.append((pair[0], pair[1], time_bin.strftime("%Y-%m-%d %H:%M:%S")))

    output_size = output_path.stat().st_size if output_path.exists() else 0
    report = [
        "Changsha4x4 behavior mix filter report",
        f"input_file={input_path}",
        f"mapping_file={mapping_path}",
        f"output_file={output_path}",
        f"simulation_start_time={args.simulation_start_time}",
        f"input_rows={input_rows}",
        f"filtered_rows={output_rows}",
        f"mapped_grid_pair_count={len(mapped_pairs)}",
        f"filtered_grid_pair_count={len(seen_pairs)}",
        f"target_time_bin_count={len(target_times)}",
        f"filtered_time_bin_count={len(seen_times)}",
        f"output_size_bytes={output_size}",
        f"share_sum_bad_rows={share_sum_bad}",
        f"missing_grid_pairs={missing_pairs}",
        f"missing_time_bins={[item.strftime('%Y-%m-%d %H:%M:%S') for item in missing_times]}",
        f"missing_grid_time_count={len(missing_grid_times)}",
        "missing_grid_times_sample={}".format(missing_grid_times[:50]),
    ]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
