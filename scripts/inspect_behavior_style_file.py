"""Inspect behavior style distribution CSV files for formal experiments.

The script reports schema, time range, grid coverage, and share/count column
availability. It does not modify configs or generate synthetic behavior data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"
REPORT_PATH = SUMMARY_DIR / "behavior_style_file_report.txt"
STYLE_FILE_NAME = "grid_time_style_distribution_wide.csv"


def normalize_columns(columns: Iterable[str]) -> Dict[str, str]:
    return {str(column).strip().lower(): str(column) for column in columns}


def find_style_files(search_roots: Iterable[Path]) -> List[Path]:
    found: List[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        found.extend(path for path in root.rglob(STYLE_FILE_NAME) if path.is_file())
    return sorted(set(found))


def inspect_file(path: Path) -> List[str]:
    lines = [f"File: {path}"]
    if not path.exists():
        return [*lines, "Status: FAIL", "Reason: file does not exist", ""]

    header = pd.read_csv(path, nrows=0)
    columns = normalize_columns(header.columns)
    lines.append("Status: PASS")
    lines.append(f"Columns: {', '.join(map(str, header.columns))}")

    share_cols = ["calm_share", "neutral_share", "aggressive_share"]
    count_cols = ["calm_count", "neutral_count", "aggressive_count"]
    has_share = all(column in columns for column in share_cols)
    has_count = all(column in columns for column in count_cols)
    lines.append(f"has_share_columns: {has_share}")
    lines.append(f"has_count_columns: {has_count}")
    lines.append(f"has_total_trip_count: {'total_trip_count' in columns}")

    usecols = []
    for key in ["grid_x", "grid_y", "time_bin", "total_trip_count", *share_cols, "noise_share", *count_cols, "noise_count"]:
        if key in columns:
            usecols.append(columns[key])

    row_count = 0
    grid_x_values = set()
    grid_y_values = set()
    grid_pairs = set()
    time_min = None
    time_max = None
    share_min = None
    share_max = None
    share_close = 0
    share_valid = 0
    four_share_min = None
    four_share_max = None
    four_share_close = 0
    four_share_valid = 0

    for chunk in pd.read_csv(path, usecols=usecols or None, chunksize=200_000):
        row_count += len(chunk)
        if "grid_x" in columns and "grid_y" in columns:
            gx_col = columns["grid_x"]
            gy_col = columns["grid_y"]
            grid_x_values.update(chunk[gx_col].dropna().unique().tolist())
            grid_y_values.update(chunk[gy_col].dropna().unique().tolist())
            grid_pairs.update(map(tuple, chunk[[gx_col, gy_col]].dropna().drop_duplicates().values.tolist()))

        if "time_bin" in columns:
            values = pd.to_datetime(chunk[columns["time_bin"]], errors="coerce").dropna()
            if not values.empty:
                current_min = values.min()
                current_max = values.max()
                time_min = current_min if time_min is None or current_min < time_min else time_min
                time_max = current_max if time_max is None or current_max > time_max else time_max

        if has_share:
            share_frame = chunk[[columns[column] for column in share_cols]].apply(pd.to_numeric, errors="coerce")
            share_sum = share_frame.sum(axis=1).dropna()
            if not share_sum.empty:
                current_min = float(share_sum.min())
                current_max = float(share_sum.max())
                share_min = current_min if share_min is None or current_min < share_min else share_min
                share_max = current_max if share_max is None or current_max > share_max else share_max
                share_close += int(((share_sum - 1.0).abs() <= 0.01).sum())
                share_valid += int(len(share_sum))

            if "noise_share" in columns:
                four_cols = [columns[column] for column in [*share_cols, "noise_share"]]
                four_share_frame = chunk[four_cols].apply(pd.to_numeric, errors="coerce")
                four_share_sum = four_share_frame.sum(axis=1).dropna()
                if not four_share_sum.empty:
                    current_min = float(four_share_sum.min())
                    current_max = float(four_share_sum.max())
                    four_share_min = current_min if four_share_min is None or current_min < four_share_min else four_share_min
                    four_share_max = current_max if four_share_max is None or current_max > four_share_max else four_share_max
                    four_share_close += int(((four_share_sum - 1.0).abs() <= 0.01).sum())
                    four_share_valid += int(len(four_share_sum))

    lines.append(f"Rows: {row_count}")
    if time_min is None:
        lines.append("time_bin_range: MISSING OR NOT PARSEABLE")
    else:
        lines.append(f"time_bin_min: {time_min}")
        lines.append(f"time_bin_max: {time_max}")

    if "grid_x" in columns and "grid_y" in columns:
        lines.append(f"grid_x_count: {len(grid_x_values)}")
        lines.append(f"grid_y_count: {len(grid_y_values)}")
        lines.append(f"grid_pair_count: {len(grid_pairs)}")
    else:
        lines.append("grid_count: MISSING grid_x/grid_y")

    if has_share and share_valid:
        close_ratio = share_close / share_valid
        lines.append(f"share_sum_min: {share_min:.6f}")
        lines.append(f"share_sum_max: {share_max:.6f}")
        lines.append(f"share_sum_close_to_1_ratio: {close_ratio:.4f}")
    elif has_share:
        lines.append("share_sum_check: NOT PARSEABLE")
    else:
        lines.append("share_sum_check: SKIPPED")

    if has_share and "noise_share" in columns and four_share_valid:
        four_close_ratio = four_share_close / four_share_valid
        lines.append(f"share_sum_with_noise_min: {four_share_min:.6f}")
        lines.append(f"share_sum_with_noise_max: {four_share_max:.6f}")
        lines.append(f"share_sum_with_noise_close_to_1_ratio: {four_close_ratio:.4f}")
    elif "noise_share" in columns:
        lines.append("share_sum_with_noise_check: NOT PARSEABLE")
    else:
        lines.append("share_sum_with_noise_check: SKIPPED")

    lines.append("")
    return lines


def default_search_roots() -> List[Path]:
    return [ROOT, ROOT.parent, ROOT.parent.parent]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("style_file", nargs="?", help="Path to grid_time_style_distribution_wide.csv")
    parser.add_argument("--input", dest="input_file", default="", help="Path to grid_time_style_distribution_wide.csv")
    parser.add_argument("--search-root", action="append", default=[], help="Additional root to search")
    args = parser.parse_args()

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    selected_file = args.input_file or args.style_file
    if selected_file:
        paths = [Path(selected_file)]
    else:
        roots = default_search_roots() + [Path(item) for item in args.search_root]
        paths = find_style_files(roots)

    if not paths:
        lines = [
            f"No {STYLE_FILE_NAME} file was found in default project-related search roots.",
            "Status: NOT FOUND",
            "",
        ]
    else:
        lines = [f"Found {len(paths)} behavior style file(s).", ""]
        for path in paths:
            lines.extend(inspect_file(path))

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
