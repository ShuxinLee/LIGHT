"""Prepare formal three-style behavior mix files by excluding Noise.

This preprocessing script rewrites the behavior shares used by the signal
control experiments so Calm/Neutral/Aggressive sum to one after Noise is
excluded. It preserves the raw exported shares as *_share_raw columns.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"

INPUT_FILES = {
    "zhengzhou": Path(r"G:\私家车数据\processed\zhengzhou_style_outputs_v6\grid_time_style_distribution_wide.csv"),
    "shanghai": Path(r"G:\私家车数据\processed\shanghai_style_outputs_v6\grid_time_style_distribution_wide.csv"),
    "chengdu": Path(r"G:\私家车数据\processed\chengdu_style_outputs_v6\grid_time_style_distribution_wide.csv"),
    "changsha": Path(r"G:\私家车数据\processed\changsha_style_outputs_v6\grid_time_style_distribution_wide.csv"),
}

OUTPUT_COLUMNS = [
    "grid_x",
    "grid_y",
    "time_bin",
    "total_trip_count",
    "valid_style_count",
    "calm_count",
    "neutral_count",
    "aggressive_count",
    "noise_count",
    "calm_share_raw",
    "neutral_share_raw",
    "aggressive_share_raw",
    "noise_share",
    "calm_share_formal",
    "neutral_share_formal",
    "aggressive_share_formal",
    "calm_share",
    "neutral_share",
    "aggressive_share",
]


def normalize_chunk(chunk: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    required = ["calm_count", "neutral_count", "aggressive_count"]
    for column in required:
        chunk[column] = pd.to_numeric(chunk[column], errors="coerce").fillna(0)
    if "noise_count" not in chunk.columns:
        chunk["noise_count"] = 0
    if "noise_share" not in chunk.columns:
        chunk["noise_share"] = 0.0

    for column in ["calm_share", "neutral_share", "aggressive_share"]:
        if column not in chunk.columns:
            chunk[column] = np.nan
    chunk["calm_share_raw"] = pd.to_numeric(chunk["calm_share"], errors="coerce")
    chunk["neutral_share_raw"] = pd.to_numeric(chunk["neutral_share"], errors="coerce")
    chunk["aggressive_share_raw"] = pd.to_numeric(chunk["aggressive_share"], errors="coerce")

    valid_count = chunk["calm_count"] + chunk["neutral_count"] + chunk["aggressive_count"]
    chunk["valid_style_count"] = valid_count
    zero_mask = valid_count <= 0

    for style in ["calm", "neutral", "aggressive"]:
        formal_col = f"{style}_share_formal"
        count_col = f"{style}_count"
        chunk[formal_col] = np.where(zero_mask, 1.0 / 3.0, chunk[count_col] / valid_count)
        chunk[f"{style}_share"] = chunk[formal_col]

    for column in OUTPUT_COLUMNS:
        if column not in chunk.columns:
            chunk[column] = np.nan

    share_sum = chunk[["calm_share", "neutral_share", "aggressive_share"]].sum(axis=1)
    stats: Dict[str, object] = {
        "rows": int(len(chunk)),
        "zero_valid_style_count_rows": int(zero_mask.sum()),
        "share_sum_min": float(share_sum.min()) if len(share_sum) else np.nan,
        "share_sum_max": float(share_sum.max()) if len(share_sum) else np.nan,
        "share_sum_close_rows": int(((share_sum - 1.0).abs() <= 0.01).sum()),
    }
    return chunk[OUTPUT_COLUMNS], stats


def prepare_city(
    city: str,
    chunksize: int,
    input_override: str = "",
    output_override: str = "",
) -> Path:
    input_file = Path(input_override) if input_override else INPUT_FILES[city]
    if not input_file.exists():
        raise FileNotFoundError(f"Behavior wide file not found: {input_file}")

    if output_override:
        output_file = Path(output_override)
        if not output_file.is_absolute():
            output_file = ROOT / output_file
        output_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = ROOT / "data" / "behavior" / city
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "grid_time_style_distribution_wide_formal.csv"
    report_path = SUMMARY_DIR / f"{city}_formal_behavior_mix_report.txt"
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    row_count = 0
    zero_valid_count = 0
    share_close_rows = 0
    share_min = None
    share_max = None
    time_min = None
    time_max = None
    grid_pairs = set()
    grid_x_values = set()
    grid_y_values = set()

    if output_file.exists():
        output_file.unlink()

    for index, chunk in enumerate(pd.read_csv(input_file, chunksize=chunksize)):
        normalized, stats = normalize_chunk(chunk)
        normalized.to_csv(
            output_file,
            mode="w" if index == 0 else "a",
            index=False,
            header=index == 0,
            encoding="utf-8-sig",
        )
        row_count += int(stats["rows"])
        zero_valid_count += int(stats["zero_valid_style_count_rows"])
        share_close_rows += int(stats["share_sum_close_rows"])
        current_min = float(stats["share_sum_min"])
        current_max = float(stats["share_sum_max"])
        share_min = current_min if share_min is None or current_min < share_min else share_min
        share_max = current_max if share_max is None or current_max > share_max else share_max

        times = pd.to_datetime(normalized["time_bin"], errors="coerce").dropna()
        if not times.empty:
            current_time_min = times.min()
            current_time_max = times.max()
            time_min = current_time_min if time_min is None or current_time_min < time_min else time_min
            time_max = current_time_max if time_max is None or current_time_max > time_max else time_max

        grid_x_values.update(normalized["grid_x"].dropna().unique().tolist())
        grid_y_values.update(normalized["grid_y"].dropna().unique().tolist())
        grid_pairs.update(
            map(tuple, normalized[["grid_x", "grid_y"]].dropna().drop_duplicates().values.tolist())
        )

    close_ratio = share_close_rows / row_count if row_count else 0.0
    lines = [
        f"city: {city}",
        f"input_file: {input_file}",
        f"output_file: {output_file}",
        "noise_strategy: exclude Noise and renormalize Calm/Neutral/Aggressive by valid_style_count",
        f"rows: {row_count}",
        f"zero_valid_style_count_rows: {zero_valid_count}",
        f"time_bin_min: {time_min}",
        f"time_bin_max: {time_max}",
        f"grid_x_count: {len(grid_x_values)}",
        f"grid_y_count: {len(grid_y_values)}",
        f"grid_pair_count: {len(grid_pairs)}",
        f"valid_style_count_exists: true",
        f"noise_share_preserved: true",
        f"formal_share_sum_min: {share_min:.6f}",
        f"formal_share_sum_max: {share_max:.6f}",
        f"formal_share_sum_close_to_1_ratio: {close_ratio:.6f}",
        f"formal_share_sum_close_to_1: {close_ratio >= 0.999}",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"report: {report_path}")
    return output_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", choices=[*INPUT_FILES.keys(), "all"], required=True)
    parser.add_argument("--input", default="", help="Optional input wide CSV path for a single city run")
    parser.add_argument("--output", default="", help="Optional output formal CSV path for a single city run")
    parser.add_argument("--chunksize", type=int, default=500_000)
    args = parser.parse_args()

    if args.city == "all" and (args.input or args.output):
        raise ValueError("--input/--output can only be used when --city is a single city")

    cities: Iterable[str] = INPUT_FILES.keys() if args.city == "all" else [args.city]
    for city in cities:
        prepare_city(city, args.chunksize, args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
