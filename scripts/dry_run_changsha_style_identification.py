"""Dry-run checks for Changsha driving-style identification input.

This script reads only a small sample from the raw trajectory CSV and never
runs the full clustering pipeline.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = [
    Path(r"G:\私家车数据\processed\changsha_to_changsha_all_months.csv"),
    Path(r"D:\私家车数据\processed\changsha_to_changsha_all_months.csv"),
    Path(r"E:\OneDrive\博士工作\2.论文\驾驶行为异质性\数据处理\数据\changsha_to_changsha_all_months_1.csv"),
]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"
REPORT_PATH = SUMMARY_DIR / "changsha_style_dry_run_report.csv"

REQUIRED_COLUMNS = [
    "RecID",
    "ObjectID",
    "StartTime",
    "StartLon",
    "StartLat",
    "StopLon",
    "StopLat",
    "TravelMileage",
    "TravelOil",
    "TravelPeriod",
    "DrivePeriod",
    "avgSpeed",
    "maxSpeed",
]
OPTIONAL_COLUMNS = [
    "OverSpeedCount",
    "CelerateCount",
    "DecelerateCount",
    "SharpTurnCount",
    "StopACCOnCount",
    "posCount",
    "PeakTag",
]


def default_input() -> Path:
    for path in DEFAULT_INPUTS:
        if path.exists():
            return path
    return DEFAULT_INPUTS[0]


def inspect_input(path: Path, sample_rows: int) -> Dict[str, object]:
    if not path.exists():
        return {
            "input_csv": str(path),
            "input_exists": False,
            "sample_rows": 0,
            "missing_required_columns": ";".join(REQUIRED_COLUMNS),
            "missing_optional_columns": ";".join(OPTIONAL_COLUMNS),
            "status": "NOT_READY_INPUT_CSV_MISSING",
        }
    sample = pd.read_csv(path, nrows=sample_rows)
    columns = set(sample.columns)
    missing_required = [column for column in REQUIRED_COLUMNS if column not in columns]
    missing_optional = [column for column in OPTIONAL_COLUMNS if column not in columns]
    status = "READY_TO_RUN_FULL_IDENTIFICATION" if not missing_required and len(sample) > 0 else "NOT_READY_SCHEMA_MISMATCH"
    return {
        "input_csv": str(path),
        "input_exists": True,
        "sample_rows": len(sample),
        "missing_required_columns": ";".join(missing_required),
        "missing_optional_columns": ";".join(missing_optional),
        "status": status,
    }


def write_report(row: Dict[str, object]) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", default="")
    parser.add_argument("--sample_rows", type=int, default=10_000)
    args = parser.parse_args()

    input_path = Path(args.input_csv) if args.input_csv else default_input()
    result = inspect_input(input_path, args.sample_rows)
    write_report(result)
    for key, value in result.items():
        print(f"{key}: {value}")
    print(f"report: {REPORT_PATH}")
    return 0 if result["status"] == "READY_TO_RUN_FULL_IDENTIFICATION" else 1


if __name__ == "__main__":
    raise SystemExit(main())
