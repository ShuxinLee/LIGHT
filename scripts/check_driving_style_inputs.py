"""Check driving-style identification inputs and expected behavior outputs.

This script only inspects paths and lightweight CSV schema. It never runs the
large driving-style identification jobs and never fabricates behavior data.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"
REPORT_PATH = SUMMARY_DIR / "driving_style_input_check_report.csv"
ALTERNATE_PROCESSED_ROOTS = [
    Path(r"G:\私家车数据\processed"),
    Path(r"D:\私家车数据\processed"),
]

SCRIPT_CANDIDATES = {
    "zhengzhou": [
        Path(r"E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_zhengzhou_driving_styles.py"),
        ROOT.parent / "behavior_heterogeneity_signal_control_codex_project" / "references" / "driving_style_code" / "identify_zhengzhou_driving_styles.py",
    ],
    "shanghai": [
        Path(r"E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_shanghai_driving_styles.py"),
        ROOT.parent / "behavior_heterogeneity_signal_control_codex_project" / "references" / "driving_style_code" / "identify_shanghai_driving_styles.py",
    ],
    "chengdu": [
        Path(r"E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_chengdu_driving_styles_v6.py"),
        ROOT.parent / "behavior_heterogeneity_signal_control_codex_project" / "references" / "driving_style_code" / "identify_chengdu_driving_styles_v6.py",
    ],
}

REQUIRED_COLUMNS = {
    "RecID",
    "ObjectID",
    "StartTime",
    "StartLon",
    "StartLat",
    "StopLon",
    "StopLat",
}
TIME_CANDIDATES = {"StartTime", "StopTime", "time", "timestamp", "start_ts"}
DRIVER_TRIP_CANDIDATES = {"RecID", "ObjectID", "driver_id", "trip_id", "VehicleID", "vehicle_id"}
GRID_COLUMNS = {"grid_x", "grid_y"}
COORD_COLUMNS = {"StartLon", "StartLat", "StopLon", "StopLat"}


def first_existing(paths: Iterable[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    return next(iter(paths))


def parse_script_paths(script_path: Path) -> Tuple[str, str]:
    if not script_path.exists():
        return "", ""
    text = script_path.read_text(encoding="utf-8", errors="ignore")
    input_match = re.search(r"INPUT_CSV\s*=\s*r?[\"']([^\"']+)[\"']", text)
    output_match = re.search(r"OUTPUT_DIR\s*=\s*r?[\"']([^\"']+)[\"']", text)
    return (
        input_match.group(1) if input_match else "",
        output_match.group(1) if output_match else "",
    )


def inspect_input_csv(input_csv: str) -> Dict[str, object]:
    result: Dict[str, object] = {
        "input_readable": False,
        "sample_rows": 0,
        "missing_required_columns": "",
        "has_time_field": False,
        "has_coordinate_fields": False,
        "has_grid_fields": False,
        "has_driver_or_trip_id": False,
    }
    path = Path(input_csv)
    if not input_csv or not path.exists():
        result["missing_required_columns"] = "INPUT_CSV_MISSING"
        return result

    try:
        sample = pd.read_csv(path, nrows=1000)
    except Exception as exc:
        result["missing_required_columns"] = f"READ_ERROR: {exc}"
        return result

    columns = {str(column).strip() for column in sample.columns}
    lower_columns = {column.lower() for column in columns}
    missing = sorted(column for column in REQUIRED_COLUMNS if column not in columns)

    result["input_readable"] = True
    result["sample_rows"] = int(len(sample))
    result["missing_required_columns"] = ";".join(missing)
    result["has_time_field"] = bool({item.lower() for item in TIME_CANDIDATES} & lower_columns)
    result["has_coordinate_fields"] = all(column.lower() in lower_columns for column in COORD_COLUMNS)
    result["has_grid_fields"] = all(column.lower() in lower_columns for column in GRID_COLUMNS)
    result["has_driver_or_trip_id"] = bool({item.lower() for item in DRIVER_TRIP_CANDIDATES} & lower_columns)
    return result


def resolve_relocated_file(path_text: str) -> str:
    path = Path(path_text)
    if path_text and path.exists():
        return path_text
    for root in ALTERNATE_PROCESSED_ROOTS:
        candidate = root / path.name
        if candidate.exists():
            return str(candidate)
    return path_text


def resolve_relocated_dir(path_text: str) -> str:
    path = Path(path_text)
    if path_text and path.exists():
        return path_text
    for root in ALTERNATE_PROCESSED_ROOTS:
        candidate = root / path.name
        if candidate.exists():
            return str(candidate)
    return path_text


def inspect_scripts() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for city, candidates in SCRIPT_CANDIDATES.items():
        script_path = first_existing(candidates)
        input_csv, output_dir = parse_script_paths(script_path)
        resolved_input_csv = resolve_relocated_file(input_csv)
        resolved_output_dir = resolve_relocated_dir(output_dir)
        expected_wide = str(Path(output_dir) / "grid_time_style_distribution_wide.csv") if output_dir else ""
        resolved_expected_wide = (
            str(Path(resolved_output_dir) / "grid_time_style_distribution_wide.csv")
            if resolved_output_dir
            else ""
        )
        input_exists = bool(input_csv and Path(input_csv).exists())
        output_exists = bool(output_dir and Path(output_dir).exists())
        wide_exists = bool(expected_wide and Path(expected_wide).exists())
        resolved_input_exists = bool(resolved_input_csv and Path(resolved_input_csv).exists())
        resolved_output_exists = bool(resolved_output_dir and Path(resolved_output_dir).exists())
        resolved_wide_exists = bool(resolved_expected_wide and Path(resolved_expected_wide).exists())
        dry_run = inspect_input_csv(resolved_input_csv)
        status = (
            "READY_TO_INSPECT_WIDE"
            if resolved_wide_exists
            else "NOT_READY: missing raw trajectory input for driving style identification."
        )
        if resolved_input_exists and not resolved_wide_exists:
            status = "INPUT_EXISTS_BUT_WIDE_MISSING: rerun identification script after user confirmation."
        path_resolution_note = ""
        if input_csv != resolved_input_csv or output_dir != resolved_output_dir:
            path_resolution_note = "Resolved to alternate processed root; do not run script until hardcoded paths are updated or mirrored."

        row: Dict[str, object] = {
            "city": city,
            "script_path": str(script_path),
            "script_exists": script_path.exists(),
            "input_csv": input_csv,
            "input_csv_exists": input_exists,
            "output_dir": output_dir,
            "output_dir_exists": output_exists,
            "expected_wide_file": expected_wide,
            "expected_wide_file_exists": wide_exists,
            "resolved_input_csv": resolved_input_csv,
            "resolved_input_csv_exists": resolved_input_exists,
            "resolved_output_dir": resolved_output_dir,
            "resolved_output_dir_exists": resolved_output_exists,
            "resolved_expected_wide_file": resolved_expected_wide,
            "resolved_expected_wide_file_exists": resolved_wide_exists,
            "recommended_command": f'D:\\Anconda\\envs\\libsignal_bha\\python.exe "{script_path}"',
            "path_resolution_note": path_resolution_note,
            "status": status,
        }
        row.update(dry_run)
        rows.append(row)
    return rows


def write_report(rows: List[Dict[str, object]], path: Path = REPORT_PATH) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "city",
        "script_path",
        "script_exists",
        "input_csv",
        "input_csv_exists",
        "output_dir",
        "output_dir_exists",
        "expected_wide_file",
        "expected_wide_file_exists",
        "resolved_input_csv",
        "resolved_input_csv_exists",
        "resolved_output_dir",
        "resolved_output_dir_exists",
        "resolved_expected_wide_file",
        "resolved_expected_wide_file_exists",
        "input_readable",
        "sample_rows",
        "missing_required_columns",
        "has_time_field",
        "has_coordinate_fields",
        "has_grid_fields",
        "has_driver_or_trip_id",
        "recommended_command",
        "path_resolution_note",
        "status",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(REPORT_PATH))
    args = parser.parse_args()

    rows = inspect_scripts()
    write_report(rows, Path(args.report))
    for row in rows:
        print(
            f"{row['city']}: input_exists={row['input_csv_exists']} "
            f"output_exists={row['output_dir_exists']} wide_exists={row['expected_wide_file_exists']} "
            f"resolved_wide_exists={row['resolved_expected_wide_file_exists']}"
        )
        print(f"  INPUT_CSV={row['input_csv']}")
        print(f"  RESOLVED_INPUT_CSV={row['resolved_input_csv']}")
        print(f"  OUTPUT_DIR={row['output_dir']}")
        print(f"  RESOLVED_OUTPUT_DIR={row['resolved_output_dir']}")
        print(f"  status={row['status']}")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
