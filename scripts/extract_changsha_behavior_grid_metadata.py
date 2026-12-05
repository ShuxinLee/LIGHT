"""Extract Changsha behavior-grid metadata from the driving-style pipeline.

The metadata is derived with the same midpoint lon/lat and grid formula used
by identify_changsha_driving_styles_v6.py. It does not modify RL state, reward,
action, or any signal-control algorithm.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import duckdb


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "references" / "driving_style_code" / "identify_changsha_driving_styles_v6.py"
OUTPUT_JSON = ROOT / "data" / "behavior" / "changsha" / "behavior_grid_metadata.json"
REPORT_PATH = ROOT / "outputs" / "behavior_signal_summary" / "changsha_behavior_grid_metadata_report.txt"


def read_script_constants(script_path: Path) -> Dict[str, object]:
    module = ast.parse(script_path.read_text(encoding="utf-8-sig"))
    wanted = {"INPUT_CSV", "GRID_SIZE_M", "TIME_BIN_MIN"}
    values: Dict[str, object] = {}
    for node in module.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in wanted:
                values[target.id] = ast.literal_eval(node.value)
    missing = sorted(wanted - set(values))
    if missing:
        raise KeyError(f"Missing constants in {script_path}: {missing}")
    return values


def compute_bbox(input_csv: Path) -> Tuple[float, float, float, float, float]:
    query = f"""
    WITH base AS (
        SELECT
            CAST(StartLon AS DOUBLE) AS StartLon,
            CAST(StartLat AS DOUBLE) AS StartLat,
            CAST(StopLon AS DOUBLE) AS StopLon,
            CAST(StopLat AS DOUBLE) AS StopLat
        FROM read_csv_auto('{str(input_csv).replace("'", "''")}', union_by_name=true, sample_size=-1)
        WHERE StartLon IS NOT NULL AND StartLat IS NOT NULL
          AND StopLon IS NOT NULL AND StopLat IS NOT NULL
    )
    SELECT
        MIN((StartLon + StopLon) / 2.0) AS min_lon,
        MAX((StartLon + StopLon) / 2.0) AS max_lon,
        MIN((StartLat + StopLat) / 2.0) AS min_lat,
        MAX((StartLat + StopLat) / 2.0) AS max_lat,
        AVG((StartLat + StopLat) / 2.0) AS lat0
    FROM base
    """
    con = duckdb.connect()
    try:
        row = con.execute(query).fetchone()
    finally:
        con.close()
    if row is None or any(value is None for value in row):
        raise ValueError(f"Could not compute Changsha behavior-grid bounds from {input_csv}")
    return tuple(float(value) for value in row)  # type: ignore[return-value]


def main() -> int:
    constants = read_script_constants(SCRIPT_PATH)
    input_csv = Path(str(constants["INPUT_CSV"]))
    grid_size_m = int(constants["GRID_SIZE_M"])
    time_bin_min = int(constants["TIME_BIN_MIN"])
    if not input_csv.exists():
        raise FileNotFoundError(f"INPUT_CSV does not exist: {input_csv}")

    min_lon, max_lon, min_lat, max_lat, lat0 = compute_bbox(input_csv)
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))
    meters_per_deg_lat = 110540.0
    generation_rule = (
        "grid_x = floor(((lon - min_lon) * meters_per_deg_lon) / grid_size_m); "
        "grid_y = floor(((lat - min_lat) * meters_per_deg_lat) / grid_size_m)"
    )

    metadata = {
        "input_csv": str(input_csv),
        "grid_size_m": grid_size_m,
        "time_bin_min": time_bin_min,
        "min_lon": min_lon,
        "max_lon": max_lon,
        "min_lat": min_lat,
        "max_lat": max_lat,
        "lat0": lat0,
        "meters_per_deg_lon": meters_per_deg_lon,
        "meters_per_deg_lat": meters_per_deg_lat,
        "generation_rule": generation_rule,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "Changsha behavior grid metadata",
        "Status: PASS",
        f"script_path: {SCRIPT_PATH}",
        f"input_csv: {input_csv}",
        f"grid_size_m: {grid_size_m}",
        f"time_bin_min: {time_bin_min}",
        f"min_lon: {min_lon}",
        f"max_lon: {max_lon}",
        f"min_lat: {min_lat}",
        f"max_lat: {max_lat}",
        f"lat0: {lat0}",
        f"meters_per_deg_lon: {meters_per_deg_lon}",
        f"meters_per_deg_lat: {meters_per_deg_lat}",
        f"generation_rule: {generation_rule}",
        f"output_json: {OUTPUT_JSON}",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
