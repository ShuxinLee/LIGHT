"""Build formal Changsha4x4 signal-intersection to behavior-grid mapping.

The script converts SUMO x/y to lon/lat through sumolib, then applies the same
grid rule used by the Changsha driving-style identification pipeline. It never
uses SUMO x/y directly as behavior grid coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import sumolib


ROOT = Path(__file__).resolve().parents[1]
NET_XML = ROOT / "data" / "raw_data" / "changsha4x4" / "changsha4x4.net.xml"
METADATA_JSON = ROOT / "data" / "behavior" / "changsha" / "behavior_grid_metadata.json"
BEHAVIOR_FILE = ROOT / "data" / "behavior" / "changsha" / "grid_time_style_distribution_wide_formal.csv"
OUTPUT_MAPPING = ROOT / "data" / "behavior" / "changsha" / "intersection_grid_mapping.csv"
REPORT_PATH = ROOT / "outputs" / "behavior_signal_summary" / "changsha4x4_intersection_grid_mapping_report.csv"


def signal_intersections(net_xml: Path) -> List[Tuple[str, float, float]]:
    net = sumolib.net.readNet(str(net_xml))
    rows: List[Tuple[str, float, float]] = []
    for node in net.getNodes():
        if node.getType() != "traffic_light":
            continue
        x, y = node.getCoord()
        rows.append((node.getID(), float(x), float(y)))
    return sorted(rows)


def load_available_grids(behavior_file: Path) -> pd.DataFrame:
    chunks: List[pd.DataFrame] = []
    for chunk in pd.read_csv(behavior_file, usecols=["grid_x", "grid_y"], chunksize=500_000):
        chunks.append(chunk.dropna().drop_duplicates())
    grid = pd.concat(chunks, ignore_index=True).drop_duplicates()
    grid["grid_x"] = pd.to_numeric(grid["grid_x"], errors="coerce").astype("Int64")
    grid["grid_y"] = pd.to_numeric(grid["grid_y"], errors="coerce").astype("Int64")
    grid = grid.dropna().astype({"grid_x": int, "grid_y": int}).reset_index(drop=True)
    return grid


def compute_grid(lon: float, lat: float, metadata: Dict[str, float]) -> Tuple[int, int]:
    grid_x = math.floor(((lon - metadata["min_lon"]) * metadata["meters_per_deg_lon"]) / metadata["grid_size_m"])
    grid_y = math.floor(((lat - metadata["min_lat"]) * metadata["meters_per_deg_lat"]) / metadata["grid_size_m"])
    return int(grid_x), int(grid_y)


def nearest_grid(
    computed_grid_x: int,
    computed_grid_y: int,
    available_grid: pd.DataFrame,
    grid_size_m: float,
) -> Tuple[int, int, float]:
    dx = available_grid["grid_x"].astype(float) - float(computed_grid_x)
    dy = available_grid["grid_y"].astype(float) - float(computed_grid_y)
    distance = ((dx * grid_size_m) ** 2 + (dy * grid_size_m) ** 2) ** 0.5
    idx = int(distance.idxmin())
    row = available_grid.loc[idx]
    return int(row["grid_x"]), int(row["grid_y"]), float(distance.loc[idx])


def write_not_ready(intersections: Iterable[Tuple[str, float, float]], note: str, output_mapping: Path) -> None:
    rows = [
        {
            "intersection_id": intersection_id,
            "grid_x": "",
            "grid_y": "",
            "computed_grid_x": "",
            "computed_grid_y": "",
            "intersection_x": x,
            "intersection_y": y,
            "intersection_lon": "",
            "intersection_lat": "",
            "mapping_method": "template_only",
            "distance_to_grid_m": "",
            "note": note,
        }
        for intersection_id, x, y in intersections
    ]
    output_mapping.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_mapping, index=False, encoding="utf-8-sig")
    frame.to_csv(REPORT_PATH, index=False, encoding="utf-8-sig")
    print(f"status: {note}")
    print(f"mapping_template: {output_mapping}")
    print(f"report: {REPORT_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--net_xml", default=str(NET_XML))
    parser.add_argument("--metadata", default=str(METADATA_JSON))
    parser.add_argument("--behavior_file", default=str(BEHAVIOR_FILE))
    parser.add_argument("--output", default=str(OUTPUT_MAPPING))
    args = parser.parse_args()

    net_xml = Path(args.net_xml)
    metadata_path = Path(args.metadata)
    behavior_file = Path(args.behavior_file)
    output_mapping = Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output

    intersections = signal_intersections(net_xml)
    if not metadata_path.exists():
        write_not_ready(intersections, "NOT_READY_BEHAVIOR_GRID_METADATA_MISSING", output_mapping)
        return 1
    if not behavior_file.exists():
        write_not_ready(intersections, "NOT_READY_BEHAVIOR_FILE_MISSING", output_mapping)
        return 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    grid_size_m = float(metadata["grid_size_m"])
    available_grid = load_available_grids(behavior_file)
    available_pairs = set(zip(available_grid["grid_x"].tolist(), available_grid["grid_y"].tolist()))

    try:
        net = sumolib.net.readNet(str(net_xml))
        rows = []
        for intersection_id, x, y in intersections:
            lon, lat = net.convertXY2LonLat(x, y)
            computed_grid_x, computed_grid_y = compute_grid(float(lon), float(lat), metadata)
            if (computed_grid_x, computed_grid_y) in available_pairs:
                grid_x = computed_grid_x
                grid_y = computed_grid_y
                mapping_method = "exact_behavior_grid"
                distance_to_grid_m = 0.0
            else:
                grid_x, grid_y, distance_to_grid_m = nearest_grid(
                    computed_grid_x, computed_grid_y, available_grid, grid_size_m
                )
                mapping_method = "nearest_available_behavior_grid"
            rows.append(
                {
                    "intersection_id": intersection_id,
                    "grid_x": grid_x,
                    "grid_y": grid_y,
                    "computed_grid_x": computed_grid_x,
                    "computed_grid_y": computed_grid_y,
                    "intersection_x": x,
                    "intersection_y": y,
                    "intersection_lon": float(lon),
                    "intersection_lat": float(lat),
                    "mapping_method": mapping_method,
                    "distance_to_grid_m": distance_to_grid_m,
                    "note": "FORMAL_CHANGSHA_MAPPING_BY_SUMO_PROJECTION_AND_BEHAVIOR_GRID_METADATA",
                }
            )
    except Exception as exc:
        write_not_ready(intersections, f"NOT_READY_COORDINATE_SYSTEM_UNCONFIRMED: {exc}", output_mapping)
        return 1

    frame = pd.DataFrame(rows)
    output_mapping.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_mapping, index=False, encoding="utf-8-sig")
    frame.to_csv(REPORT_PATH, index=False, encoding="utf-8-sig")

    print(f"mapping: {output_mapping}")
    print(f"report: {REPORT_PATH}")
    print(f"intersections: {len(frame)}")
    print(f"mapping_methods: {frame['mapping_method'].value_counts().to_dict()}")
    print(f"max_distance_to_grid_m: {frame['distance_to_grid_m'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
