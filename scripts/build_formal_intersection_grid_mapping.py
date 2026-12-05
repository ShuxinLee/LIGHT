"""Build or template a formal intersection-to-behavior-grid mapping.

By default this script refuses to create a formal mapping unless the coordinate
system is explicitly confirmed. This prevents treating unrelated SUMO networks
as same-city empirical networks.
"""

from __future__ import annotations

import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def read_signal_intersections(net_xml: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    tree = ET.parse(net_xml)
    root = tree.getroot()
    tl_logic_ids = {item.attrib.get("id", "") for item in root.findall("tlLogic")}
    for junction in root.findall("junction"):
        if junction.attrib.get("type") != "traffic_light":
            continue
        intersection_id = junction.attrib.get("id", "")
        if not intersection_id:
            continue
        rows.append(
            {
                "intersection_id": intersection_id,
                "intersection_x": float(junction.attrib.get("x", "nan")),
                "intersection_y": float(junction.attrib.get("y", "nan")),
                "tls_id": intersection_id if intersection_id in tl_logic_ids else "",
            }
        )
    if not rows:
        for tl_id in sorted(tl_logic_ids):
            rows.append(
                {
                    "intersection_id": tl_id,
                    "intersection_x": math.nan,
                    "intersection_y": math.nan,
                    "tls_id": tl_id,
                }
            )
    return rows


def read_behavior_grid(behavior_file: Path) -> pd.DataFrame:
    frame = pd.read_csv(behavior_file, usecols=["grid_x", "grid_y"])
    return frame.dropna().drop_duplicates().reset_index(drop=True)


def nearest_grid(intersection_x: float, intersection_y: float, grid_points: pd.DataFrame) -> Tuple[object, object, float]:
    dx = grid_points["grid_center_x"] - intersection_x
    dy = grid_points["grid_center_y"] - intersection_y
    dist = (dx * dx + dy * dy) ** 0.5
    idx = dist.idxmin()
    row = grid_points.loc[idx]
    return row["grid_x"], row["grid_y"], float(dist.loc[idx])


def write_mapping(rows: List[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "intersection_id",
        "grid_x",
        "grid_y",
        "intersection_x",
        "intersection_y",
        "mapping_method",
        "distance_to_grid",
        "note",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", choices=["zhengzhou", "shanghai", "chengdu"], required=True)
    parser.add_argument("--net_xml", required=True)
    parser.add_argument("--behavior_file", required=True)
    parser.add_argument("--confirm_coordinate_system", action="store_true")
    parser.add_argument("--grid_xy_are_coordinates", action="store_true")
    parser.add_argument("--grid_origin_x", type=float)
    parser.add_argument("--grid_origin_y", type=float)
    parser.add_argument("--grid_size_x", type=float)
    parser.add_argument("--grid_size_y", type=float)
    args = parser.parse_args()

    net_xml = Path(args.net_xml)
    behavior_file = Path(args.behavior_file)
    output_path = ROOT / "data" / "behavior" / args.city / "intersection_grid_mapping.csv"
    if not net_xml.exists():
        raise FileNotFoundError(net_xml)
    if not behavior_file.exists():
        raise FileNotFoundError(behavior_file)

    intersections = read_signal_intersections(net_xml)
    grid = read_behavior_grid(behavior_file)

    can_map = args.confirm_coordinate_system and (
        args.grid_xy_are_coordinates
        or all(value is not None for value in [args.grid_origin_x, args.grid_origin_y, args.grid_size_x, args.grid_size_y])
    )

    if not can_map:
        rows = [
            {
                "intersection_id": item["intersection_id"],
                "grid_x": "",
                "grid_y": "",
                "intersection_x": item["intersection_x"],
                "intersection_y": item["intersection_y"],
                "mapping_method": "template_only",
                "distance_to_grid": "",
                "note": "NOT_READY_COORDINATE_SYSTEM_UNCONFIRMED",
            }
            for item in intersections
        ]
        write_mapping(rows, output_path)
        print(f"template: {output_path}")
        print("status: NOT_READY_COORDINATE_SYSTEM_UNCONFIRMED")
        return 1

    if args.grid_xy_are_coordinates:
        grid["grid_center_x"] = pd.to_numeric(grid["grid_x"], errors="coerce")
        grid["grid_center_y"] = pd.to_numeric(grid["grid_y"], errors="coerce")
        method = "nearest_neighbor_grid_xy_coordinates"
    else:
        grid["grid_center_x"] = args.grid_origin_x + (pd.to_numeric(grid["grid_x"], errors="coerce") + 0.5) * args.grid_size_x
        grid["grid_center_y"] = args.grid_origin_y + (pd.to_numeric(grid["grid_y"], errors="coerce") + 0.5) * args.grid_size_y
        method = "nearest_neighbor_confirmed_grid_origin_size"
    grid = grid.dropna(subset=["grid_center_x", "grid_center_y"])

    rows = []
    for item in intersections:
        grid_x, grid_y, distance = nearest_grid(item["intersection_x"], item["intersection_y"], grid)
        rows.append(
            {
                "intersection_id": item["intersection_id"],
                "grid_x": grid_x,
                "grid_y": grid_y,
                "intersection_x": item["intersection_x"],
                "intersection_y": item["intersection_y"],
                "mapping_method": method,
                "distance_to_grid": distance,
                "note": "FORMAL_MAPPING_REQUIRES_USER_CONFIRMED_COORDINATE_SYSTEM",
            }
        )
    write_mapping(rows, output_path)
    print(f"mapping: {output_path}")
    print(f"intersections: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
