"""Inspect signalized intersections from a SUMO net.xml file.

The script prefers the project SUMO sim config used by `-n sumo1x1`, but it
also accepts an explicit net.xml path. It writes only an inspection report and
does not modify experiment behavior.
"""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"
REPORT_PATH = SUMMARY_DIR / "signal_intersections_report.csv"
DEFAULT_SIM_CONFIG = ROOT / "configs" / "sim" / "sumo1x1.cfg"


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = [ROOT / value, ROOT / "data" / value]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def find_net_from_sim_config(sim_config: Path) -> Optional[Path]:
    if not sim_config.exists():
        return None
    with sim_config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    roadnet = config.get("roadnetFile")
    if not roadnet:
        return None
    return resolve_project_path(str(roadnet))


def inspect_net_xml(net_file: Path) -> List[Dict[str, str]]:
    tree = ET.parse(net_file)
    root = tree.getroot()

    tls_ids = {item.attrib.get("id", "") for item in root.findall("tlLogic")}
    rows: List[Dict[str, str]] = []
    for junction in root.findall("junction"):
        if junction.attrib.get("type") != "traffic_light":
            continue
        intersection_id = junction.attrib.get("id", "")
        if not intersection_id:
            continue
        rows.append(
            {
                "intersection_id": intersection_id,
                "tls_id": intersection_id if intersection_id in tls_ids else "",
                "x": junction.attrib.get("x", ""),
                "y": junction.attrib.get("y", ""),
                "source_net_file": str(net_file),
            }
        )

    if not rows:
        for tls_id in sorted(tls_ids):
            rows.append(
                {
                    "intersection_id": tls_id,
                    "tls_id": tls_id,
                    "x": "",
                    "y": "",
                    "source_net_file": str(net_file),
                }
            )
    return rows


def write_report(rows: List[Dict[str, str]]) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["intersection_id", "tls_id", "x", "y", "source_net_file"]
    with REPORT_PATH.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim_config", default=str(DEFAULT_SIM_CONFIG), help="SUMO sim cfg file")
    parser.add_argument("--net_file", default="", help="Explicit SUMO net.xml path")
    args = parser.parse_args()

    net_file = Path(args.net_file) if args.net_file else find_net_from_sim_config(Path(args.sim_config))
    if net_file is None:
        print(f"[WARN] Could not find roadnetFile from sim config: {args.sim_config}")
        return 1
    if not net_file.is_absolute():
        net_file = resolve_project_path(str(net_file))
    if not net_file.exists():
        print(f"[WARN] net.xml does not exist: {net_file}")
        return 1

    rows = inspect_net_xml(net_file)
    write_report(rows)
    print(f"[PASS] net_file={net_file}")
    print(f"[PASS] signalized_intersections={len(rows)}")
    print(f"[PASS] report={REPORT_PATH}")
    for row in rows:
        print(f"{row['intersection_id']}\ttls_id={row['tls_id']}\tx={row['x']}\ty={row['y']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
