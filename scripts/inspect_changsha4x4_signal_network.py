"""Inspect the Changsha4x4 SUMO network for formal behavior-signal experiments."""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
CHANGSHA_DIR = ROOT / "data" / "raw_data" / "changsha4x4"
NET_XML = CHANGSHA_DIR / "changsha4x4.net.xml"
SIM_CONFIG = ROOT / "configs" / "sim" / "changsha4x4.cfg"
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"
NETWORK_REPORT = SUMMARY_DIR / "changsha4x4_network_report.csv"
INTERSECTION_REPORT = SUMMARY_DIR / "changsha4x4_signal_intersections_report.csv"


def inspect_net(net_xml: Path) -> Dict[str, object]:
    tree = ET.parse(net_xml)
    root = tree.getroot()
    junctions = root.findall("junction")
    tl_logic = root.findall("tlLogic")
    xs: List[float] = []
    ys: List[float] = []
    for junction in junctions:
        try:
            xs.append(float(junction.attrib.get("x", "nan")))
            ys.append(float(junction.attrib.get("y", "nan")))
        except ValueError:
            pass
    traffic_junctions = [item for item in junctions if item.attrib.get("type") == "traffic_light"]
    boundary = "" if not xs else f"x=[{min(xs)},{max(xs)}], y=[{min(ys)},{max(ys)}]"
    return {
        "junction_count": len(junctions),
        "traffic_light_count": max(len(traffic_junctions), len(tl_logic)),
        "is_16_signal_intersections": max(len(traffic_junctions), len(tl_logic)) == 16,
        "coordinate_boundary": boundary,
    }


def lane_count_by_edge_endpoint(root: ET.Element) -> Tuple[Dict[str, int], Dict[str, int]]:
    incoming: Dict[str, int] = {}
    outgoing: Dict[str, int] = {}
    for edge in root.findall("edge"):
        if edge.attrib.get("function") == "internal":
            continue
        from_node = edge.attrib.get("from")
        to_node = edge.attrib.get("to")
        lane_count = len(edge.findall("lane"))
        if to_node:
            incoming[to_node] = incoming.get(to_node, 0) + lane_count
        if from_node:
            outgoing[from_node] = outgoing.get(from_node, 0) + lane_count
    return incoming, outgoing


def inspect_intersections(net_xml: Path) -> List[Dict[str, object]]:
    tree = ET.parse(net_xml)
    root = tree.getroot()
    incoming_counts, outgoing_counts = lane_count_by_edge_endpoint(root)
    phase_counts = {logic.attrib.get("id", ""): len(logic.findall("phase")) for logic in root.findall("tlLogic")}
    rows: List[Dict[str, object]] = []
    for junction in root.findall("junction"):
        if junction.attrib.get("type") != "traffic_light":
            continue
        intersection_id = junction.attrib.get("id", "")
        rows.append(
            {
                "intersection_id": intersection_id,
                "x": junction.attrib.get("x", ""),
                "y": junction.attrib.get("y", ""),
                "incoming_lanes": incoming_counts.get(intersection_id, 0),
                "outgoing_lanes": outgoing_counts.get(intersection_id, 0),
                "phase_count": phase_counts.get(intersection_id, 0),
            }
        )
    return rows


def write_network_report() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    route_files = sorted(str(path) for path in CHANGSHA_DIR.glob("*.rou.xml"))
    cfg_files = sorted(str(path) for path in list(CHANGSHA_DIR.glob("*.sumocfg")) + list(CHANGSHA_DIR.glob("*.cfg")))
    json_files = sorted(str(path) for path in CHANGSHA_DIR.glob("*.json"))
    sim_reference_ok = False
    if SIM_CONFIG.exists():
        with SIM_CONFIG.open("r", encoding="utf-8") as handle:
            sim_config = json.load(handle)
        sim_reference_ok = sim_config.get("roadnetFile") == "raw_data/changsha4x4/changsha4x4.net.xml"
    net_info = inspect_net(NET_XML)
    with NETWORK_REPORT.open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = [
            "net_xml_path",
            "route_files",
            "sumocfg_cfg_files",
            "json_files",
            "can_be_referenced_by_libsignal_config",
            "junction_count",
            "traffic_light_count",
            "is_16_signal_intersections",
            "coordinate_boundary",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "net_xml_path": str(NET_XML),
                "route_files": ";".join(route_files),
                "sumocfg_cfg_files": ";".join(cfg_files),
                "json_files": ";".join(json_files),
                "can_be_referenced_by_libsignal_config": sim_reference_ok,
                **net_info,
            }
        )


def write_intersection_report(rows: List[Dict[str, object]]) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    with INTERSECTION_REPORT.open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = ["intersection_id", "x", "y", "incoming_lanes", "outgoing_lanes", "phase_count"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    if not NET_XML.exists():
        print(f"[FAIL] Missing Changsha4x4 net.xml: {NET_XML}")
        return 1
    write_network_report()
    rows = inspect_intersections(NET_XML)
    write_intersection_report(rows)
    print(f"[PASS] net_xml={NET_XML}")
    print(f"[PASS] traffic_light_count={len(rows)}")
    print(f"[PASS] is_16_signal_intersections={len(rows) == 16}")
    print(f"[PASS] network_report={NETWORK_REPORT}")
    print(f"[PASS] intersection_report={INTERSECTION_REPORT}")
    for row in rows:
        print(
            f"{row['intersection_id']}\tx={row['x']}\ty={row['y']}\t"
            f"in={row['incoming_lanes']}\tout={row['outgoing_lanes']}\tphases={row['phase_count']}"
        )
    return 0 if len(rows) == 16 else 1


if __name__ == "__main__":
    raise SystemExit(main())
