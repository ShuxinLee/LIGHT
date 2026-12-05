"""Inspect Changsha4x4 SUMO projection and lon/lat conversion readiness."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import sumolib


ROOT = Path(__file__).resolve().parents[1]
NET_XML = ROOT / "data" / "raw_data" / "changsha4x4" / "changsha4x4.net.xml"
REPORT_PATH = ROOT / "outputs" / "behavior_signal_summary" / "changsha4x4_projection_report.txt"


def read_location(net_xml: Path) -> Dict[str, str]:
    root = ET.parse(net_xml).getroot()
    location = root.find("location")
    return dict(location.attrib) if location is not None else {}


def signal_junctions(net_xml: Path) -> List[Tuple[str, float, float]]:
    root = ET.parse(net_xml).getroot()
    rows: List[Tuple[str, float, float]] = []
    for junction in root.findall("junction"):
        if junction.attrib.get("type") != "traffic_light":
            continue
        rows.append(
            (
                junction.attrib.get("id", ""),
                float(junction.attrib.get("x", "nan")),
                float(junction.attrib.get("y", "nan")),
            )
        )
    return sorted(rows)


def main() -> int:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not NET_XML.exists():
        lines = [f"Status: FAIL", f"Reason: net.xml not found: {NET_XML}"]
        REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 1

    location = read_location(NET_XML)
    rows = signal_junctions(NET_XML)
    lines = [
        "Changsha4x4 projection inspection",
        f"net_xml: {NET_XML}",
        f"netOffset: {location.get('netOffset', '')}",
        f"convBoundary: {location.get('convBoundary', '')}",
        f"origBoundary: {location.get('origBoundary', '')}",
        f"projParameter: {location.get('projParameter', '')}",
        f"traffic_light_count: {len(rows)}",
    ]

    try:
        net = sumolib.net.readNet(str(NET_XML))
        converted = []
        for intersection_id, x, y in rows:
            lon, lat = net.convertXY2LonLat(x, y)
            converted.append((intersection_id, x, y, float(lon), float(lat)))
        lines.append("xy_to_lonlat_status: PASS")
        lines.append("intersection_id,x,y,lon,lat")
        for intersection_id, x, y, lon, lat in converted:
            lines.append(f"{intersection_id},{x},{y},{lon},{lat}")
        status_code = 0
    except Exception as exc:
        lines.append("xy_to_lonlat_status: NOT_READY_COORDINATE_SYSTEM_UNCONFIRMED")
        lines.append(f"conversion_error: {exc}")
        status_code = 1

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return status_code


if __name__ == "__main__":
    raise SystemExit(main())
