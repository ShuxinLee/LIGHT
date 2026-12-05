"""Search for candidate same-city SUMO net.xml files.

This script only inventories networks. It does not modify experiment configs or
claim that a network is formally matched to behavior data.
"""

from __future__ import annotations

import argparse
import csv
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"
REPORT_PATH = SUMMARY_DIR / "city_sumo_network_candidates.csv"
SEARCH_ROOTS = [
    Path(r"E:\OneDrive"),
    Path(r"E:\OneDrive\博士工作"),
    Path(r"E:\OneDrive\博士研究生"),
    Path("D:\\"),
    Path("G:\\"),
]
CITY_KEYWORDS = {
    "shanghai": ["shanghai", "上海"],
    "zhengzhou": ["zhengzhou", "郑州"],
    "chengdu": ["chengdu", "成都"],
    "changsha": ["changsha", "长沙"],
}


def guess_city(path: Path) -> str:
    lower = str(path).lower()
    for city, keywords in CITY_KEYWORDS.items():
        if any(keyword.lower() in lower for keyword in keywords):
            return city
    return "unknown"


def inspect_net_xml(path: Path) -> Dict[str, object]:
    junction_count = 0
    tls_count = 0
    min_x = max_x = min_y = max_y = None
    tl_logic_ids = set()
    try:
        for event, elem in ET.iterparse(path, events=("end",)):
            if elem.tag == "tlLogic":
                tl_id = elem.attrib.get("id")
                if tl_id:
                    tl_logic_ids.add(tl_id)
            elif elem.tag == "junction":
                junction_count += 1
                if elem.attrib.get("type") == "traffic_light":
                    tls_count += 1
                try:
                    x = float(elem.attrib.get("x", "nan"))
                    y = float(elem.attrib.get("y", "nan"))
                    if x == x and y == y:
                        min_x = x if min_x is None or x < min_x else min_x
                        max_x = x if max_x is None or x > max_x else max_x
                        min_y = y if min_y is None or y < min_y else min_y
                        max_y = y if max_y is None or y > max_y else max_y
                except ValueError:
                    pass
            elem.clear()
    except Exception as exc:
        return {
            "junction_count": 0,
            "tls_count": 0,
            "coordinate_boundary": "",
            "parse_error": str(exc),
        }
    tls_count = max(tls_count, len(tl_logic_ids))
    boundary = "" if min_x is None else f"x=[{min_x},{max_x}], y=[{min_y},{max_y}]"
    return {
        "junction_count": junction_count,
        "tls_count": tls_count,
        "coordinate_boundary": boundary,
        "parse_error": "",
    }


def iter_net_files(roots: Iterable[Path]) -> Iterable[Path]:
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [item for item in dirs if item not in {".git", "__pycache__", "$RECYCLE.BIN"}]
            for name in files:
                lower = name.lower()
                if not (lower.endswith(".net.xml") or lower == "net.xml"):
                    continue
                path = Path(current) / name
                if path in seen:
                    continue
                seen.add(path)
                yield path


def search(roots: Iterable[Path]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in iter_net_files(roots):
        city = guess_city(path)
        stat = path.stat()
        info = inspect_net_xml(path)
        candidate = city in {"shanghai", "zhengzhou", "chengdu"} and int(info["tls_count"]) > 0
        rows.append(
            {
                "city_guess": city,
                "net_xml_path": str(path),
                "file_size": stat.st_size,
                "last_modified": stat.st_mtime,
                "junction_count": info["junction_count"],
                "tls_count": info["tls_count"],
                "coordinate_boundary": info["coordinate_boundary"],
                "is_candidate_for_formal_mapping": candidate,
                "parse_error": info["parse_error"],
            }
        )
    return rows


def write_report(rows: List[Dict[str, object]], path: Path = REPORT_PATH) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "city_guess",
        "net_xml_path",
        "file_size",
        "last_modified",
        "junction_count",
        "tls_count",
        "coordinate_boundary",
        "is_candidate_for_formal_mapping",
        "parse_error",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append", default=[], help="Additional or replacement root")
    parser.add_argument("--report", default=str(REPORT_PATH))
    args = parser.parse_args()

    roots = [Path(item) for item in args.root] if args.root else SEARCH_ROOTS
    rows = search(roots)
    write_report(rows, Path(args.report))
    print(f"report: {args.report}")
    print(f"net_xml_count: {len(rows)}")
    for row in rows:
        if row["is_candidate_for_formal_mapping"]:
            print(f"CANDIDATE {row['city_guess']}: {row['net_xml_path']} tls={row['tls_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
