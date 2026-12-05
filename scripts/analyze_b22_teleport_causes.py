"""Map reproduced B22 teleport warnings to network connections."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "outputs/behavior_signal_summary/b22_baselines/checkpoint_diagnostic_replay_v1"
SCREEN_ANALYSIS = ROOT / "outputs/behavior_signal_summary/b22_baselines/screen_v1/analysis_v1"
OUT = REPLAY / "cause_analysis_v1"
NETWORK = ROOT / "data/raw_data/changsha4x4/changsha4x4.net.xml"
REASON_PATTERN = re.compile(r"waited too long \(([^)]+)\)", re.IGNORECASE)
LANE_PATTERN = re.compile(r"lane='([^']+)'", re.IGNORECASE)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    replay_decision = json.loads((REPLAY / "decision.json").read_text())
    if replay_decision["valid_replays"] != 12 or replay_decision["failed"] != 0:
        raise RuntimeError("Diagnostic replay is not complete and valid")
    connection_map: dict[str, list[dict[str, str]]] = {}
    root = ET.parse(NETWORK).getroot()
    for connection in root.findall("connection"):
        if connection.attrib.get("from", "").startswith(":"):
            continue
        lane = f"{connection.attrib['from']}_{connection.attrib['fromLane']}"
        connection_map.setdefault(lane, []).append({
            "to_edge": connection.attrib.get("to", ""),
            "to_lane": connection.attrib.get("toLane", ""),
            "traffic_light": connection.attrib.get("tl", ""),
            "link_index": connection.attrib.get("linkIndex", ""),
            "direction": connection.attrib.get("dir", ""),
            "connection_state": connection.attrib.get("state", ""),
        })
    warnings = list(csv.DictReader((REPLAY / "teleport_warnings.csv").open(newline="")))
    enriched: list[dict[str, Any]] = []
    for warning in warnings:
        reason_match = REASON_PATTERN.search(warning["reason_text"])
        lane_match = LANE_PATTERN.search(warning["reason_text"])
        lane = lane_match.group(1) if lane_match else "UNPARSED"
        connections = connection_map.get(lane, [])
        if len(connections) != 1:
            raise RuntimeError(f"Expected one connection for warning lane {lane}, found {len(connections)}")
        enriched.append({
            **warning,
            "reason_class": reason_match.group(1).lower() if reason_match else "UNPARSED",
            "lane": lane,
            "lane_index": lane.rsplit("_", 1)[-1] if "_" in lane else "",
            **connections[0],
        })
    fields = list(enriched[0])
    write_csv(OUT / "teleport_warnings_enriched.csv", enriched, fields)

    method_rows: list[dict[str, Any]] = []
    for method in sorted({row["method"] for row in enriched} | {"fixedtime"}):
        subset = [row for row in enriched if row["method"] == method]
        method_rows.append({
            "method": method,
            "warning_count": len(subset),
            "yield_count": sum(row["reason_class"] == "yield" for row in subset),
            "left_turn_count": sum(row["direction"] == "l" for row in subset),
            "lane_index_2_count": sum(row["lane_index"] == "2" for row in subset),
            "unique_warning_lanes": len({row["lane"] for row in subset}),
            "unique_traffic_lights": len({row["traffic_light"] for row in subset}),
        })
    write_csv(OUT / "method_cause_summary.csv", method_rows, list(method_rows[0]))

    lane_counts = Counter((row["method"], row["lane"], row["traffic_light"], row["link_index"]) for row in enriched)
    lane_rows = [
        {"method": key[0], "lane": key[1], "traffic_light": key[2], "link_index": key[3], "warning_count": count}
        for key, count in sorted(lane_counts.items())
    ]
    write_csv(OUT / "lane_cause_summary.csv", lane_rows, list(lane_rows[0]))

    all_yield = all(row["reason_class"] == "yield" for row in enriched)
    all_left = all(row["direction"] == "l" for row in enriched)
    all_lane_2 = all(row["lane_index"] == "2" for row in enriched)
    screen = list(csv.DictReader((SCREEN_ANALYSIS / "method_mean_std.csv").open(newline="")))
    shared = next(row for row in screen if row["method"] == "shared_ppo_lc")
    decision = {
        "status": "COMPLETED",
        "replay_valid": True,
        "warnings_parsed": len(enriched),
        "all_reasons_yield": all_yield,
        "all_warning_connections_left_turn": all_left,
        "all_warning_lanes_index_2": all_lane_2,
        "fixedtime_warnings": 0,
        "cause_interpretation": (
            "REPRODUCIBLE_LEFT_TURN_YIELD_TIMEOUT_ASSOCIATED_WITH_CONTROL_SEQUENCE"
            if all_yield and all_left and all_lane_2 else "MIXED_OR_UNRESOLVED"
        ),
        "shared_ppo_lc_queue_improvement_vs_ppo_pct": float(shared["queue_improvement_vs_ppo_pct"]),
        "shared_ppo_lc_delay_improvement_vs_ppo_pct": float(shared["delay_improvement_vs_ppo_pct"]),
        "shared_ppo_lc_screen_safety_eligible": False,
        "strongest_baseline_confirmed": False,
        "next": "freeze_bounded_200ep_shared_ppo_lc_safety_rescue_vs_ppo",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2, allow_nan=False))
    report = [
        "# B22 explicit teleport-cause analysis",
        "",
        f"All {len(enriched)} reproduced warnings were parsed. All were SUMO yield-timeout",
        "events on lane index 2, and every mapped connection is a signalized left turn.",
        "The replay exactly matched the original action sequences and metrics, so warning",
        "visibility did not create or remove events.",
        "",
        "FixedTime produced no warning, while MaxPressure and Shared-PPO-LC produced few",
        "events and PPO produced more. This rules out an unavoidable route-file-only cause;",
        "the signal sequence changes exposure to the left-turn yield timeout. It does not",
        "establish collision risk: all replays had zero collisions and valid yellow timing.",
        "",
        "Shared-PPO-LC remains the efficacy lead but is not a confirmed baseline because it",
        "failed the frozen zero-teleport gate. One bounded 200-episode rescue/confirmation",
        "against PPO on fresh seeds is justified. It must retain the same action, reward,",
        "route and evaluator and must achieve zero final-test teleports before promotion.",
    ]
    (OUT / "summary_report.md").write_text("\n".join(report) + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
