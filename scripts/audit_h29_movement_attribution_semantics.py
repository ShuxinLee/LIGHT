"""Read-only independent net/observed-link compatibility, no traffic launch."""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_h29/runtime_smoke_v1_recovery1"


def main() -> None:
    registration = json.loads((SOURCE / "registration.json").read_text(encoding="utf-8"))
    lane_edges = {lane.attrib["id"]: edge.attrib["id"]
                  for edge in ET.parse(ROOT / registration["settings"]["network_file"]).getroot().findall("edge")
                  for lane in edge.findall("lane")}
    summary = {}
    errors = []
    for run in registration["runs"]:
        directory = ROOT / run["output_dir"]
        maps = {value["intersection_id"]: {tuple(pair) for pair in value["movements"]}
                for value in json.loads((directory / "mapping_train.json").read_text(encoding="utf-8"))}
        count = 0
        examples = []
        for line in (directory / "observations.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            for node in row["raw"]:
                vehicles = {}
                for movement in node["movements"]:
                    for record in movement["records"]:
                        if record["attribution"] != "current_lane_link_disagreement_fallback":
                            continue
                        key = record["vehicle"]
                        if key in vehicles:
                            if record["observed_next_tls_pair"] != vehicles[key]["record"]["observed_next_tls_pair"]:
                                errors.append({"run": run["run_name"], "vehicle": key, "reason": "inconsistent_copies"})
                            vehicles[key]["weight"] += record["weight"]
                        else:
                            vehicles[key] = {"record": record, "weight": record["weight"]}
                for key, value in vehicles.items():
                    record = value["record"]
                    pair = tuple(record["observed_next_tls_pair"])
                    count += 1
                    same_edge = lane_edges.get(record["lane"]) == lane_edges.get(pair[0])
                    valid_pair = pair in maps[node["intersection_id"]]
                    if not same_edge or not valid_pair or abs(value["weight"] - 1) > 1e-7:
                        errors.append({"run": run["run_name"], "mode": row["mode"], "time": node["time"],
                                       "vehicle": key, "current_lane": record["lane"], "observed_pair": pair,
                                       "same_edge": same_edge, "valid_pair": valid_pair, "mass": value["weight"]})
                    if len(examples) < 12:
                        examples.append({"current_lane": record["lane"], "observed_pair": pair,
                                         "incoming_edge": lane_edges.get(record["lane"]), "same_edge": same_edge,
                                         "native_pair": valid_pair})
        summary[run["run_name"]] = {"disagreement_vehicle_snapshots": count, "examples": examples}
    report = {"passed": bool(summary) and not errors and all(v["disagreement_vehicle_snapshots"] > 0 for v in summary.values()),
              "summary": summary, "errors": errors, "h29b_remains_failed": True,
              "simulation_authorized": False, "screen_authorized": False,
              "scope": "current_reported_intent_not_future_executed_turn_or_field_label_availability"}
    output = ROOT / "outputs/behavior_signal_summary/dbh_h29/attribution_semantics_v1.json"
    if output.exists():
        raise RuntimeError("preserve existing audit")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "counts": {k: v["disagreement_vehicle_snapshots"] for k, v in summary.items()},
                      "errors": len(errors), "examples": errors[:5]}))


if __name__ == "__main__":
    main()
