"""Additional post-run integrity checks, independent of the frozen prediction gate."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit() -> dict:
    directory = ROOT / "outputs/behavior_signal_summary/dbh_h25/prediction_v1"
    registration = json.loads((directory / "registration.json").read_text())
    checks: dict[str, bool] = {}
    for path, expected in registration["hashes"].items():
        checks["hash:" + path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    for spec in registration["runs"]:
        run = ROOT / spec["output_dir"]
        runtime = json.loads((run / "runtime.json").read_text())
        decisions = list(csv.DictReader((run / "decisions.csv").open()))
        events = [json.loads(line) for line in (run / "crossings.jsonl").read_text().splitlines()]
        crossings = [e for e in events if e["kind"] == "confirmed_crossing"]
        keys = [(e["vehicle"], e["source"]) for e in crossings]
        checks[spec["run_name"] + ":no_repeated_vehicle_source_crossing_this_fixed_route"] = len(keys) == len(set(keys))
        for field, total in (("collisions_cumulative", "collisions"), ("teleports_cumulative", "teleports")):
            values = [int(d[field]) for d in decisions]
            checks[spec["run_name"] + ":" + field] = all(a <= b for a, b in zip(values, values[1:])) and values[-1] == runtime[total]
        checks[spec["run_name"] + ":joint_phases"] = all(
            len(json.loads(d["joint_action"])) == 16 and all(0 <= p < 4 for p in json.loads(d["joint_action"]))
            for d in decisions)
        checks[spec["run_name"] + ":event_clock"] = all(0 < e["time"] <= 1800 and e["time"] * 2 == int(e["time"] * 2) for e in events)
        checks[spec["run_name"] + ":excluded_counts"] = all(
            sum(e.get("reason") == reason for e in events) == value
            for reason, value in runtime["crossing_exclusions"].items())
    result = {"passed": all(checks.values()), "checks": checks, "check_count": len(checks),
        "does_not_modify_frozen_gate": True}
    (directory / "postrun_label_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    result = audit()
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}))
    if not result["passed"]:
        raise SystemExit(1)
