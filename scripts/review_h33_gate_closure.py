"""Small post-completion receipt/count/failed-movement cross-check; no simulation."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_h33/full_horizon_gate_v1"


def main() -> None:
    audit = json.loads((OUTPUT / "independent_audit.json").read_text())
    reg = json.loads((OUTPUT / "registration.json").read_text())
    controller = json.loads((OUTPUT / "controller_result.json").read_text())
    runtime = OUTPUT / "runtime_receipts"
    result = json.loads((runtime / "result.json").read_text())
    key, node = "J7:9", "J7"
    checks: dict[str, bool] = {}
    checks["category_counts_match"] = sum(audit["pass_categories"].values()) == audit["checks_passed"] and sum(audit["fail_categories"].values()) == audit["checks_failed"] == 0
    checks["controller_retains_failure"] = controller["child_code"] == 1 and controller["status"] == audit["status"] == "FAIL_NECESSARY_INITIALIZATION_GATE"
    counts = {}
    for group in ("hashes", "protected_hashes", "library_hashes", "runtime_hashes"):
        for name, expected in reg[group].items():
            path = Path(name) if name.startswith("/") else ROOT / name
            checks["sha:" + group + ":" + name] = hashlib.sha256(path.read_bytes()).hexdigest() == expected
        counts[group] = len(reg[group])
    sync = json.loads((OUTPUT / "sync_manifest.json").read_text())
    for name, expected in sync["hashes"].items():
        checks["sync:" + name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
    origin, previous_time, rows, event_sources, last = None, 0., 0, Counter(), None
    with gzip.open(runtime / "telemetry.jsonl.gz", "rt") as stream:
        for line in stream:
            tick = json.loads(line)
            encoded, now = tick["encoded"], tick["time"]
            if now - previous_time != .5:
                checks["clock_grid"] = False
            if not encoded["queue"][key]:
                origin = None
            elif origin is None or encoded["discharged"][key]:
                origin = now
            last, previous_time = tick, now
            event_sources.update(e["source"] for e in encoded["events"])
            rows += 1
    checks.setdefault("clock_grid", True)
    raw_rows, raw_last = 0, None
    with gzip.open(runtime / "raw_ticks.jsonl.gz", "rt") as stream:
        for line in stream:
            raw_last = json.loads(line)
            raw_rows += 1
    checks["partial_rows_retained_not_full"] = rows == raw_rows == result["actual_ticks"] == 1820 and rows < reg["traffic_budget_ticks"]
    checks["failure_clock_recomputed"] = last["time"] == raw_last["time"] == 910 and last["encoded"]["service_ages"][key] == 910 - origin
    rows_for_node = last["encoded"]["status"][node]
    overdue = sorted((r for r in rows_for_node if r["stopped_count"] and r["no_discharge_seconds"] >= 120), key=lambda r: (-r["no_discharge_seconds"], r["movement"]))
    oldest = overdue[0]
    checks["oldest_not_skipped"] = oldest["movement"] == key and not oldest["protected_actions"]
    checks["past_dwell_not_yellow_conflict"] = raw_last["phases"][node]["phase_age"] >= 10 and raw_last["phases"][node]["yellow_target"] is None
    network = ET.parse(runtime / "inputs/network.net.xml").getroot()
    phases = [p.attrib["state"] for tl in network.findall("tlLogic") if tl.attrib["id"] == node for p in tl.findall("phase") if "y" not in p.attrib["state"] and ("G" in p.attrib["state"] or "g" in p.attrib["state"])]
    source_connection = next(c.attrib for c in network.findall("connection") if c.attrib.get("tl") == node and c.attrib.get("linkIndex") == "9")
    checks["native_fourphase_unprotectable"] = len(phases) == 4 and all(p[9] != "G" for p in phases)
    checks["events_accounted"] = sum(event_sources.values()) == audit["discharge_events"] == 4592 and event_sources["ACTUAL_INCOMING_TO_VIA"] == 4592 and event_sources["OBSERVED_DIRECT_RECEIVER_WITH_PRIOR_INTENT"] == 0
    checks["zero_learning"] = audit["traffic_updates"] == result["traffic_updates"] == 0 and result["final_model_shas"] == [reg["initial_model_sha"]] * 3
    checks["all_unfinished_retained"] = set(result["unfinished_ids"]) == set(raw_last["vehicles"])
    report = {"status": "PASS_FAILURE_CLOSURE_CROSSCHECK" if all(checks.values()) else "FAIL_CLOSURE_REVIEW",
              "finished_utc": datetime.now(timezone.utc).isoformat(), "checks_passed": sum(checks.values()),
              "checks_failed": len(checks) - sum(checks.values()), "checks": checks, "hash_counts": counts,
              "failed_movement": oldest, "last_actual_phase": raw_last["phases"][node],
              "last_service_reset_seconds": origin, "last_time_seconds": 910, "source_connection": source_connection,
              "native_phase_characters_for_link9": [p[9] for p in phases], "unfinished_count": len(result["unfinished_ids"]),
              "completed_trips": result["completed_trips"], "completed_only_travel_time": result["completed_only_travel_time"],
              "source_event_counts": event_sources, "learning_or_control_gain_established": False}
    with (OUTPUT / "post_completion_review_v1.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({k: report[k] for k in ("status", "checks_passed", "checks_failed", "failed_movement", "last_service_reset_seconds", "native_phase_characters_for_link9", "unfinished_count", "completed_trips")}))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
