"""Small post-controller closure crosscheck, not a second full traffic audit."""
from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_h33_live_gate import Review


def main() -> None:
    cfg = json.loads((ROOT / "experiments/h34-native-actuation-domain/settings_live_gate_v1.json").read_text())
    output = ROOT / cfg["output_root"]
    runtime = output / "runtime_receipts"
    audit = json.loads((output / "independent_audit.json").read_text())
    controller = json.loads((output / "controller_result.json").read_text())
    result = json.loads((runtime / "result.json").read_text())
    reg = json.loads((output / "registration.json").read_text())
    review = Review()
    review.check("audit_count_sum", audit["checks_passed"] == sum(audit["pass_categories"].values()))
    review.check("audit_no_arithmetic_failure", audit["checks_failed"] == sum(audit["fail_categories"].values()) == 0)
    review.check("original_failure_retained", controller["status"] == audit["status"] == "FAIL_NECESSARY_INITIALIZATION_GATE" and controller["child_code"] == 1 and controller["audit_code"] == 0)
    review.check("new_seed_and_no_optimization", audit["seed"] == result["seed"] == cfg["seed"] == 34101 and result["traffic_updates"] == 0)
    for group in ("hashes", "protected_hashes", "library_hashes", "runtime_hashes"):
        for name, sha in reg[group].items():
            path = Path(name) if name.startswith("/") else ROOT / name
            review.check("registered_hash_unchanged", hashlib.sha256(path.read_bytes()).hexdigest() == sha, name)
    for name, sha in json.loads((output / "sync_manifest.json").read_text())["hashes"].items():
        review.check("copied_receipt_hash", hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name)
    # Inspect only the final unsafe event window, preserving rather than explaining it away.
    rows = 0
    teleports, collisions = [], []
    window: deque[dict] = deque(maxlen=22)
    for_tick = None
    with gzip.open(runtime / "raw_ticks.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            rows += 1
            window.append(row)
            if row["teleports"]:
                teleports.append({"time": row["time"], "ids": row["teleports"]})
                for_tick = row
            if row["collisions"]:
                collisions.append({"time": row["time"], "ids": row["collisions"]})
    review.check("raw_tick_count", rows == result["actual_ticks"] == audit["actual_ticks"])
    review.check("zero_collisions", not collisions and audit["collision_count"] == 0)
    review.check("single_teleport_source", len(teleports) == 1 and len(teleports[0]["ids"]) == audit["teleport_count"] == 1)
    review.check("offending_final_tick_preserved", for_tick is not None and for_tick["time"] == audit["final_time_seconds"] == rows * .5)
    review.check("failure_before_full_horizon", rows < 3600 and audit["final_time_seconds"] < 1800)
    review.check("missing_last_encoding_is_explicit", audit["encoded_ticks"] == rows - 1 and audit["complete_intervals"] == rows // 20 and audit["decisions_written"] == (rows + 19) // 20)
    review.check("unfinished_retained", audit["unfinished_count"] == len(result["unfinished_ids"]) == len(window[-1]["vehicles"]))
    vehicle = teleports[0]["ids"][0]
    compact = []
    nodes = json.loads((runtime / "metadata.json").read_text())["node_order"]
    roles = json.loads((ROOT / cfg["source_review"]).read_text())["reference"]
    for row in window:
        observed = row["vehicles"].get(vehicle)
        first = observed["first_tls"] if observed else None
        node = first[0] if first else None
        movement = f"{first[0]}:{first[1]}" if first else None
        compact.append({"time": row["time"], "vehicle": observed, "movement": movement,
            "native_source_domain": roles.get(movement), "phase": row["phases"].get(node),
            "action": row["actions"][nodes.index(node)] if node in nodes else None,
            "teleport_ids": row["teleports"]})
    log = (runtime / "run.log").read_text()
    review.check("native_yield_warning_retained", f"Teleporting vehicle '{vehicle}'" in log and "waited too long (yield)" in log)
    route = next(v for v in ET.parse(runtime / "inputs/traffic.rou.xml").getroot().findall("vehicle") if v.attrib["id"] == vehicle)
    review.check("offending_route_type_unchanged", window[-1]["route_type"][vehicle] == {"route": route.find("route").attrib["edges"].split(), "type": route.attrib.get("type")})
    review.check("necessary_failure_not_promoted", "teleport:1" in audit["necessary_gate_failures"] and not controller["training_authorized"] and not audit["control_benefit_established"])
    report = {"status": "PASS" if not review.fail_counts else "FAIL", "finished_utc": datetime.now(timezone.utc).isoformat(),
        "checks_passed": sum(review.pass_counts.values()), "checks_failed": sum(review.fail_counts.values()),
        "pass_categories": review.pass_counts, "fail_categories": review.fail_counts, "failures": review.failures,
        "original_method_gate": audit["status"], "teleport_event": teleports,
        "offending_vehicle_final_window": compact, "trained_policy_refuted": False,
        "causal_reason_for_yield_gridlock_established": False, "new_simulation_or_training_authorized": False}
    with (output / "closure_crosscheck.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({key: report[key] for key in ("status", "checks_passed", "checks_failed", "teleport_event")}))
    if review.fail_counts:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
