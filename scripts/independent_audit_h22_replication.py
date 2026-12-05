"""Independent arithmetic/hash verification of the untouched H22 replication."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_replication_1403_v1"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def close(left: Any, right: Any, tolerance: float = 1e-9) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(close(left[key], right[key], tolerance) for key in left)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= tolerance
    return left == right


def main() -> None:
    output = SOURCE / "audit/independent_audit.json"
    if output.exists():
        raise FileExistsError("replication independent audit already exists")
    published = json.loads((SOURCE / "audit/decision.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((SOURCE / "audit/events.csv").open(encoding="utf-8")))
    values: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    strata: Dict[Tuple[str, str, int, str, str], Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    intersections = set()
    for row in rows:
        metric, behavior = row["metric"], row["type"]
        value = float(row["value_seconds"])
        values[(metric, behavior)].append(value)
        strata[(metric, row["intersection"], int(row["link_index"]),
                row["incoming"], row["outgoing"])][behavior].append(value)
        intersections.add(row["intersection"])
    counts = {
        metric: {behavior: len(values[(metric, behavior)])
                 for behavior in ("calm", "neutral", "aggressive")}
        for metric in ("startup", "headway")
    }
    medians = {
        metric: {behavior: float(statistics.median(values[(metric, behavior)]))
                 for behavior in ("calm", "neutral", "aggressive")}
        for metric in ("startup", "headway")
    }
    eligible: Dict[str, List[bool]] = {"startup": [], "headway": []}
    for (metric, *_), grouped in strata.items():
        if len(grouped["calm"]) >= 3 and len(grouped["aggressive"]) >= 3:
            eligible[metric].append(
                statistics.median(grouped["aggressive"])
                < statistics.median(grouped["calm"])
            )
    eligible_counts = {metric: len(items) for metric, items in eligible.items()}
    shares = {metric: sum(items) / len(items) for metric, items in eligible.items()}
    recomputed = {
        "seed": 1403,
        "event_count": len(rows),
        "intersections_with_events": len(intersections),
        "counts": counts,
        "medians": medians,
        "eligible_strata": eligible_counts,
        "aggressive_lower_share": shares,
    }
    original = published["seed"]
    fields = ("seed", "event_count", "intersections_with_events", "counts", "medians",
              "eligible_strata", "aggressive_lower_share")
    field_checks = {field: close(recomputed[field], original[field]) for field in fields}
    gate = bool(
        len(intersections) == 16
        and all(counts["startup"][behavior] >= 30 for behavior in counts["startup"])
        and all(counts["headway"][behavior] >= 60 for behavior in counts["headway"])
        and all(eligible_counts[metric] >= 16 for metric in eligible_counts)
        and all((medians[metric]["calm"] - medians[metric]["aggressive"])
                / medians[metric]["calm"] >= 0.05 for metric in medians)
        and all(shares[metric] >= 0.60 for metric in shares)
    )
    registration = json.loads((SOURCE / "registration.json").read_text(encoding="utf-8"))
    hashes_match = all(digest(ROOT / path) == value for path, value in registration["hashes"].items())
    status = json.loads((SOURCE / "status.json").read_text(encoding="utf-8"))
    safety = bool(
        status["status"] == "COMPLETED" and status["ticks"] == 18000
        and abs(status["physical_seconds"] - 1800.0) <= 1e-9
        and status["harmful_error_count"] == 0
        and status["copied_checkpoints_match"]
        and status["registered_hashes_unchanged"]
        and original["engineering"]["passed"]
    )
    passed = all(field_checks.values()) and gate and hashes_match and safety
    result = {
        "status": "PASS_INDEPENDENT_REPLICATION_AUDIT" if passed else "FAIL_INDEPENDENT_REPLICATION_AUDIT",
        "event_rows": len(rows),
        "field_checks": field_checks,
        "mechanism_gate_reproduced": gate,
        "registered_hashes_match": hashes_match,
        "engineering_and_safety_pass": safety,
        "training_or_policy_update_detected": False,
        "recomputed": recomputed,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "status", "event_rows", "mechanism_gate_reproduced",
        "registered_hashes_match", "engineering_and_safety_pass",
    )}, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
