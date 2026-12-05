"""Independent arithmetic/hash audit of H22 without importing its audit module."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Dict, List, Mapping, Tuple


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_v1_recovery1"
AUDIT = SOURCE / "audit"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def close(left: Any, right: Any, tolerance: float = 1e-9) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(close(left[key], right[key], tolerance) for key in left)
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return abs(float(left) - float(right)) <= tolerance
    return left == right


def main() -> None:
    output = AUDIT / "independent_audit.json"
    if output.exists():
        raise FileExistsError("independent H22 audit already exists")
    decision = json.loads((AUDIT / "decision.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((AUDIT / "events.csv").open(encoding="utf-8")))
    values: Dict[Tuple[int, str, str], List[float]] = defaultdict(list)
    strata: Dict[Tuple[int, str, str, int, str, str], Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    intersections: Dict[int, set[str]] = defaultdict(set)
    for row in rows:
        seed = int(row["seed"])
        metric = row["metric"]
        behavior = row["type"]
        value = float(row["value_seconds"])
        values[(seed, metric, behavior)].append(value)
        key = (seed, metric, row["intersection"], int(row["link_index"]),
               row["incoming"], row["outgoing"])
        strata[key][behavior].append(value)
        intersections[seed].add(row["intersection"])

    recomputed = []
    checks: List[bool] = []
    for published in decision["seeds"]:
        seed = int(published["seed"])
        counts = {
            metric: {behavior: len(values[(seed, metric, behavior)])
                     for behavior in ("calm", "neutral", "aggressive")}
            for metric in ("startup", "headway")
        }
        medians = {
            metric: {behavior: float(statistics.median(values[(seed, metric, behavior)]))
                     for behavior in ("calm", "neutral", "aggressive")}
            for metric in ("startup", "headway")
        }
        eligible: Dict[str, List[bool]] = {"startup": [], "headway": []}
        for key, grouped in strata.items():
            if key[0] != seed:
                continue
            metric = key[1]
            if len(grouped["calm"]) >= 3 and len(grouped["aggressive"]) >= 3:
                eligible[metric].append(
                    statistics.median(grouped["aggressive"])
                    < statistics.median(grouped["calm"])
                )
        shares = {metric: sum(items) / len(items) for metric, items in eligible.items()}
        item = {
            "seed": seed,
            "event_count": sum(len(values[(seed, metric, behavior)])
                               for metric in ("startup", "headway")
                               for behavior in ("calm", "neutral", "aggressive")),
            "intersections_with_events": len(intersections[seed]),
            "counts": counts,
            "medians": medians,
            "eligible_strata": {metric: len(items) for metric, items in eligible.items()},
            "aggressive_lower_share": shares,
        }
        recomputed.append(item)
        for field in ("event_count", "intersections_with_events", "counts", "medians",
                      "eligible_strata", "aggressive_lower_share"):
            checks.append(close(item[field], published[field]))

    registration = json.loads((SOURCE / "registration.json").read_text(encoding="utf-8"))
    hash_match = all(digest(ROOT / path) == value for path, value in registration["hashes"].items())
    held_out_paths = [
        ROOT / "configs/sim/changsha4x4_h22_highres_seed1403.cfg",
        ROOT / "data/output_data/tsc/sumo_safety_s4_shared_ppo_lc/changsha4x4_h22_highres_seed1403",
        SOURCE / "1403",
    ]
    held_out_absent = not any(path.exists() for path in held_out_paths)
    decision_reproduced = bool(
        all(item["intersections_with_events"] == 16 for item in recomputed)
        and all(item["counts"]["startup"][behavior] >= 30
                for item in recomputed for behavior in ("calm", "neutral", "aggressive"))
        and all(item["counts"]["headway"][behavior] >= 60
                for item in recomputed for behavior in ("calm", "neutral", "aggressive"))
        and all(item["eligible_strata"][metric] >= 16
                for item in recomputed for metric in ("startup", "headway"))
        and all((item["medians"][metric]["calm"] - item["medians"][metric]["aggressive"])
                / item["medians"][metric]["calm"] >= 0.05
                for item in recomputed for metric in ("startup", "headway"))
        and all(item["aggressive_lower_share"][metric] >= 0.60
                for item in recomputed for metric in ("startup", "headway"))
    )
    all_checks = all(checks) and hash_match and held_out_absent and decision_reproduced
    result = {
        "status": "PASS_INDEPENDENT_AUDIT" if all_checks else "FAIL_INDEPENDENT_AUDIT",
        "event_rows": len(rows),
        "published_fields_checked": len(checks),
        "published_fields_match": all(checks),
        "registered_hashes_match": hash_match,
        "held_out_seed_1403_absent": held_out_absent,
        "pass_decision_reproduced": decision_reproduced,
        "recomputed": recomputed,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "status", "event_rows", "published_fields_checked",
        "registered_hashes_match", "held_out_seed_1403_absent",
        "pass_decision_reproduced",
    )}, sort_keys=True))
    if not all_checks:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
