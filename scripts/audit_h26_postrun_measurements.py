"""Read-only H26 clock, signal, crossing and measurement-scope checks."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "outputs/behavior_signal_summary/dbh_h26"


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def audit_signals(records: list[dict[str, Any]]) -> dict[str, Any]:
    active: dict[str, float] = {}
    previous: dict[str, str] = {}
    durations: list[float] = []
    direct_changes = 0
    for row in records:
        for node, state in row["states"].items():
            yellow = "y" in state.lower()
            if yellow and node not in active:
                active[node] = row["time"]
            elif not yellow and node in active:
                durations.append(row["time"] - active.pop(node))
            if node in previous and state != previous[node]:
                direct_changes += not yellow and "y" not in previous[node].lower()
            previous[node] = state
    checks = {
        "uniform_half_second_clock": all(b["time"] - a["time"] == .5 for a, b in zip(records, records[1:])),
        "all_sixteen_nodes": all(len(row["states"]) == 16 for row in records),
        "yellow_duration_three_seconds": bool(durations) and all(value == 3 for value in durations),
        "no_open_yellow": not active,
        "no_direct_non_yellow_change": direct_changes == 0,
    }
    return {"checks": checks, "yellow_spans": len(durations), "duration_counts": dict(Counter(durations))}


def audit() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    stratum_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []
    for stage in ("smoke", "collection"):
        registration = read(DIRECTORY / (stage + "_v1") / "registration.json")
        for file, digest in registration["hashes"].items():
            checks[stage + ":hash:" + file] = hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == digest
        for spec in registration["runs"]:
            run = ROOT / spec["output_dir"]
            runtime = read(run / "runtime.json")
            signals = audit_signals(rows(run / "service_trace/signals.jsonl"))
            for key, passed in signals.pop("checks").items():
                checks[spec["run_name"] + ":" + key] = passed
            events = rows(run / "crossings.jsonl")
            crossed = [r for r in events if r["kind"] == "confirmed_crossing"]
            identities = [(r["vehicle"], r["source"]) for r in crossed]
            checks[spec["run_name"] + ":no_duplicate_crossing"] = len(identities) == len(set(identities))
            decisions = list(csv.DictReader((run / "decisions.csv").open(encoding="utf-8", newline="")))
            for field, total in (("collisions_cumulative", "collisions"), ("teleports_cumulative", "teleports")):
                cumulative = [int(r[field]) for r in decisions]
                checks[spec["run_name"] + ":" + field] = cumulative[-1] == runtime[total] and all(a <= b for a, b in zip(cumulative, cumulative[1:]))
            raw = read(run / "service_trace/trace_audit.json")
            checks[spec["run_name"] + ":raw_crossing_count"] = len(rows(run / "service_trace/crossings.jsonl")) == raw["counts"].get("confirmed_crossing", 0)
            checks[spec["run_name"] + ":preserved_exclusions"] = all(sum(r.get("reason") == reason for r in events) == count for reason, count in runtime["crossing_exclusions"].items())
            detail = {**signals, "wall_seconds": read(run / "execution.json")["wall_seconds"],
                "collisions": runtime["collisions"], "teleports": runtime["teleports"],
                "actual_departures": len(runtime["departure_records"]), "raw_crossings": raw["counts"].get("confirmed_crossing", 0)}
            if stage == "collection":
                split = "calibration" if spec["seed"] in (1631, 1632) else "holdout"
                classified = rows(run / ("classified_" + split + ".jsonl"))
                counts = Counter((r["metric"], r["exclusion_reason"]) for r in classified)
                exclusion_rows.extend({"seed": spec["seed"], "split": split, "metric": metric, "reason": reason, "count": count} for (metric, reason), count in sorted(counts.items()))
                eligible = [r for r in classified if r["eligible"]]
                strata: dict[tuple[Any, ...], list[float]] = defaultdict(list)
                for r in eligible:
                    strata[r["intersection"], r["incoming"], r["outgoing"], r["style"], r["metric"]].append(r["value_seconds"])
                stratum_rows.extend({"seed": spec["seed"], "split": split, "intersection": key[0], "incoming": key[1], "outgoing": key[2], "style": key[3], "metric": key[4], "count": len(values), "median_seconds": median(values)} for key, values in sorted(strata.items()))
                startup = [r for r in eligible if r["metric"] == "startup"]
                detail["startup_at_resolution_count"] = sum(r["value_seconds"] == .5 for r in startup)
                detail["startup_eligible_count"] = len(startup)
                detail["startup_at_resolution_ratio"] = detail["startup_at_resolution_count"] / len(startup)
                checks[spec["run_name"] + ":two_labels_per_raw_crossing"] = len(classified) == 2 * detail["raw_crossings"]
            details[spec["run_name"]] = detail
    result = {"passed": all(checks.values()), "check_count": len(checks), "checks": checks, "runs": details,
        "does_not_modify_frozen_gate_or_profiles": True,
        "startup_scope": "registered first-confirmed-crossing latency from first pre-command observed green;not calibrated startup lost time;half-second resolution and transition censoring"}
    output = DIRECTORY / "collection_v1"
    for filename, data in (("measurement_strata.csv", stratum_rows), ("measurement_exclusions.csv", exclusion_rows)):
        with (output / filename).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    with (output / "postrun_measurement_audit.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    result = audit()
    print(json.dumps({key: value for key, value in result.items() if key in ("passed", "check_count", "runs")}))
    if not result["passed"]:
        raise SystemExit(1)
