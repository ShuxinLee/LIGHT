"""Independent raw H27 clocks, queue leaders, crossings and intercept arithmetic."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def jsonlines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def audit_run(directory: Path, seconds: int, analysis: bool = False) -> dict[str, Any]:
    clocks = jsonlines(directory / "phase_clock.jsonl")
    links = load(directory / "controlled_links.json")
    emitted = jsonlines(directory / "post_command_trace/crossings.jsonl")
    expected: Counter[tuple[Any, ...]] = Counter()
    actual: Counter[tuple[Any, ...]] = Counter()
    failures: list[str] = []
    checks = 0

    def check(condition: bool, label: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(label)

    def signature(v: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(v[k] for k in ("vehicle", "type", "intersection", "link_index", "incoming",
                                    "outgoing", "via", "observed_destination", "start", "end",
                                    "distance_before", "speed_before", "signal_before", "signal_after"))

    for event in emitted:
        actual[signature(event)] += 1
    check(len(clocks) == seconds * 2, "complete clock ticks")
    positions_count = 0
    exclusion_counts: Counter[str] = Counter()
    exclusion_path = directory / ("independent_transition_exclusions_analysis.jsonl" if analysis
                                  else "independent_transition_exclusions.jsonl")
    if exclusion_path.exists():
        raise FileExistsError(exclusion_path)
    previous_clock = None
    yellow_on: dict[str, float] = {}
    completed_yellow = []
    with (directory / "vehicle_ticks.jsonl").open(encoding="utf-8") as handle, exclusion_path.open("x", encoding="utf-8") as exclusions:
        for tick, line in enumerate(handle):
            positions_count += 1
            row = json.loads(line)
            c = clocks[tick]
            check(row["start"] == c["time"] == tick / 2 and row["end"] == c["end_time"] == (tick + 1) / 2,
                  f"physical clock {tick}")
            check(len(c["pre_command"]) == len(c["post_command"]) == len(c["post_simulation"]) == 16,
                  f"full network clock {tick}")
            check(previous_clock is None or c["pre_command"] == previous_clock["post_simulation"],
                  f"clock continuity {tick}")
            expected_onsets = {(node, index, lane, outgoing, via) for lane, items in links.items()
                for node, index, outgoing, via in items if c["post_command"][node][index] in "Gg"
                and (previous_clock is None or previous_clock["post_command"][node][index] not in "Gg")}
            check(expected_onsets == {(v["intersection"], v["link_index"], v["incoming"], v["outgoing"], v["via"])
                  for v in c["onsets"]}, f"green application onsets {tick}")
            check(c["post_command"] == c["post_simulation"], f"no intra-tick signal ambiguity {tick}")
            for onset in c["onsets"]:
                queue = sorted((v for v in row["before"] if v["incoming"] == onset["incoming"]
                    and v["speed"] < 0.1 and v["distance"] <= 80), key=lambda v: (v["distance"], v["vehicle"]))
                check(queue == onset["initial_queue"], f"raw initial front queue {tick}:{onset['incoming']}")
                check(onset["left_censored"] == (tick == 0), f"left censoring {tick}")
            destinations = {v["vehicle"]: v["lane"] for v in row["after"]}
            check(set(destinations) == {v["vehicle"] for v in row["before"]}, f"all tracked vehicles {tick}")
            for v in row["before"]:
                check(abs(v["lane_length"] - v["distance"] - v["position"]) < 1e-8,
                      f"position arithmetic {tick}:{v['vehicle']}")
                lane = destinations[v["vehicle"]]
                matches = [item for item in links[v["incoming"]] if lane is not None
                           and (lane == item[2] or (item[3] and lane == item[3]))]
                reason = ("teleport" if v["vehicle"] in row["teleports"] else
                          "stayed" if lane == v["incoming"] else
                          "disappeared" if lane is None else "ambiguous" if len(matches) > 1 else
                          "lane_change_or_unknown" if not matches else "confirmed")
                exclusion_counts[reason] += 1
                if reason == "confirmed":
                    node, index, outgoing, via = matches[0]
                    event = {"vehicle": v["vehicle"], "type": v["type"], "intersection": node, "link_index": index,
                        "incoming": v["incoming"], "outgoing": outgoing, "via": via,
                        "observed_destination": lane, "start": row["start"], "end": row["end"],
                        "distance_before": v["distance"], "speed_before": v["speed"],
                        "signal_before": c["post_command"][node][index], "signal_after": c["post_simulation"][node][index]}
                    expected[signature(event)] += 1
                elif reason != "stayed":
                    exclusions.write(json.dumps({"start": row["start"], "end": row["end"],
                        "before": v, "destination": lane, "reason": reason, "candidate_links": matches}) + "\n")
            for node, signal in c["post_command"].items():
                if "y" in signal.lower():
                    yellow_on.setdefault(node, c["time"])
                elif node in yellow_on:
                    duration = c["time"] - yellow_on.pop(node)
                    completed_yellow.append(duration)
                    check(duration == 3, f"exact yellow {tick}:{node}:{duration}")
            previous_clock = c
    check(positions_count == len(clocks), "raw positions complete")
    check(expected == actual, "every confirmed crossing independently reconstructed")
    check(all(n == 1 for n in actual.values()), "no duplicate crossing record")
    if analysis:
        with (directory.parent / "analysis/green_episodes.csv").open(encoding="utf-8") as handle:
            seed = load(directory / "runtime.json")["seed"]
            episodes = [r for r in csv.DictReader(handle) if int(r["seed"]) == seed]
        onset_rows = {(c["time"], o["intersection"], o["link_index"], o["incoming"], o["outgoing"]): o
                      for c in clocks for o in c["onsets"]}
        check(len(episodes) == len(onset_rows), "every green episode retained")
        cross_index: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for event in emitted:
            cross_index[event["intersection"], event["link_index"], event["incoming"], event["outgoing"]].append(event)
        for e in episodes:
            start = float(e["green_onset"])
            key = (e["intersection"], int(e["link_index"]), e["incoming"], e["outgoing"])
            raw = onset_rows[(start,) + key]
            end = next((c["time"] for c in clocks if c["time"] > start and c["post_command"][key[0]][key[1]] not in "Gg"), seconds)
            check(float(e["green_end"]) == end, "episode interruption/censoring")
            queue = raw["initial_queue"]
            crossings = sorted((v for v in cross_index[key] if start <= v["start"] < end and
                v["signal_before"] in "Gg" and v["signal_after"] in "Gg"), key=lambda v: (v["end"], v["vehicle"]))
            leader = queue[0]["vehicle"] if queue else None
            first = next((v for v in crossings if v["vehicle"] == leader), None)
            check(e["leader_id"] == (leader or ""), "frontmost identity")
            status = ("LEFT_CENSORED_INITIAL_GREEN" if raw["left_censored"] else
                      "NO_INITIAL_STOPPED_QUEUE" if not queue else "NO_FRONTMOST_MOVEMENT_CROSSING" if first is None else
                      "FRONTMOST_NOT_FIRST_MOVEMENT_CROSSING" if first != crossings[0] else "ELIGIBLE_FRONTMOST_FIRST_DISCHARGE")
            check(e["first_status"] == status, "first discharge classification")
            if first is not None:
                check(float(e["first_latency_seconds"]) == first["end"] - start, "actual first latency arithmetic")
            six = crossings[:6]
            check(json.loads(e["crossing_times_first_six"]) == [v["end"] for v in six], "first six raw times")
            sequence = ("INELIGIBLE_FIRST_DISCHARGE" if status != "ELIGIBLE_FRONTMOST_FIRST_DISCHARGE" else
                        "LESS_THAN_SIX_INITIAL_QUEUE_DISCHARGES" if len(six) < 6 or len(queue) < 6 else
                        "MIXED_MOVEMENT_OR_REORDERED_PREFIX" if [v["vehicle"] for v in six] != [v["vehicle"] for v in queue[:6]] else
                        "AMBIGUOUS_SIMULTANEOUS_CROSSING" if len({v["end"] for v in six}) < 6 else
                        "SAME_MOVEMENT_SAME_STYLE_INITIAL_PREFIX" if len({v["type"] for v in six}) == 1 else
                        "SAME_MOVEMENT_MIXED_STYLE_INITIAL_PREFIX")
            check(e["sequence_status"] == sequence, "sequence eligibility independent")
            if sequence.startswith("SAME_MOVEMENT_"):
                times = [v["end"] for v in six]
                h = sorted(times[k] - times[k - 1] for k in (3, 4, 5))[1]
                check(float(e["later_headway_seconds"]) == h, "later headway median independent")
                for n in (4, 5, 6):
                    check(float(e[f"intercept_rank{n}_seconds"]) == times[n - 1] - start - n * h,
                          "rank intercept independent including negatives")
    return {"passed": not failures, "checks": checks, "failures": failures,
        "confirmed_crossings": sum(actual.values()), "completed_yellow_spans": len(completed_yellow),
        "transition_counts": dict(exclusion_counts), "parameter_fit_count": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "collection"), required=True)
    args = parser.parse_args()
    stage = ROOT / "outputs/behavior_signal_summary/dbh_h27" / f"{args.stage}_v1"
    registration = load(stage / "registration.json")
    results = {r["run_name"]: audit_run(ROOT / r["output_dir"], r["seconds"], analysis=True)
               for r in registration["runs"]}
    destination = stage / "independent_analysis_audit.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps({"passed": all(r["passed"] for r in results.values()), "runs": results}, indent=2), encoding="utf-8")
    print(json.dumps({"passed": all(r["passed"] for r in results.values()),
                      "checks": sum(r["checks"] for r in results.values())}))
