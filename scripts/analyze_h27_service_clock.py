"""Retrospective H27 leader/intercept descriptions; no parameter fitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h27"
STYLES = ("calm", "neutral", "aggressive")


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def describe_run(directory: Path, seed: int) -> list[dict[str, Any]]:
    clocks = read_rows(directory / "phase_clock.jsonl")
    crossings = read_rows(directory / "post_command_trace/crossings.jsonl")
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for event in crossings:
        grouped[event["intersection"], event["link_index"], event["incoming"], event["outgoing"]].append(event)
    episodes: list[dict[str, Any]] = []
    active: dict[tuple[Any, ...], dict[str, Any]] = {}
    for clock in clocks:
        time = float(clock["time"])
        for key in list(active):
            if clock["post_command"][key[0]][key[1]] not in "Gg":
                active.pop(key)["green_end"] = time
        for onset in clock["onsets"]:
            key = (onset["intersection"], onset["link_index"], onset["incoming"], onset["outgoing"])
            episode = {**onset, "seed": seed, "green_onset": time,
                       "green_end": clocks[-1]["end_time"], "right_censored": True}
            active[key] = episode
            episodes.append(episode)
    for episode in episodes:
        key = tuple(episode[k] for k in ("intersection", "link_index", "incoming", "outgoing"))
        start, end = episode["green_onset"], episode["green_end"]
        episode["right_censored"] = episode in active.values()
        queue = episode["initial_queue"]
        events = sorted((v for v in grouped[key] if start <= v["start"] < end
                         and v["signal_before"] in "Gg" and v["signal_after"] in "Gg"),
                        key=lambda v: (v["end"], v["vehicle"]))
        episode["crossing_count"] = len(events)
        episode["initial_queue_count"] = len(queue)
        episode["leader_id"] = queue[0]["vehicle"] if queue else None
        episode["style"] = queue[0]["type"].removeprefix("behavior_") if queue else "NONE"
        leader = next((v for v in events if v["vehicle"] == episode["leader_id"]), None)
        if episode["left_censored"]:
            status = "LEFT_CENSORED_INITIAL_GREEN"
        elif not queue:
            status = "NO_INITIAL_STOPPED_QUEUE"
        elif leader is None:
            status = "NO_FRONTMOST_MOVEMENT_CROSSING"
        elif not events or leader["vehicle"] != events[0]["vehicle"]:
            status = "FRONTMOST_NOT_FIRST_MOVEMENT_CROSSING"
        else:
            status = "ELIGIBLE_FRONTMOST_FIRST_DISCHARGE"
        episode["first_status"] = status
        episode["first_crossing_time"] = leader["end"] if leader else None
        episode["first_latency_seconds"] = leader["end"] - start if leader else None
        old_times = [float(c["time"]) for c in clocks if start <= c["time"] < end
                     and c["pre_command"][key[0]][key[1]] in "Gg"]
        episode["old_first_green_observation"] = old_times[0] if old_times else None
        episode["observer_lag_seconds"] = old_times[0] - start if old_times else None
        first_six = events[:6]
        episode["crossing_times_first_six"] = [v["end"] for v in first_six]
        episode["crossing_vehicles_first_six"] = [v["vehicle"] for v in first_six]
        episode["crossing_styles_first_six"] = [v["type"].removeprefix("behavior_") for v in first_six]
        prefix = [v["vehicle"] for v in queue[:6]]
        if status != "ELIGIBLE_FRONTMOST_FIRST_DISCHARGE":
            sequence = "INELIGIBLE_FIRST_DISCHARGE"
        elif len(first_six) < 6 or len(queue) < 6:
            sequence = "LESS_THAN_SIX_INITIAL_QUEUE_DISCHARGES"
        elif episode["crossing_vehicles_first_six"] != prefix:
            sequence = "MIXED_MOVEMENT_OR_REORDERED_PREFIX"
        elif len(set(v["end"] for v in first_six)) < 6:
            sequence = "AMBIGUOUS_SIMULTANEOUS_CROSSING"
        elif len(set(episode["crossing_styles_first_six"])) == 1:
            sequence = "SAME_MOVEMENT_SAME_STYLE_INITIAL_PREFIX"
        else:
            sequence = "SAME_MOVEMENT_MIXED_STYLE_INITIAL_PREFIX"
        episode["sequence_status"] = sequence
        episode["later_headway_seconds"] = None
        for rank in (4, 5, 6):
            episode[f"intercept_rank{rank}_seconds"] = None
        if sequence.startswith("SAME_MOVEMENT_"):
            times = episode["crossing_times_first_six"]
            headway = float(median(times[n] - times[n - 1] for n in (3, 4, 5)))
            episode["later_headway_seconds"] = headway
            for rank in (4, 5, 6):
                episode[f"intercept_rank{rank}_seconds"] = times[rank - 1] - start - rank * headway
    return episodes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(path)
    fields = list(rows[0]) if rows else ["status"]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def analyze(stage: str) -> dict[str, Any]:
    source = OUT / f"{stage}_v1"
    registration = json.loads((source / "registration.json").read_text(encoding="utf-8"))
    decision = json.loads((source / "decision.json").read_text(encoding="utf-8"))
    if not decision["passed"]:
        raise RuntimeError("failed engineering stage; no scientific summary")
    rows = [v for run in registration["runs"] for v in describe_run(ROOT / run["output_dir"], run["seed"])]
    destination = source / "analysis"
    destination.mkdir()
    write_csv(destination / "green_episodes.csv", rows)
    coverage = []
    for run in registration["runs"]:
        selected = [r for r in rows if r["seed"] == run["seed"]]
        first = [r for r in selected if r["first_status"] == "ELIGIBLE_FRONTMOST_FIRST_DISCHARGE"]
        six = [r for r in selected if r["sequence_status"].startswith("SAME_MOVEMENT_")]
        coverage.append({"seed": run["seed"], "green_episodes": len(selected), "first_discharges": len(first),
            "first_owner_nodes": len({r["intersection"] for r in first}),
            **{f"first_{style}": sum(r["style"] == style for r in first) for style in STYLES},
            "six_sequences": len(six), "six_owner_nodes": len({r["intersection"] for r in six}),
            **{f"same_style_six_{style}": sum(r["style"] == style and r["sequence_status"] ==
                "SAME_MOVEMENT_SAME_STYLE_INITIAL_PREFIX" for r in six) for style in STYLES},
            "first_status_counts": dict(Counter(r["first_status"] for r in selected)),
            "sequence_status_counts": dict(Counter(r["sequence_status"] for r in selected))})
    write_csv(destination / "coverage.csv", coverage)
    good_coverage = all(c["first_owner_nodes"] >= 8 and c["six_sequences"] >= 30
        and c["six_owner_nodes"] >= 8 and all(c[f"first_{s}"] >= 10 for s in STYLES) for c in coverage)
    good_coverage &= all(sum(c[f"same_style_six_{s}"] for c in coverage) >= 10 for s in STYLES)
    six = [r for r in rows if r["sequence_status"].startswith("SAME_MOVEMENT_")]
    strata = []
    for style in (*STYLES, "mixed"):
        values = [r for r in six if (r["style"] == style and
                  r["sequence_status"] == "SAME_MOVEMENT_SAME_STYLE_INITIAL_PREFIX")
                  or (style == "mixed" and r["sequence_status"] == "SAME_MOVEMENT_MIXED_STYLE_INITIAL_PREFIX")]
        strata.append({"style": style, "sequences": len(values),
            "first_latency_median": median(r["first_latency_seconds"] for r in values) if values else None,
            "later_headway_median": median(r["later_headway_seconds"] for r in values) if values else None,
            **{f"intercept_rank{n}_median": median(r[f"intercept_rank{n}_seconds"] for r in values)
               if values else None for n in (4, 5, 6)},
            "negative_intercepts": sum(r[f"intercept_rank{n}_seconds"] < 0 for r in values for n in (4, 5, 6)),
            "receiving_nonempty_sequences": sum(r["receiving"]["vehicle_count"] > 0 for r in values)})
    write_csv(destination / "descriptive_service_strata.csv", strata)
    result = {"stage": stage, "measurement_complete": True, "coverage": coverage,
        "identification_coverage_passed": bool(good_coverage) if stage == "collection" else None,
        "decision": ("COVERAGE_AVAILABLE_SEMANTICS_ONLY" if good_coverage else
                     "INSUFFICIENT_SERVICE_INTERCEPT_IDENTIFICATION") if stage == "collection" else "ENGINEERING_SMOKE_ONLY",
        "parameter_fit_count": 0, "behavior_correction_authorized": False, "training_authorized": False,
        "strata": strata, "episodes": len(rows), "six_sequences": len(six),
        "negative_intercept_count": sum(r[f"intercept_rank{n}_seconds"] < 0 for r in six for n in (4, 5, 6)),
        "intercept_count": 3 * len(six)}
    (destination / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "collection"), required=True)
    print(json.dumps(analyze(parser.parse_args().stage), allow_nan=False))
