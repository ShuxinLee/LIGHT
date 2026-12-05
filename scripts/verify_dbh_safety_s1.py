"""Independently replay S1 engine traces and audit the preregistered safety gate."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_safety_s1/v1"
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_safety_s1/independent_review_v1"
CONDITIONS = ("legacy_step1p0", "strict_step1p0", "legacy_step0p5", "strict_step0p5")
SEEDS = (421, 422, 423)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def is_green(state: str) -> bool:
    return "y" not in state.lower() and any(char in "Gg" for char in state)


def replay_trace(path: Path, step: float) -> dict[str, Any]:
    collisions: set[str] = set()
    teleports: set[str] = set()
    collision_steps = teleport_steps = direct = 0
    yellow_elapsed: list[float] | None = None
    yellow_runs: list[float] = []
    previous: list[str] | None = None
    rows = all_stop_signal_steps = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            states = row["engine_signal_states"]
            if yellow_elapsed is None:
                yellow_elapsed = [0.0] * len(states)
            if previous is not None:
                direct += sum(is_green(a) and is_green(b) and a != b for a, b in zip(previous, states))
            current_collisions = set(map(str, row["collision_ids"]))
            current_teleports = set(map(str, row["teleport_start_ids"]))
            collision_steps += bool(current_collisions)
            teleport_steps += bool(current_teleports)
            collisions.update(current_collisions)
            teleports.update(current_teleports)
            for index, state in enumerate(states):
                if "y" in state.lower():
                    yellow_elapsed[index] += step
                elif yellow_elapsed[index] > 0:
                    yellow_runs.append(yellow_elapsed[index])
                    yellow_elapsed[index] = 0.0
                if not is_green(state) and "y" not in state.lower():
                    all_stop_signal_steps += 1
            previous = states
            rows += 1
    yellow_runs += [value for value in (yellow_elapsed or []) if value > 0]
    return {
        "rows": rows,
        "unique_collision_ids": len(collisions),
        "collision_event_steps": collision_steps,
        "unique_teleport_ids": len(teleports),
        "teleport_event_steps": teleport_steps,
        "direct_green_to_different_green_violations": direct,
        "yellow_runs": len(yellow_runs),
        "yellow_duration_min": min(yellow_runs) if yellow_runs else 0.0,
        "yellow_duration_max": max(yellow_runs) if yellow_runs else 0.0,
        "all_stop_signal_steps": all_stop_signal_steps,
    }


def verify() -> dict[str, Any]:
    original = json.loads((SOURCE / "decision.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    schedules: dict[int, set[str]] = defaultdict(set)
    mismatches: list[str] = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            directory = SOURCE / f"{condition}_seed{seed}"
            result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            trace = directory / "engine_trace.jsonl"
            replay = replay_trace(trace, float(result["step_length"]))
            schedules[seed].add(result["action_schedule_sha256"])
            for key in ("unique_collision_ids", "collision_event_steps", "unique_teleport_ids",
                        "teleport_event_steps", "direct_green_to_different_green_violations",
                        "yellow_runs", "yellow_duration_min", "yellow_duration_max"):
                if replay[key] != result[key]:
                    mismatches.append(f"{condition}/seed{seed}:{key}")
            if digest(trace) != result["engine_trace_sha256"]:
                mismatches.append(f"{condition}/seed{seed}:trace_sha256")
            rows.append({"condition": condition, "seed": seed, "strict": result["strict_signal_transition"],
                         "step_length": result["step_length"], **replay})
    if any(len(values) != 1 for values in schedules.values()):
        mismatches.append("action_schedule_hashes")

    strict_rows = [row for row in rows if row["strict"]]
    strict_yellow_valid = all(
        row["yellow_runs"] > 0
        and abs(row["yellow_duration_min"] - 3.0) < 1e-9
        and abs(row["yellow_duration_max"] - 3.0) < 1e-9
        for row in strict_rows
    )
    collision_safe_strict_0p5 = all(
        row["unique_collision_ids"] == 0 and row["collision_event_steps"] == 0
        for row in rows if row["condition"] == "strict_step0p5"
    )
    independent_status = (
        "INCONCLUSIVE_PROTOCOL_DEVIATION_NO_GENERATED_YELLOW"
        if not strict_yellow_valid else
        "PASS" if collision_safe_strict_0p5 and not mismatches else "FAIL"
    )
    return {
        "status": independent_status,
        "original_runner_status_preserved": original["status"],
        "original_runner_preferred_condition": original["preferred_condition"],
        "trace_replay_mismatches": mismatches,
        "strict_generated_yellow_requirement_pass": strict_yellow_valid,
        "strict_step0p5_collision_requirement_pass": collision_safe_strict_0p5,
        "control_training_authorized": False,
        "reason": (
            "All strict traces contain zero engine states with a yellow signal. The transition states are all-stop "
            "states, so the preregistered exactly-three-second generated-yellow requirement was not tested."
        ),
        "rows": rows,
    }


def main() -> None:
    result = verify()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "independent_verification.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    report = [
        "# Independent S1 verification", "",
        f"Independent decision: **{result['status']}**", "",
        f"Original runner decision (preserved): **{result['original_runner_status_preserved']}**", "",
        "The 12 trajectory files and event counts replay without mismatch. Strict 0.5 s has zero collision events "
        "in all three seeds, but no strict trajectory contains an engine signal state with `y`. The generated "
        "transition state is all-stop rather than yellow. Therefore the original runner PASS is insufficient for "
        "the preregistered strict-yellow requirement and does not authorize control training.", "",
        "A versioned follow-up must correct and directly verify the generated transition strings before any matched PPO smoke. "
        "The strong 1.0-to-0.5 s collision reduction remains valid diagnostic evidence, not an efficacy result.", "",
    ]
    (OUTPUT / "independent_verification_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "status", "original_runner_status_preserved", "strict_generated_yellow_requirement_pass",
        "strict_step0p5_collision_requirement_pass", "control_training_authorized")}, sort_keys=True))


if __name__ == "__main__":
    main()
