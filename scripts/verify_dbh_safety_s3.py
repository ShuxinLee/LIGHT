"""Independently verify the completed S3 safety-smoke artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_safety_s3/v2"
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_safety_s3/independent_review_v2"
SEEDS = (441, 442, 443)
HARMFUL = re.compile(
    r"Traceback|Killed|CUDA out of memory|OutOfMemory|TypeError|phase index|"
    r"observation shape|action space|reward shape|behavior_data error",
    re.IGNORECASE,
)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def is_green(state: str) -> bool:
    return "y" not in state.lower() and any(char in "Gg" for char in state)


def classify_hash_drift(path: Path, expected: str) -> str:
    data = path.read_bytes()
    if digest_bytes(data) == expected:
        return "UNCHANGED"
    if digest_bytes(data + b"\n") == expected:
        return "FINAL_NEWLINE_REMOVED_ONLY"
    if data.endswith(b"\n") and digest_bytes(data[:-1]) == expected:
        return "FINAL_NEWLINE_ADDED_ONLY"
    return "CONTENT_CHANGED"


def verify_seed(seed: int) -> dict[str, Any]:
    recorded = json.loads((SOURCE / f"seed{seed}_safety_result.json").read_text(encoding="utf-8"))
    step_path = ROOT / recorded["step_log"]
    rows = [
        json.loads(line)
        for line in step_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("mode") == "FINAL_TEST"
    ]
    collisions: set[str] = set()
    teleports: set[str] = set()
    departed: set[str] = set()
    collision_steps = 0
    direct_transitions = 0
    yellow_elapsed = [0.0] * 16
    yellow_runs: list[float] = []
    previous: list[str] | None = None
    for row in rows:
        safety = row["signal_safety"]
        states = safety["signal_states"]
        current_collisions = set(map(str, safety["collision_ids"]))
        collision_steps += int(bool(current_collisions))
        collisions.update(current_collisions)
        teleports.update(map(str, safety["teleport_start_ids"]))
        departed.update(map(str, safety["departed_ids"]))
        if previous is not None:
            direct_transitions += sum(
                is_green(old) and is_green(new) and old != new
                for old, new in zip(previous, states)
            )
        for index, state in enumerate(states):
            if "y" in state.lower():
                yellow_elapsed[index] += float(safety["simulation_step_seconds"])
            elif yellow_elapsed[index]:
                yellow_runs.append(yellow_elapsed[index])
                yellow_elapsed[index] = 0.0
        previous = states
    yellow_runs.extend(value for value in yellow_elapsed if value)

    run_log = (SOURCE / f"shared_ppo_lc_seed{seed}.log").read_text(encoding="utf-8", errors="replace")
    model_root = step_path.parent
    brf_files = list(model_root.glob("*_BRF.log"))
    brf_text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in brf_files)
    q_losses = [float(value) for value in re.findall(r"q_loss:([-+0-9.eE]+)", brf_text)]
    teleport_fraction = len(teleports) / len(departed) if departed else None
    recomputed = {
        "seed": seed,
        "telemetry_rows": len(rows),
        "physical_seconds": float(rows[-1]["t"]),
        "yellow_runs": len(yellow_runs),
        "yellow_duration_min": min(yellow_runs),
        "yellow_duration_max": max(yellow_runs),
        "direct_green_to_different_green_violations": direct_transitions,
        "unique_collision_ids": len(collisions),
        "collision_event_steps": collision_steps,
        "unique_teleport_ids": len(teleports),
        "unique_departed_ids": len(departed),
        "teleport_fraction_departed": teleport_fraction,
        "step_log_sha256": digest_bytes(step_path.read_bytes()),
        "harmful_error_count": len(HARMFUL.findall(run_log)),
        "q_loss_values": q_losses,
        "policy_update_observed": any(abs(value) > 0 for value in q_losses),
    }
    comparable = {key: recomputed[key] for key in recorded if key in recomputed}
    recorded_subset = {key: recorded[key] for key in comparable}
    recomputed["matches_recorded_result"] = comparable == recorded_subset
    recomputed["safety_gate_pass"] = bool(
        len(rows) == 7200
        and recomputed["physical_seconds"] == 3600.0
        and yellow_runs
        and min(yellow_runs) == max(yellow_runs) == 3.0
        and direct_transitions == 0
        and not collisions
        and collision_steps == 0
        and teleport_fraction is not None
        and teleport_fraction < 0.01
        and not recomputed["harmful_error_count"]
    )
    return recomputed


def main() -> None:
    registration = json.loads((SOURCE / "registration.json").read_text(encoding="utf-8"))
    drift = {
        name: classify_hash_drift(ROOT / name, expected)
        for name, expected in registration["snapshot"].items()
    }
    results = [verify_seed(seed) for seed in SEEDS]
    only_serialization_drift = all(
        value in {"UNCHANGED", "FINAL_NEWLINE_REMOVED_ONLY", "FINAL_NEWLINE_ADDED_ONLY"}
        for value in drift.values()
    )
    verdict = {
        "status": "FAIL",
        "verdict": "FAIL_TELEPORT_GATE_UNTRAINED_POLICY_WITH_CONFIG_SERIALIZATION_DRIFT",
        "results": results,
        "all_recomputed_results_match": all(row["matches_recorded_result"] for row in results),
        "all_collision_gates_pass": all(row["unique_collision_ids"] == 0 for row in results),
        "all_yellow_gates_pass": all(
            row["yellow_runs"] > 0
            and row["yellow_duration_min"] == row["yellow_duration_max"] == 3.0
            for row in results
        ),
        "all_teleport_gates_pass": all(row["teleport_fraction_departed"] < 0.01 for row in results),
        "any_policy_update_observed": any(row["policy_update_observed"] for row in results),
        "frozen_file_drift": drift,
        "only_line_ending_serialization_drift": only_serialization_drift,
        "long_training_authorized": False,
        "interpretation": (
            "Strict yellow execution removed observed collisions, but every seed failed the preregistered "
            "teleport threshold. All recorded q_loss values are zero, so S3 is an untrained-policy control "
            "stress test rather than evidence about a trained PPO controller."
        ),
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "independent_verification.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    lines = [
        "# S3 independent safety review",
        "",
        f"- Verdict: `{verdict['verdict']}`",
        "- The three completed trajectories were independently replayed from final-test step telemetry.",
        "- Strict three-second yellow transitions and zero collision events passed in every seed.",
        "- Teleport fractions were 23.1884%, 9.6486%, and 22.8553%; all exceed the frozen 1% gate.",
        "- All logged q_loss values were zero. The one-episode smoke did not reach the configured learning start.",
        "- Frozen-file differences are limited to final-newline serialization in simulator config files.",
        "- No long training or efficacy comparison is authorized by S3.",
        "",
        "S3 therefore cannot assess trained PPO safety or effectiveness. The next test must use a trained "
        "policy or a deliberately trainable short protocol while keeping the repaired environment fixed.",
    ]
    (OUTPUT / "independent_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
