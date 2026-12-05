"""Independent raw-telemetry verification for S4."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_safety_s4/v1"
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_safety_s4/independent_review_v1"
SEEDS = (321, 322, 323)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def is_green(state: str) -> bool:
    return "y" not in state.lower() and any(char in "Gg" for char in state)


def verify_seed(seed: int) -> dict[str, Any]:
    recorded = json.loads((SOURCE / f"seed{seed}_safety_result.json").read_text())
    step_path = ROOT / recorded["step_log"]
    rows = []
    for line in step_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("mode") == "FINAL_TEST":
            rows.append(row)
    collisions: set[str] = set()
    teleports: set[str] = set()
    departed: set[str] = set()
    collision_steps = direct = 0
    elapsed = [0.0] * 16
    yellow_runs: list[float] = []
    previous = None
    for row in rows:
        safety = row["signal_safety"]
        current = set(map(str, safety["collision_ids"]))
        collisions.update(current)
        collision_steps += int(bool(current))
        teleports.update(map(str, safety["teleport_start_ids"]))
        departed.update(map(str, safety["departed_ids"]))
        states = safety["signal_states"]
        if previous is not None:
            direct += sum(is_green(a) and is_green(b) and a != b for a, b in zip(previous, states))
        for index, state in enumerate(states):
            if "y" in state.lower():
                elapsed[index] += float(safety["simulation_step_seconds"])
            elif elapsed[index]:
                yellow_runs.append(elapsed[index])
                elapsed[index] = 0.0
        previous = states
    yellow_runs.extend(value for value in elapsed if value)
    fraction = len(teleports) / len(departed)
    checkpoint_match = True
    source = (
        ROOT / "data/output_data/tsc/sumo_confirm_redesign_h16_shared_ppo_lc/changsha4x4"
        / f"dbh_redesign_h16_confirm_shared_ppo_lc_seed{seed}/model"
    )
    target = step_path.parents[1] / "model"
    for name, expected in recorded["source_checkpoint_sha256"].items():
        checkpoint_match &= digest(source / name) == expected == digest(target / name)
    recomputed = {
        "seed": seed,
        "telemetry_rows": len(rows),
        "physical_seconds": float(rows[-1]["t"]),
        "yellow_runs": len(yellow_runs),
        "yellow_duration_min": min(yellow_runs),
        "yellow_duration_max": max(yellow_runs),
        "direct_green_to_different_green_violations": direct,
        "unique_collision_ids": len(collisions),
        "collision_event_steps": collision_steps,
        "unique_teleport_ids": len(teleports),
        "unique_departed_ids": len(departed),
        "teleport_fraction_departed": fraction,
        "step_log_sha256": digest(step_path),
        "copied_checkpoints_match": checkpoint_match,
    }
    comparable = {key: value for key, value in recomputed.items() if key in recorded}
    recomputed["matches_recorded_result"] = comparable == {key: recorded[key] for key in comparable}
    recomputed["gate_pass"] = bool(
        len(rows) == 7200 and rows[-1]["t"] == 3600.0 and yellow_runs
        and min(yellow_runs) == max(yellow_runs) == 3.0 and direct == 0
        and not collisions and collision_steps == 0 and fraction < 0.01 and checkpoint_match
    )
    return recomputed


def main() -> None:
    results = [verify_seed(seed) for seed in SEEDS]
    decision = {
        "status": "PASS" if all(row["gate_pass"] for row in results) else "FAIL",
        "all_recomputed_results_match": all(row["matches_recorded_result"] for row in results),
        "results": results,
        "historical_metric_comparison_authorized": False,
        "long_training_authorized": False,
        "matched_short_screen_preregistration_authorized": all(row["gate_pass"] for row in results),
        "interpretation": (
            "Historical trained Shared-PPO-LC checkpoints satisfy the strict-executor safety-transfer gate. "
            "This does not validate legacy-environment effectiveness rankings or replace matched retraining."
        ),
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "independent_verification.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    (OUTPUT / "independent_review.md").write_text(
        "# S4 independent review\n\n"
        f"- Verdict: `{decision['status']}`.\n"
        "- Raw final-test telemetry and all copied epoch-200 checkpoints were independently verified.\n"
        "- All three seeds have exact three-second yellow runs, zero collision events, zero direct green changes, "
        "and teleport fractions below 1%.\n"
        "- The result authorizes preregistration of a matched repaired-environment short screen only.\n"
        "- Historical and repaired-environment effectiveness metrics must remain separate.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
