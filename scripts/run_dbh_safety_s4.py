"""Evaluate frozen H16 checkpoints under the preregistered S4 safety protocol."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/s4-trained-policy-safety-transfer/protocol_v1.md"
PROTOCOL_SHA256 = "5D3D3F5D6F3CCC3C467A8850DF722085C504B92FC24B96B7F8BAC5A5E2EA6099"
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_safety_s4/v1"
SEEDS = (321, 322, 323)
HARMFUL = re.compile(
    r"Traceback|Killed|CUDA out of memory|OutOfMemory|TypeError|phase index|"
    r"observation shape|action space|reward shape|behavior_data error",
    re.IGNORECASE,
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def is_green(state: str) -> bool:
    return "y" not in state.lower() and any(char in "Gg" for char in state)


def source_model_dir(seed: int) -> Path:
    return (
        ROOT / "data/output_data/tsc/sumo_confirm_redesign_h16_shared_ppo_lc/changsha4x4"
        / f"dbh_redesign_h16_confirm_shared_ppo_lc_seed{seed}/model"
    )


def target_output(seed: int) -> Path:
    return (
        ROOT / "data/output_data/tsc/sumo_safety_s4_shared_ppo_lc"
        / f"changsha4x4_safety_s4_seed{seed}" / f"s4_seed{seed}"
    )


def checkpoint_manifest(seed: int) -> dict[str, str]:
    files = sorted(source_model_dir(seed).glob("200_*.pt"))
    if len(files) != 16:
        raise ValueError(f"seed {seed} expected 16 epoch-200 checkpoints, found {len(files)}")
    return {path.name: digest(path) for path in files}


def preflight() -> dict[str, Any]:
    if digest(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("S4 protocol changed")
    status_rows = list(csv.DictReader(
        (ROOT / "outputs/behavior_signal_summary/dbh_redesign_h16_confirmation_200ep/run_status.csv")
        .open(encoding="utf-8")
    ))
    for seed in SEEDS:
        matching = [
            row for row in status_rows
            if row["method"] == "Shared-PPO-LC" and int(row["seed"]) == seed
        ]
        if len(matching) != 1 or matching[0]["status"] != "COMPLETED" or matching[0]["last_episode"] != "200":
            raise ValueError(f"seed {seed} source confirmation is not complete")
        sim = json.loads((ROOT / f"configs/sim/changsha4x4_safety_s4_seed{seed}.cfg").read_text())
        runtime = (ROOT / f"data/sumo/changsha4x4/safety_s4/seed{seed}.sumocfg").read_text()
        if sim["interval"] != 0.5 or sim["demand_scale"] != 1.0:
            raise ValueError("S4 simulation factor mismatch")
        if f'<seed value="{seed}"' not in runtime or '<step-length value="0.5"' not in runtime:
            raise ValueError("S4 explicit runtime seed/step mismatch")
        checkpoint_manifest(seed)
        if target_output(seed).exists():
            raise FileExistsError(f"S4 target already exists for seed {seed}")
    if OUTPUT.exists():
        raise FileExistsError("S4 output already exists")
    return {
        "status": "PRE_RUN_PASS",
        "seeds": list(SEEDS),
        "evaluation_only": True,
        "train_model": False,
        "test_steps": 7200,
        "step_length": 0.5,
        "action_interval": 20,
        "protocol_sha256": PROTOCOL_SHA256,
        "source_checkpoint_sha256": {str(seed): checkpoint_manifest(seed) for seed in SEEDS},
    }


def stage_checkpoints(seed: int) -> None:
    target = target_output(seed) / "model"
    target.mkdir(parents=True)
    for source in sorted(source_model_dir(seed).glob("200_*.pt")):
        shutil.copy2(source, target / source.name)


def analyze(seed: int, log_text: str) -> dict[str, Any]:
    candidates = list((target_output(seed) / "logger").glob("*_STEP.jsonl"))
    if len(candidates) != 1:
        raise ValueError(f"seed {seed} expected one step log, found {len(candidates)}")
    rows = [
        json.loads(line) for line in candidates[0].read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("mode") == "FINAL_TEST"
    ]
    collisions: set[str] = set()
    teleports: set[str] = set()
    departed: set[str] = set()
    collision_steps = direct = 0
    elapsed = [0.0] * 16
    yellow_runs: list[float] = []
    previous = None
    for row in rows:
        safety = row["signal_safety"]
        states = safety["signal_states"]
        current = set(map(str, safety["collision_ids"]))
        collision_steps += int(bool(current))
        collisions.update(current)
        teleports.update(map(str, safety["teleport_start_ids"]))
        departed.update(map(str, safety["departed_ids"]))
        if previous is not None:
            direct += sum(is_green(a) and is_green(b) and a != b for a, b in zip(previous, states))
        for index, state in enumerate(states):
            if "y" in state.lower():
                elapsed[index] += 0.5
            elif elapsed[index]:
                yellow_runs.append(elapsed[index])
                elapsed[index] = 0.0
        previous = states
    yellow_runs.extend(value for value in elapsed if value)
    final_lines = re.findall(r"Final Travel Time is[^\r\n]+", log_text)
    fraction = len(teleports) / len(departed) if departed else None
    result = {
        "seed": seed,
        "status": "COMPLETED",
        "telemetry_rows": len(rows),
        "physical_seconds": float(rows[-1]["t"]),
        "yellow_runs": len(yellow_runs),
        "yellow_duration_min": min(yellow_runs) if yellow_runs else 0.0,
        "yellow_duration_max": max(yellow_runs) if yellow_runs else 0.0,
        "direct_green_to_different_green_violations": direct,
        "unique_collision_ids": len(collisions),
        "collision_event_steps": collision_steps,
        "unique_teleport_ids": len(teleports),
        "unique_departed_ids": len(departed),
        "teleport_fraction_departed": fraction,
        "final_metric_line": final_lines[-1] if len(final_lines) == 1 else None,
        "final_metric_line_count": len(final_lines),
        "harmful_error_count": len(HARMFUL.findall(log_text)),
        "step_log": str(candidates[0].relative_to(ROOT)),
        "step_log_sha256": digest(candidates[0]),
        "source_checkpoint_sha256": checkpoint_manifest(seed),
    }
    result["copied_checkpoints_match"] = all(
        digest(target_output(seed) / "model" / name) == value
        for name, value in result["source_checkpoint_sha256"].items()
    )
    result["gate_pass"] = bool(
        len(rows) == 7200 and result["physical_seconds"] == 3600.0
        and yellow_runs and min(yellow_runs) == max(yellow_runs) == 3.0
        and direct == 0 and not collisions and collision_steps == 0
        and fraction is not None and fraction < 0.01
        and len(final_lines) == 1 and not result["harmful_error_count"]
        and result["copied_checkpoints_match"]
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    check = preflight()
    if not args.execute:
        print(json.dumps(check, sort_keys=True))
        return
    OUTPUT.mkdir(parents=True)
    write_json(OUTPUT / "registration.json", {"registered_at": now(), **check})
    status = {"status": "RUNNING", "total": 3, "completed": 0, "running": 0,
              "pending": 3, "failed": 0, "runs": [], "long_training_authorized": False}
    try:
        for seed in SEEDS:
            stage_checkpoints(seed)
            row = {"seed": seed, "status": "RUNNING", "start_time": now()}
            status["runs"].append(row)
            status["running"] = 1
            status["pending"] -= 1
            write_json(OUTPUT / "run_status.json", status)
            log_path = OUTPUT / f"trained_shared_ppo_lc_seed{seed}.log"
            command = [
                sys.executable, "-u", str(ROOT / "run.py"), "-t", "tsc", "-a",
                "safety_s4_shared_ppo_lc", "-w", "sumo", "-n",
                f"changsha4x4_safety_s4_seed{seed}", "-d", "onfly", "--interface",
                "libsumo", "--seed", str(seed), "--prefix", f"s4_seed{seed}",
                "--ngpu", "0", "--debug", "false",
            ]
            environment = os.environ.copy()
            environment.setdefault("SUMO_HOME", "/usr/share/sumo")
            environment["PYTHONPATH"] = f"{environment['SUMO_HOME']}/tools:" + environment.get("PYTHONPATH", "")
            with log_path.open("x", encoding="utf-8") as log:
                code = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=1800).returncode
            if code:
                raise RuntimeError(f"S4 seed {seed} exited {code}")
            result = analyze(seed, log_path.read_text(encoding="utf-8", errors="replace"))
            write_json(OUTPUT / f"seed{seed}_safety_result.json", result)
            row.update(status="COMPLETED", end_time=now(), gate_pass=result["gate_pass"])
            status["completed"] += 1
            status["running"] = 0
            write_json(OUTPUT / "run_status.json", status)
            print(json.dumps(row), flush=True)
        results = [json.loads((OUTPUT / f"seed{seed}_safety_result.json").read_text()) for seed in SEEDS]
        decision = "PASS" if all(row["gate_pass"] for row in results) else "FAIL"
        write_json(OUTPUT / "decision.json", {
            "status": decision,
            "results": results,
            "long_training_authorized": False,
            "matched_short_screen_preregistration_authorized": decision == "PASS",
            "historical_metric_comparison_authorized": False,
        })
        status.update(status="COMPLETED", decision=decision)
    except Exception:
        status.update(status="FAILED", failure=traceback.format_exc(), running=0, failed=status["failed"] + 1)
        if status["runs"] and status["runs"][-1]["status"] == "RUNNING":
            status["runs"][-1].update(status="FAILED", end_time=now())
        raise
    finally:
        status["ended_at"] = now()
        write_json(OUTPUT / "run_status.json", status)
    print(json.dumps({"status": status["status"], "decision": status.get("decision")}), flush=True)


if __name__ == "__main__":
    main()
