"""Run and audit the preregistered matched Shared-PPO-LC safety smoke."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROTOCOL = ROOT / "experiments/s3-matched-ppo-safety-smoke/protocol_v1.md"
PROTOCOL_SHA256 = "49CD23D7A9B8D908C3189D29B71E1B0827445C345933D6253E3BC4BB9D225C62"
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_safety_s3/v2"
SEEDS = (441, 442, 443)
HARMFUL = re.compile(
    r"Traceback|Killed|CUDA out of memory|OutOfMemory|TypeError|phase index|observation shape|"
    r"action space|reward shape|behavior_data error",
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


def files_to_freeze() -> list[str]:
    paths = [
        "experiments/s3-matched-ppo-safety-smoke/protocol_v1.md",
        "scripts/run_dbh_safety_s3.py", "world/world_sumo.py", "trainer/tsc_trainer.py",
        "agent/shared_ppo.py", "configs/tsc/safety_s3_shared_ppo_lc.yml",
        "data/raw_data/changsha4x4/changsha4x4.net.xml",
        "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml",
        "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.vtype.xml",
    ]
    for seed in SEEDS:
        paths += [f"configs/sim/changsha4x4_safety_s3_seed{seed}.cfg",
                  f"data/sumo/changsha4x4/safety_s3/seed{seed}.sumocfg"]
    return paths


def model_output(seed: int) -> Path:
    return (ROOT / "data/output_data/tsc/sumo_safety_s3_shared_ppo_lc"
            / f"changsha4x4_safety_s3_seed{seed}" / f"s3v2_seed{seed}")


def snapshot() -> dict[str, str]:
    return {path: digest(ROOT / path) for path in files_to_freeze()}


def preflight() -> dict[str, Any]:
    from common.utils import load_config

    if digest(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("S3 protocol changed")
    s2 = json.loads((ROOT / "outputs/behavior_signal_summary/dbh_safety_s2/v1/decision.json").read_text())
    s2_independent = json.loads((ROOT / "outputs/behavior_signal_summary/dbh_safety_s2/independent_review_v1/independent_verification.json").read_text())
    if s2["status"] != "PASS" or s2_independent["status"] != "PASS":
        raise ValueError("S2 safety prerequisite did not pass")
    config, _, errors = load_config(str(ROOT / "configs/tsc/safety_s3_shared_ppo_lc.yml"))
    if errors:
        raise ValueError(errors)
    trainer, world = config["trainer"], config["world"]
    if (trainer["episodes"], trainer["steps"], trainer["test_steps"], trainer["action_interval"]) != (1, 7200, 7200, 20):
        raise ValueError("S3 physical-time budget changed")
    if not (world["only_signal_control"] and world["disable_route_guidance"]
            and world["disable_reroute"] and world["disable_dynamic_assignment"]
            and world["strict_signal_transition"] and world["safety_diagnostics_enabled"]):
        raise ValueError("S3 signal-only/safety settings changed")
    if world["behavior_reward"]["enabled"] or world["behavior_state"]["enabled"]:
        raise ValueError("S3 baseline unexpectedly uses behavior state/reward")
    for seed in SEEDS:
        sim = json.loads((ROOT / f"configs/sim/changsha4x4_safety_s3_seed{seed}.cfg").read_text())
        xml = (ROOT / f"data/sumo/changsha4x4/safety_s3/seed{seed}.sumocfg").read_text()
        if sim["interval"] != 0.5 or sim["demand_scale"] != 1.0:
            raise ValueError("S3 simulator factor mismatch")
        if f'<seed value="{seed}"' not in xml or '<step-length value="0.5"' not in xml:
            raise ValueError("S3 runtime seed/step mismatch")
        if model_output(seed).exists():
            raise FileExistsError(f"S3 model output already exists for seed {seed}")
    if OUTPUT.exists():
        raise FileExistsError("S3 v1 output already exists")
    return {"status": "PRE_RUN_PASS", "seeds": list(SEEDS), "episodes": 1,
            "train_steps": 7200, "test_steps": 7200, "action_interval": 20,
            "step_length": 0.5, "control_training_scope": "one_episode_safety_smoke_only",
            "snapshot": snapshot()}


def analyze_step_log(seed: int, log_text: str) -> dict[str, Any]:
    directory = model_output(seed) / "logger"
    candidates = list(directory.glob("*_STEP.jsonl"))
    if len(candidates) != 1:
        raise ValueError(f"seed {seed} expected one step log, found {len(candidates)}")
    rows = []
    with candidates[0].open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("mode") == "FINAL_TEST":
                rows.append(row)
    if len(rows) != 7200:
        raise ValueError(f"seed {seed} final-test telemetry rows={len(rows)}")
    collisions: set[str] = set()
    teleports: set[str] = set()
    departed: set[str] = set()
    collision_steps = direct = 0
    yellow_elapsed = [0.0] * 16
    yellow_runs: list[float] = []
    previous = None
    for row in rows:
        safety = row.get("signal_safety")
        if not safety or safety["simulation_step_seconds"] != 0.5:
            raise ValueError("missing or mismatched safety telemetry")
        if not safety["strict_signal_transition"] or not safety["only_signal_control"] or not safety["disable_route_guidance"]:
            raise ValueError("runtime boundary violation")
        states = safety["signal_states"]
        current_collisions = set(map(str, safety["collision_ids"]))
        collision_steps += bool(current_collisions)
        collisions.update(current_collisions)
        teleports.update(map(str, safety["teleport_start_ids"]))
        departed.update(map(str, safety["departed_ids"]))
        if previous is not None:
            direct += sum(is_green(a) and is_green(b) and a != b for a, b in zip(previous, states))
        for index, state in enumerate(states):
            if "y" in state.lower():
                yellow_elapsed[index] += 0.5
            elif yellow_elapsed[index] > 0:
                yellow_runs.append(yellow_elapsed[index])
                yellow_elapsed[index] = 0.0
        previous = states
    yellow_runs += [value for value in yellow_elapsed if value > 0]
    final_lines = re.findall(r"Final Travel Time is[^\r\n]+", log_text)
    harmful = HARMFUL.findall(log_text)
    result = {
        "seed": seed, "status": "COMPLETED", "telemetry_rows": len(rows),
        "physical_seconds": float(rows[-1]["t"]), "yellow_runs": len(yellow_runs),
        "yellow_duration_min": min(yellow_runs) if yellow_runs else 0.0,
        "yellow_duration_max": max(yellow_runs) if yellow_runs else 0.0,
        "direct_green_to_different_green_violations": direct,
        "unique_collision_ids": len(collisions), "collision_event_steps": collision_steps,
        "unique_teleport_ids": len(teleports), "unique_departed_ids": len(departed),
        "teleport_fraction_departed": len(teleports) / len(departed) if departed else None,
        "final_metric_line": final_lines[-1] if len(final_lines) == 1 else None,
        "final_metric_line_count": len(final_lines), "harmful_error_count": len(harmful),
        "step_log": str(candidates[0].relative_to(ROOT)), "step_log_sha256": digest(candidates[0]),
    }
    result["gate_pass"] = (
        result["telemetry_rows"] == 7200 and result["physical_seconds"] == 3600.0
        and result["yellow_runs"] > 0 and result["yellow_duration_min"] == 3.0
        and result["yellow_duration_max"] == 3.0 and direct == 0
        and len(collisions) == 0 and collision_steps == 0
        and result["teleport_fraction_departed"] < 0.01
        and result["final_metric_line_count"] == 1 and result["harmful_error_count"] == 0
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
    initial_snapshot = check["snapshot"]
    try:
        for seed in SEEDS:
            row = {"seed": seed, "status": "RUNNING", "start_time": now()}
            status["runs"].append(row)
            status["running"] = 1
            status["pending"] -= 1
            write_json(OUTPUT / "run_status.json", status)
            log_path = OUTPUT / f"shared_ppo_lc_seed{seed}.log"
            command = [sys.executable, "-u", str(ROOT / "run.py"), "-t", "tsc", "-a",
                       "safety_s3_shared_ppo_lc", "-w", "sumo", "-n",
                       f"changsha4x4_safety_s3_seed{seed}", "-d", "onfly", "--interface",
                       "libsumo", "--seed", str(seed), "--prefix", f"s3v2_seed{seed}",
                       "--ngpu", "0", "--debug", "false"]
            environment = os.environ.copy()
            environment.setdefault("SUMO_HOME", "/usr/share/sumo")
            environment["PYTHONPATH"] = f"{environment['SUMO_HOME']}/tools:" + environment.get("PYTHONPATH", "")
            with log_path.open("x", encoding="utf-8") as log:
                code = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=1800).returncode
            if code:
                raise RuntimeError(f"S3 seed {seed} exited {code}")
            result = analyze_step_log(seed, log_path.read_text(encoding="utf-8", errors="replace"))
            write_json(OUTPUT / f"seed{seed}_safety_result.json", result)
            row.update(status="COMPLETED", end_time=now(), gate_pass=result["gate_pass"])
            status["completed"] += 1
            status["running"] = 0
            write_json(OUTPUT / "run_status.json", status)
            print(json.dumps(row), flush=True)
        if snapshot() != initial_snapshot:
            raise ValueError("S3 frozen files changed during execution")
        results = [json.loads((OUTPUT / f"seed{seed}_safety_result.json").read_text()) for seed in SEEDS]
        decision = "PASS" if all(row["gate_pass"] for row in results) else "FAIL"
        with (OUTPUT / "safety_results.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        write_json(OUTPUT / "decision.json", {"status": decision, "results": results,
                                               "long_training_authorized": False,
                                               "new_screening_preregistration_authorized": decision == "PASS",
                                               "historical_metric_comparison_authorized": False})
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
