"""Paired integration smoke for the minimal B24 PPO behavior residual."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/behavior_signal_summary/b24_phase_behavior_residual/smoke_v1"
PROTOCOL = ROOT / "experiments/b24-ppo-phase-behavior-residual/protocol_v1.md"
SEED = 1230
METHODS = {
    "ppo": ("configs/tsc/ppo.yml", "ppo"),
    "pbr_ppo": ("configs/tsc/phase_behavior_residual_ppo.yml", "phase_behavior_residual_ppo"),
}
HARMFUL = (
    "traceback", "killed", "out of memory", "cuda error", "typeerror",
    "phase index", "observation shape", "action space error", "reward shape",
    "behavior_data error",
)
MARKER = "[PhaseBehaviorResidualPPOB24Diagnostic] "


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alias(method: str) -> str:
    return f"b24_smoke_{method}_s{SEED}"


def child(method: str) -> None:
    import scripts.run_b23_expanded_baseline_smoke as base

    base.OUT = OUT
    base.PROTOCOL = PROTOCOL
    base.SEED = SEED
    base.METHODS = METHODS
    base.alias = alias
    base.child(method)


def prepare() -> dict[str, str]:
    import yaml
    from utils.logger import load_config

    OUT.mkdir(parents=True, exist_ok=False)
    reference_path = ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg"
    reference = json.loads(reference_path.read_text())
    net_path = ROOT / reference["dir"] / reference["roadnetFile"]
    route_path = ROOT / reference["dir"] / reference["flowFile"]
    hashes = {
        str(path.relative_to(ROOT)): digest(path)
        for path in (reference_path, net_path, route_path, PROTOCOL)
    }
    runs: list[dict[str, object]] = []
    for method, (source, source_name) in METHODS.items():
        name = alias(method)
        directory = OUT / method
        directory.mkdir()
        config_path = ROOT / "configs/tsc" / f"{name}.yml"
        sim_path = ROOT / "configs/sim" / f"{name}.cfg"
        if config_path.exists() or sim_path.exists():
            raise FileExistsError(f"Preserving generated B24 smoke config for {method}")
        config, _ = load_config(source)
        config["world"].update(
            interval=0.5,
            seed=SEED,
            freeze_sim_config=True,
            only_signal_control=True,
            disable_route_guidance=True,
            disable_reroute=True,
            disable_dynamic_assignment=True,
            disable_emv_injection=True,
            disable_emv_preemption=True,
            emv_preemption="none",
            strict_signal_transition=True,
            strict_yellow_duration_seconds=3.0,
            safety_diagnostics_enabled=True,
            behavior_state={"enabled": False},
            behavior_data={"enabled": False},
            behavior_reward={"enabled": False},
        )
        config["model"].update(
            name=name,
            train_model=True,
            test_model=True,
            load_model=False,
            device="cuda",
            use_gpu=True,
            batch_size=32,
            update_interval=32,
            behavior_gate=False,
            behavior_graph=False,
            behavior_confidence=False,
            use_behavior_gate=False,
            use_behavior_graph=False,
            use_behavior_confidence=False,
        )
        config["trainer"].update(
            episodes=1,
            steps=1200,
            test_steps=1200,
            action_interval=20,
            test_when_train=False,
            learning_start=0,
            buffer_size=256,
            update_model_rate=1,
            update_target_rate=10,
            yellow_length=3,
        )
        config["logger"].update(save_rate=1)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))

        xml = ET.Element("configuration")
        inputs = ET.SubElement(xml, "input")
        ET.SubElement(inputs, "net-file", value=str(net_path.resolve()))
        ET.SubElement(inputs, "route-files", value=str(route_path.resolve()))
        random_number = ET.SubElement(xml, "random_number")
        ET.SubElement(random_number, "seed", value=str(SEED))
        timing = ET.SubElement(xml, "time")
        ET.SubElement(timing, "step-length", value="0.5")
        processing = ET.SubElement(xml, "processing")
        ET.SubElement(processing, "scale", value="1")
        runtime_config = directory / "runtime.sumocfg"
        ET.ElementTree(xml).write(runtime_config)
        sim_path.write_text(json.dumps({
            **reference,
            "name": name,
            "seed": SEED,
            "demand_scale": 1.0,
            "combined_file": str(runtime_config.resolve()),
        }, indent=2))
        for path in (ROOT / source, config_path, sim_path, runtime_config):
            hashes[str(path.relative_to(ROOT))] = digest(path)
        save(directory / "status.json", {"status": "PENDING"})
        runs.append({"method": method, "alias": name, "source_model": source_name})

    for path in (
        Path(__file__),
        ROOT / "scripts/run_b23_expanded_baseline_smoke.py",
        ROOT / "agent/phase_behavior_residual_ppo.py",
        ROOT / "agent/shared_phase_behavior_residual_ppo.py",
        ROOT / "utils/behavior/phase_vtype_provider.py",
    ):
        hashes[str(path.relative_to(ROOT))] = digest(path)
    save(OUT / "registration.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "seed": SEED,
        "methods": list(METHODS),
        "runs": runs,
        "max_parallel": 1,
        "effectiveness_ranking_authorized": False,
        "hashes": hashes,
    })
    return hashes


def parse_mechanism(log_text: str) -> dict[str, object]:
    records = []
    for line in log_text.splitlines():
        if MARKER in line:
            records.append(json.loads(line.split(MARKER, 1)[1]))
    latest_by_rank: dict[int, dict] = {}
    for record in records:
        latest_by_rank[int(record["rank"])] = record
    calm = sum(int(record.get("type_counts", {}).get("calm", 0)) for record in records)
    neutral = sum(int(record.get("type_counts", {}).get("neutral", 0)) for record in records)
    aggressive = sum(int(record.get("type_counts", {}).get("aggressive", 0)) for record in records)
    return {
        "diagnostic_records": len(records),
        "ranks": sorted(latest_by_rank),
        "all_three_labels_observed": calm > 0 and neutral > 0 and aggressive > 0,
        "nonconstant_action_ranks": sum(
            int(record.get("nonconstant_action_query_count", 0) > 0)
            for record in latest_by_rank.values()
        ),
        "reconciliation_failures": sum(
            int(record.get("reconciliation_failures", 0))
            for record in latest_by_rank.values()
        ),
        "unknown_type_count": sum(
            sum(int(value) for value in record.get("unknown_type_counts", {}).values())
            for record in latest_by_rank.values()
        ),
        "residual_nonzero_ranks": sum(
            int(float(record.get("phase_out_weight_norm", 0.0)) > 0.0)
            for record in latest_by_rank.values()
        ),
    }


def execute(method: str, hashes: dict[str, str]) -> dict[str, object]:
    directory = OUT / method
    started = time.monotonic()
    try:
        if not all(digest(ROOT / path) == expected for path, expected in hashes.items()):
            raise RuntimeError("Registered B24 smoke input/code drift")
        with (directory / "run.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--child", method],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, SUMO_HOME="/usr/share/sumo"),
            )
            save(directory / "status.json", {"status": "RUNNING", "pid": process.pid})
            code = process.wait(timeout=1800)
        runtime = json.loads((directory / "runtime.json").read_text())
        log_text = (directory / "run.log").read_text(errors="replace")
        common = runtime.get("common_evaluation", {})
        native = runtime.get("native_evaluation", {})
        values = [common.get("queue"), common.get("delay"), native.get("travel_time"), native.get("throughput")]
        mechanism = parse_mechanism(log_text) if method == "pbr_ppo" else {}
        checks = {
            "exit_ok": code == 0,
            "phase_shape": runtime.get("action_counts") == [4] * 16,
            "duration": runtime.get("world_steps") == 2400,
            "real_updates": runtime.get("optimizer_steps", 0) > 0 and runtime.get("parameter_changed", False),
            "finite_metrics": all(isinstance(value, (int, float)) and math.isfinite(value) for value in values),
            "zero_collisions": runtime.get("collisions_total") == 0,
            "fixed_signal_only_log": (
                "only_signal_control=True" in log_text
                and "disable_route_guidance=True" in log_text
            ),
            "no_harmful_log": not any(token in log_text.lower() for token in HARMFUL),
            "inputs_unchanged": all(digest(ROOT / path) == expected for path, expected in hashes.items()),
        }
        if method == "ppo":
            checks["baseline_isolated"] = MARKER not in log_text
        else:
            checks.update({
                "all_16_ranks_diagnosed": mechanism.get("ranks") == list(range(16)),
                "all_three_labels_observed": mechanism.get("all_three_labels_observed") is True,
                "action_nonconstant_at_12_intersections": int(mechanism.get("nonconstant_action_ranks", 0)) >= 12,
                "counts_reconciled": mechanism.get("reconciliation_failures") == 0,
                "no_unknown_types": mechanism.get("unknown_type_count") == 0,
                "residual_updated_at_all_intersections": mechanism.get("residual_nonzero_ranks") == 16,
            })
        result = {
            "method": method,
            "passed": all(checks.values()),
            "checks": checks,
            "mechanism": mechanism,
            "teleports_descriptive": runtime.get("teleports_total"),
            "runtime": runtime,
            "seconds": time.monotonic() - started,
        }
        save(directory / "decision.json", result)
        save(directory / "status.json", {"status": "COMPLETED", "passed": result["passed"]})
        return result
    except Exception as error:
        failure = {"method": method, "passed": False, "error": repr(error)}
        save(directory / "decision.json", failure)
        save(directory / "status.json", {"status": "FAILED", "error": repr(error)})
        return failure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=METHODS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return
    import fcntl
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with (OUT.parent / "smoke_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = prepare()
        results = [execute(method, hashes) for method in METHODS]
        decision = {
            "passed": all(result.get("passed", False) for result in results),
            "methods": results,
            "effectiveness_ranking_authorized": False,
            "screen_authorized": all(result.get("passed", False) for result in results),
        }
        save(OUT / "decision.json", decision)
        print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
