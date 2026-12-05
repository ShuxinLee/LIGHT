#!/usr/bin/env python3
"""Run the frozen H23 paired required-green-time action-relevance test."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_b28_network_coordinated_behavior_prior as base  # noqa: E402
from utils.behavior.required_green_time_prior import (  # noqa: E402
    SERVICE_SECONDS,
    fused_action,
    intersection_prior,
)


PROTOCOL = ROOT / "experiments/h23-required-green-time-action-relevance/protocol_v1.md"
NETWORK = ROOT / "data/raw_data/changsha4x4/changsha4x4.net.xml"
ROUTE = ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios/balanced_high_entropy.rou.xml"
COMPATIBILITY = ROOT / "outputs/behavior_signal_summary/b28_network_coordinated_behavior_prior/compatibility_v1/decision.json"
H22_MECHANISM = ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_v1_recovery1/audit/decision.json"
H22_REPLICATION = ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_replication_1403_v1/audit/decision.json"
MODULE = ROOT / "utils/behavior/required_green_time_prior.py"
FORMAL_OUT = ROOT / "outputs/behavior_signal_summary/dbh_h23/required_green_time_action_relevance_v1"
SMOKE_OUT = ROOT / "outputs/behavior_signal_summary/dbh_h23/required_green_time_smoke_v1_recovery1"
CHECKPOINT_SEEDS: Tuple[int, ...] = (1121, 1122, 1123)
FORMAL_SEEDS: Tuple[int, ...] = (1501, 1502, 1503)
DECISION_TIMES: Tuple[int, ...] = (600, 900, 1200, 1500, 1800)
BRANCHES: Tuple[str, ...] = ("baseline", "candidate")
STEP_SECONDS = 0.5
FORMAL_HORIZON_SECONDS = 120.0
SMOKE_HORIZON_SECONDS = 20.0


def alias(checkpoint_seed: int, simulator_seed: int) -> str:
    prefix = "h23r1" if simulator_seed == 1499 else "h23"
    return f"{prefix}_ppo_ck{checkpoint_seed}_s{simulator_seed}"


def run_name(checkpoint_seed: int, simulator_seed: int, decision_time: int, branch: str, smoke: bool = False) -> str:
    prefix = "h23_smoke" if smoke else "h23"
    return f"{prefix}_ck{checkpoint_seed}_s{simulator_seed}_t{decision_time:04d}_{branch}"


def choose_actions(logits: Sequence[float], prior: Sequence[float]) -> Tuple[int, int, List[float]]:
    return fused_action(logits, prior)


def specs_for(smoke: bool) -> List[Dict[str, Any]]:
    matrix = [(1121, 1499, 600)] if smoke else [
        (checkpoint_seed, simulator_seed, decision_time)
        for checkpoint_seed, simulator_seed in zip(CHECKPOINT_SEEDS, FORMAL_SEEDS)
        for decision_time in DECISION_TIMES
    ]
    output = SMOKE_OUT if smoke else FORMAL_OUT
    specs: List[Dict[str, Any]] = []
    for checkpoint_seed, simulator_seed, decision_time in matrix:
        for branch in BRANCHES:
            name = run_name(checkpoint_seed, simulator_seed, decision_time, branch, smoke)
            policy = ROOT / "data/output_data/tsc" / f"sumo_{alias(checkpoint_seed, simulator_seed)}" / alias(checkpoint_seed, simulator_seed) / name
            specs.append({
                "run_name": name,
                "checkpoint_seed": checkpoint_seed,
                "simulator_seed": simulator_seed,
                "decision_time": decision_time,
                "branch": branch,
                "status": "PENDING",
                "output_dir": str((output / "runs" / name).relative_to(ROOT).as_posix()),
                "policy_output_dir": str(policy.relative_to(ROOT).as_posix()),
                "log_path": str((output / "logs" / f"{name}.log").relative_to(ROOT).as_posix()),
            })
    return specs


def configure(smoke: bool) -> None:
    base.__file__ = __file__
    base.OUT = SMOKE_OUT if smoke else FORMAL_OUT
    base.PROTOCOL = PROTOCOL
    base.COMPATIBILITY = COMPATIBILITY
    base.NETWORK = NETWORK
    base.ROUTE = ROUTE
    base.CHECKPOINT_SEEDS = (1121,) if smoke else CHECKPOINT_SEEDS
    base.SIMULATOR_SEEDS = (1499,) if smoke else FORMAL_SEEDS
    base.DECISION_TIMES = (600,) if smoke else DECISION_TIMES
    base.BRANCHES = BRANCHES
    base.HORIZON_SECONDS = SMOKE_HORIZON_SECONDS if smoke else FORMAL_HORIZON_SECONDS
    base.EXPECTED_SAMPLES = int(base.HORIZON_SECONDS / STEP_SECONDS)
    base.STEP_SECONDS = STEP_SECONDS
    base.alias = alias
    base.run_name = lambda checkpoint_seed, simulator_seed, decision_time, branch: run_name(
        checkpoint_seed, simulator_seed, decision_time, branch, smoke
    )
    base.frozen_specs = lambda: specs_for(smoke)
    base.choose_actions = choose_actions
    base.intersection_prior = intersection_prior


def _checkpoint_manifest(seed: int) -> str:
    hashes = [base.sha256(base.checkpoint_dir(seed) / f"200_{rank}.pt") for rank in range(base.EXPECTED_AGENTS)]
    return hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()


def prepare(smoke: bool) -> Dict[str, Any]:
    configure(smoke)
    compatibility = json.loads(COMPATIBILITY.read_text(encoding="utf-8"))
    mechanism = json.loads(H22_MECHANISM.read_text(encoding="utf-8"))
    replication = json.loads(H22_REPLICATION.read_text(encoding="utf-8"))
    if not compatibility.get("passed"):
        raise RuntimeError("B22 checkpoint/network compatibility did not pass")
    if not mechanism.get("passed") or not replication.get("passed"):
        raise RuntimeError("H22 mechanism and untouched replication must both pass")
    output = base.OUT
    if output.exists():
        raise FileExistsError(f"preserving existing H23 output: {output}")
    output.mkdir(parents=True)
    (output / "runs").mkdir()
    (output / "logs").mkdir()

    specs = specs_for(smoke)
    expected = 2 if smoke else 30
    if len(specs) != expected or len({item["run_name"] for item in specs}) != expected:
        raise RuntimeError(f"H23 matrix must contain {expected} unique branches")
    fixed_paths = [PROTOCOL, COMPATIBILITY, H22_MECHANISM, H22_REPLICATION, NETWORK, ROUTE, MODULE,
                   ROOT / "agent/ppo.py", ROOT / "trainer/tsc_trainer.py", ROOT / "world/world_sumo.py", Path(__file__)]
    fixed_hashes = {path.relative_to(ROOT).as_posix(): base.sha256(path) for path in fixed_paths}
    checkpoint_manifest: Dict[str, str] = {}
    generated_pairs = sorted({(int(item["checkpoint_seed"]), int(item["simulator_seed"])) for item in specs})
    reference_sim = json.loads((ROOT / "configs/sim/b22_confirm_ppo_s1121.cfg").read_text(encoding="utf-8"))
    for checkpoint_seed, simulator_seed in generated_pairs:
        model_alias = alias(checkpoint_seed, simulator_seed)
        source_config = ROOT / f"configs/tsc/b22_confirm_ppo_s{checkpoint_seed}.yml"
        config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
        config["world"].update(
            seed=simulator_seed,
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
            behavior_data={"enabled": False},
            behavior_state={"enabled": False},
            behavior_reward={"enabled": False},
        )
        config["model"].update(
            name=model_alias,
            train_model=False,
            test_model=True,
            load_model=True,
            behavior_gate=False,
            behavior_graph=False,
            behavior_confidence=False,
            use_behavior_gate=False,
            use_behavior_graph=False,
            use_behavior_confidence=False,
        )
        required_steps = int((max(item["decision_time"] for item in specs if item["simulator_seed"] == simulator_seed) + base.HORIZON_SECONDS) / STEP_SECONDS)
        config["trainer"].update(episodes=200, steps=required_steps, test_steps=required_steps, action_interval=40, test_when_train=False)
        config_path = ROOT / "configs/tsc" / f"{model_alias}.yml"
        sim_path = ROOT / "configs/sim" / f"{model_alias}.cfg"
        if config_path.exists() or sim_path.exists():
            raise FileExistsError(f"preserving generated H23 config for {model_alias}")
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        runtime = output / f"runtime_s{simulator_seed}.sumocfg"
        xml = ET.Element("configuration")
        inputs = ET.SubElement(xml, "input")
        ET.SubElement(inputs, "net-file", value=str(NETWORK.resolve()))
        ET.SubElement(inputs, "route-files", value=str(ROUTE.resolve()))
        random_node = ET.SubElement(xml, "random_number")
        ET.SubElement(random_node, "seed", value=str(simulator_seed))
        timing = ET.SubElement(xml, "time")
        ET.SubElement(timing, "step-length", value=str(STEP_SECONDS))
        processing = ET.SubElement(xml, "processing")
        ET.SubElement(processing, "scale", value="1")
        ET.ElementTree(xml).write(runtime, encoding="utf-8", xml_declaration=True)
        sim = dict(reference_sim)
        sim.update(
            name=model_alias,
            seed=simulator_seed,
            scale=1.0,
            demand_scale=1.0,
            roadnetFile=NETWORK.relative_to(ROOT / "data").as_posix(),
            flowFile=ROUTE.relative_to(ROOT / "data").as_posix(),
            combined_file=str(runtime.resolve()),
        )
        sim_path.write_text(json.dumps(sim, indent=2), encoding="utf-8")
        fixed_hashes[config_path.relative_to(ROOT).as_posix()] = base.sha256(config_path)
        fixed_hashes[sim_path.relative_to(ROOT).as_posix()] = base.sha256(sim_path)
        fixed_hashes[runtime.relative_to(ROOT).as_posix()] = base.sha256(runtime)
        checkpoint_manifest[str(checkpoint_seed)] = _checkpoint_manifest(checkpoint_seed)

    for spec in specs:
        (ROOT / spec["output_dir"]).mkdir()
        spec["checkpoint_files"] = base._copy_checkpoints(spec)

    registration = {
        "experiment": "H23_REQUIRED_GREEN_TIME_SMOKE_V1" if smoke else "H23_REQUIRED_GREEN_TIME_ACTION_RELEVANCE_V1",
        "created_utc": base.utc_now(),
        "protocol": PROTOCOL.relative_to(ROOT).as_posix(),
        "smoke": smoke,
        "compatibility_decision": compatibility["decision"],
        "h22_mechanism_decision": mechanism["decision"],
        "h22_replication_decision": replication["decision"],
        "checkpoint_seeds": sorted({item["checkpoint_seed"] for item in specs}),
        "simulator_seeds": sorted({item["simulator_seed"] for item in specs}),
        "decision_times": sorted({item["decision_time"] for item in specs}),
        "branches": list(BRANCHES),
        "horizon_seconds": base.HORIZON_SECONDS,
        "expected_samples": base.EXPECTED_SAMPLES,
        "service_seconds": SERVICE_SECONDS,
        "fusion": "equal_borda_rank_no_coefficient",
        "max_parallel": 1 if smoke else 3,
        "policy_updates": 0,
        "fixed_hashes": fixed_hashes,
        "checkpoint_manifest_sha256": checkpoint_manifest,
        "runs": specs,
    }
    base.atomic_json(output / "registration.json", registration)
    base.write_status(specs)
    return registration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--child")
    parser.add_argument("--max-parallel", type=int)
    args = parser.parse_args()
    smoke = args.smoke or bool(args.child and args.child.startswith("h23_smoke_"))
    configure(smoke)
    if args.child:
        base.child(args.child)
        return
    if args.prepare:
        print(json.dumps({"prepared": len(prepare(smoke)["runs"]), "output": str(base.OUT)}))
        return
    if args.all:
        if not (base.OUT / "registration.json").exists():
            prepare(smoke)
        maximum = args.max_parallel if args.max_parallel is not None else (1 if smoke else 3)
        print(json.dumps(base.run_all(maximum, args.resume)))
        return
    parser.error("choose --prepare, --all, or --child")


if __name__ == "__main__":
    main()
