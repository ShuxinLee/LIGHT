#!/usr/bin/env python3
"""Read-only B28 compatibility audit for the frozen B22 PPO checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import xml.etree.ElementTree as ET

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.ppo import PPOActor, PPOCritic


SEEDS: Tuple[int, ...] = (1121, 1122, 1123)
EXPECTED_AGENTS = 16
EXPECTED_INPUT_DIM = 16
EXPECTED_ACTION_DIM = 4
EXPECTED_EPISODE = 200
NETWORK_PATH = Path("data/raw_data/changsha4x4/changsha4x4.net.xml")
ROUTE_PATH = Path(
    "data/sumo/changsha4x4/heterogeneity_scenarios/"
    "spatially_heterogeneous.rou.xml"
)
REGISTRATION_PATH = Path(
    "outputs/behavior_signal_summary/b22_baselines/shared_confirmation_v1/registration.json"
)
STATUS_PATH = Path(
    "outputs/behavior_signal_summary/b22_baselines/shared_confirmation_v1/run_status.csv"
)
DECISION_PATH = Path(
    "outputs/behavior_signal_summary/b22_baselines/shared_confirmation_v1/decision.json"
)
ROUTE_AUDIT_PATH = Path(
    "data/sumo/changsha4x4/heterogeneity_scenarios/"
    "spatially_heterogeneous_route_equivalence_audit.md"
)
PROTOCOL_PATH = Path(
    "experiments/b28-network-coordinated-behavior-prior/protocol_v1.md"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_check(
    checks: List[Dict[str, Any]], name: str, passed: bool, detail: Any
) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def actor_schema(state: Dict[str, torch.Tensor]) -> Dict[str, List[int]]:
    return {key: list(value.shape) for key, value in state.items()}


def expected_actor_schema() -> Dict[str, List[int]]:
    return {
        "fc1.weight": [128, EXPECTED_INPUT_DIM],
        "fc1.bias": [128],
        "fc2.weight": [128, 128],
        "fc2.bias": [128],
        "out.weight": [EXPECTED_ACTION_DIM, 128],
        "out.bias": [EXPECTED_ACTION_DIM],
    }


def expected_critic_schema() -> Dict[str, List[int]]:
    return {
        "fc1.weight": [128, EXPECTED_INPUT_DIM],
        "fc1.bias": [128],
        "fc2.weight": [128, 128],
        "fc2.bias": [128],
        "out.weight": [1, 128],
        "out.bias": [1],
    }


def network_phase_summary(path: Path) -> List[Dict[str, Any]]:
    root = ET.parse(path).getroot()
    result: List[Dict[str, Any]] = []
    for logic in root.findall("tlLogic"):
        phases = [phase.attrib for phase in logic.findall("phase")]
        green = [
            phase
            for phase in phases
            if "y" not in phase.get("state", "").lower()
            and any(char in phase.get("state", "") for char in "gG")
        ]
        result.append(
            {
                "intersection_id": logic.get("id"),
                "program_id": logic.get("programID"),
                "phase_count": len(phases),
                "controllable_green_phase_count": len(green),
                "green_states": [phase["state"] for phase in green],
            }
        )
    return result


def checkpoint_dir(root: Path, seed: int) -> Path:
    return (
        root
        / "data/output_data/tsc"
        / f"sumo_b22_confirm_ppo_s{seed}"
        / f"b22_confirm_ppo_s{seed}"
        / f"seed{seed}"
        / "model"
    )


def inspect_checkpoints(root: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    expected_actor = expected_actor_schema()
    expected_critic = expected_critic_schema()
    for seed in SEEDS:
        model_dir = checkpoint_dir(root, seed)
        files = sorted(
            model_dir.glob(f"{EXPECTED_EPISODE}_*.pt"),
            key=lambda path: int(path.stem.split("_")[1]),
        )
        found_agents = [int(path.stem.split("_")[1]) for path in files]
        if found_agents != list(range(EXPECTED_AGENTS)):
            errors.append(
                f"seed {seed}: expected agents 0..15, found {found_agents}"
            )
        for path in files:
            agent = int(path.stem.split("_")[1])
            try:
                saved = torch.load(path, map_location="cpu", weights_only=True)
                actor = saved["actor"]
                critic = saved["critic"]
                actor_shape = actor_schema(actor)
                critic_shape = actor_schema(critic)
                actor_model = PPOActor(EXPECTED_INPUT_DIM, EXPECTED_ACTION_DIM)
                critic_model = PPOCritic(EXPECTED_INPUT_DIM)
                actor_model.load_state_dict(actor, strict=True)
                critic_model.load_state_dict(critic, strict=True)
                schema_ok = (
                    actor_shape == expected_actor
                    and critic_shape == expected_critic
                    and saved.get("phase") is True
                    and saved.get("one_hot") is True
                )
                if not schema_ok:
                    errors.append(f"seed {seed} agent {agent}: schema mismatch")
                records.append(
                    {
                        "seed": seed,
                        "agent": agent,
                        "path": path.relative_to(root).as_posix(),
                        "sha256": sha256(path),
                        "bytes": path.stat().st_size,
                        "actor_schema": actor_shape,
                        "critic_schema": critic_shape,
                        "phase": saved.get("phase"),
                        "one_hot": saved.get("one_hot"),
                        "strict_load_ok": True,
                        "schema_ok": schema_ok,
                    }
                )
            except Exception as exc:  # pragma: no cover - retained in audit output
                errors.append(f"seed {seed} agent {agent}: {type(exc).__name__}: {exc}")
    return records, errors


def critical_registered_paths() -> Iterable[Path]:
    yield Path("agent/ppo.py")
    yield Path("world/world_sumo.py")
    yield Path("trainer/tsc_trainer.py")
    yield Path("common/read_only_metrics.py")
    yield NETWORK_PATH
    yield ROUTE_PATH
    for seed in SEEDS:
        yield Path(f"configs/tsc/b22_confirm_ppo_s{seed}.yml")
        yield Path(f"configs/sim/b22_confirm_ppo_s{seed}.cfg")
        yield Path(
            "outputs/behavior_signal_summary/b22_baselines/shared_confirmation_v1/"
            f"b22_confirm_ppo_s{seed}/runtime.sumocfg"
        )


def run_audit(root: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    registration = json.loads((root / REGISTRATION_PATH).read_text(encoding="utf-8"))
    decision = json.loads((root / DECISION_PATH).read_text(encoding="utf-8"))

    hash_records: List[Dict[str, Any]] = []
    for relative in critical_registered_paths():
        path = root / relative
        current = sha256(path) if path.exists() else None
        registered = registration["hashes"].get(relative.as_posix())
        hash_records.append(
            {
                "path": relative.as_posix(),
                "registered_sha256": registered,
                "current_sha256": current,
                "match": current == registered,
            }
        )
    add_check(
        checks,
        "critical_registered_hashes_match",
        all(record["match"] for record in hash_records),
        f"{sum(record['match'] for record in hash_records)}/{len(hash_records)}",
    )

    config_details: List[Dict[str, Any]] = []
    for seed in SEEDS:
        tsc_path = root / f"configs/tsc/b22_confirm_ppo_s{seed}.yml"
        sim_path = root / f"configs/sim/b22_confirm_ppo_s{seed}.cfg"
        tsc = yaml.safe_load(tsc_path.read_text(encoding="utf-8"))
        sim = json.loads(sim_path.read_text(encoding="utf-8"))
        world = tsc["world"]
        trainer = tsc["trainer"]
        model = tsc["model"]
        invariant_ok = all(
            [
                world.get("only_signal_control") is True,
                world.get("disable_route_guidance") is True,
                world.get("disable_reroute") is True,
                world.get("disable_dynamic_assignment") is True,
                world.get("behavior_reward", {}).get("enabled") is False,
                world.get("behavior_state", {}).get("enabled") is False,
                model.get("behavior_gate") is False,
                model.get("behavior_graph") is False,
                model.get("behavior_confidence") is False,
                trainer.get("episodes") == EXPECTED_EPISODE,
                sim.get("roadnetFile") == NETWORK_PATH.relative_to("data").as_posix(),
                sim.get("flowFile") == ROUTE_PATH.relative_to("data").as_posix(),
                float(sim.get("demand_scale", sim.get("scale", -1))) == 1.0,
            ]
        )
        config_details.append(
            {
                "seed": seed,
                "invariants_ok": invariant_ok,
                "only_signal_control": world.get("only_signal_control"),
                "disable_route_guidance": world.get("disable_route_guidance"),
                "disable_reroute": world.get("disable_reroute"),
                "disable_dynamic_assignment": world.get("disable_dynamic_assignment"),
                "behavior_reward_enabled": world.get("behavior_reward", {}).get("enabled"),
                "episodes": trainer.get("episodes"),
                "steps": trainer.get("steps"),
                "test_steps": trainer.get("test_steps"),
                "roadnet_file": sim.get("roadnetFile"),
                "route_file": sim.get("flowFile"),
                "demand_scale": sim.get("demand_scale", sim.get("scale")),
            }
        )
    add_check(
        checks,
        "frozen_signal_control_invariants",
        all(item["invariants_ok"] for item in config_details),
        config_details,
    )

    phase_summary = network_phase_summary(root / NETWORK_PATH)
    phase_ok = (
        len(phase_summary) == EXPECTED_AGENTS
        and all(
            item["controllable_green_phase_count"] == EXPECTED_ACTION_DIM
            for item in phase_summary
        )
    )
    add_check(
        checks,
        "network_action_shape",
        phase_ok,
        {
            "signalized_intersections": len(phase_summary),
            "green_phase_counts": [
                item["controllable_green_phase_count"] for item in phase_summary
            ],
        },
    )

    route_audit_text = (root / ROUTE_AUDIT_PATH).read_text(encoding="utf-8")
    route_audit_ok = "Decision: `PASS`" in route_audit_text
    add_check(
        checks,
        "route_equivalence_audit_passed",
        route_audit_ok,
        ROUTE_AUDIT_PATH.as_posix(),
    )

    with (root / STATUS_PATH).open("r", encoding="utf-8-sig", newline="") as handle:
        status_rows = list(csv.DictReader(handle))
    ppo_status = [row for row in status_rows if row.get("method") == "ppo"]
    status_ok = (
        len(ppo_status) == len(SEEDS)
        and {int(row["seed"]) for row in ppo_status} == set(SEEDS)
        and all(row.get("status") == "COMPLETED" for row in ppo_status)
        and all(int(row.get("episodes", 0)) == EXPECTED_EPISODE for row in ppo_status)
    )
    add_check(checks, "b22_ppo_runs_complete", status_ok, ppo_status)

    ppo_decisions = [item for item in decision["results"] if item["method"] == "ppo"]
    engineering_ok = (
        len(ppo_decisions) == len(SEEDS)
        and all(item["passed_engineering"] for item in ppo_decisions)
    )
    historical_safety_warning = [
        {
            "seed": item["seed"],
            "safety_eligible": item["safety_eligible"],
            "final_test_teleports": item["final_test_teleports"],
        }
        for item in ppo_decisions
        if not item["safety_eligible"]
    ]
    add_check(checks, "b22_engineering_checks_passed", engineering_ok, ppo_decisions)

    checkpoints, checkpoint_errors = inspect_checkpoints(root)
    checkpoint_ok = (
        len(checkpoints) == len(SEEDS) * EXPECTED_AGENTS
        and not checkpoint_errors
        and all(item["schema_ok"] and item["strict_load_ok"] for item in checkpoints)
    )
    add_check(
        checks,
        "checkpoint_count_schema_and_strict_load",
        checkpoint_ok,
        {
            "count": len(checkpoints),
            "expected": len(SEEDS) * EXPECTED_AGENTS,
            "errors": checkpoint_errors,
        },
    )

    passed = all(check["passed"] for check in checks)
    return {
        "audit": "B28_B22_PPO_CHECKPOINT_AND_S4_STATIC_COMPATIBILITY_V1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "PASS_B28_STATIC_COMPATIBILITY" if passed else "FAIL_B28_STATIC_COMPATIBILITY",
        "passed": passed,
        "simulation_started": False,
        "protocol": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": sha256(root / PROTOCOL_PATH),
        "source_registration": REGISTRATION_PATH.as_posix(),
        "checks": checks,
        "hashes": hash_records,
        "network_phase_summary": phase_summary,
        "checkpoints": checkpoints,
        "historical_safety_warning": historical_safety_warning,
        "interpretation": (
            "The historical seed-1121 final test had one teleport and was not safety-eligible. "
            "This warning does not remove the frozen checkpoint; B28 must retain the seed and "
            "apply its own paired teleport/collision guardrails."
        ),
    }


def write_outputs(result: Dict[str, Any], output_dir: Path, force: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    decision_path = output_dir / "decision.json"
    hashes_path = output_dir / "source_hashes.json"
    report_path = output_dir / "compatibility_report.md"
    existing = [path for path in (decision_path, hashes_path, report_path) if path.exists()]
    if existing and not force:
        raise FileExistsError(
            "Refusing to overwrite existing audit outputs: "
            + ", ".join(str(path) for path in existing)
        )
    decision_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    hashes_path.write_text(
        json.dumps(
            {
                "protocol_sha256": result["protocol_sha256"],
                "registered_inputs": result["hashes"],
                "checkpoints": [
                    {
                        "seed": item["seed"],
                        "agent": item["agent"],
                        "path": item["path"],
                        "sha256": item["sha256"],
                        "bytes": item["bytes"],
                    }
                    for item in result["checkpoints"]
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    check_lines = [
        f"- {'PASS' if item['passed'] else 'FAIL'}: `{item['name']}`"
        for item in result["checks"]
    ]
    warning = result["historical_safety_warning"]
    report = f"""# B28 static compatibility audit

Decision: `{result['decision']}`

No simulation or policy update was started by this audit.

## Checks

{chr(10).join(check_lines)}

## Frozen compatibility result

- B22 final PPO checkpoints: {len(result['checkpoints'])}/48 present and strictly loadable.
- Checkpoint topology: 16 observation features, two 128-unit hidden layers, 4 phase logits.
- Repaired S4 network: {len(result['network_phase_summary'])} signalized intersections, each with 4 controllable green phases.
- Registered critical input hashes: unchanged.
- Fixed OD/departures/route paths: route-equivalence audit remains PASS.
- Only signal control: enabled; route guidance, rerouting, dynamic assignment and behavior reward remain disabled.

## Historical safety warning

`{json.dumps(warning, ensure_ascii=False)}`

{result['interpretation']}

## Scope

This result establishes static checkpoint/network compatibility only. It does not
establish a control benefit and does not authorize PPO training. Fresh paired B28
counterfactual simulation remains subject to the registered resource gate and its
independent integrity and safety checks.
"""
    report_path.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/behavior_signal_summary/b28_network_coordinated_behavior_prior/"
            "compatibility_v1"
        ),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    result = run_audit(root)
    write_outputs(result, output_dir, args.force)
    print(json.dumps({"decision": result["decision"], "output_dir": str(output_dir)}))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
