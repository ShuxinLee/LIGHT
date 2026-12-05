"""Exploratory zero-simulation audit of B24 phase-vType action information."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_h20_action_value/pilot_v2"
PHASE_AUDIT = ROOT / "outputs/behavior_signal_summary/dbh_h20_action_value/phase_membership_audit_v3.json"
OUT = ROOT / "outputs/behavior_signal_summary/b25_phase_vtype_action_value/audit_v1"
PROTOCOL = ROOT / "experiments/b25-phase-vtype-action-value-audit/protocol_v1.md"
TRAIN_SEEDS = (831, 832, 833)
EVALUATION_SEEDS = (841, 842, 843)
TYPE_LABELS = ("behavior_calm", "behavior_neutral", "behavior_aggressive")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path, hashes: dict[str, str]) -> dict:
    hashes[str(path.relative_to(ROOT))] = digest(path)
    return json.loads(path.read_text())


def fit_ridge(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    z = x / scale
    weights = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ y)
    return scale, weights


def state_at_decision(capture: Path, hashes: dict[str, str]) -> dict:
    hashes[str(capture.relative_to(ROOT))] = digest(capture)
    selected = None
    with capture.open() as stream:
        for line in stream:
            row = json.loads(line)
            time = float(row["state"]["time"])
            if time <= 300.0:
                selected = row["state"]
            else:
                break
    if selected is None or float(selected["time"]) != 300.0:
        raise ValueError(f"missing exact pre-action state in {capture}")
    return selected


def route_types(path: Path, hashes: dict[str, str]) -> dict[str, str]:
    hashes[str(path.relative_to(ROOT))] = digest(path)
    mapping = {
        str(vehicle.get("id")): str(vehicle.get("type"))
        for vehicle in ET.parse(path).getroot().findall("vehicle")
    }
    if not mapping or set(mapping.values()) - set(TYPE_LABELS):
        raise ValueError("route contains missing or unsupported vTypes")
    return mapping


def phase_lanes(net: ET.Element, target: str, phase_state: str) -> set[str]:
    lanes = {
        f"{connection.get('from')}_{connection.get('fromLane')}"
        for connection in net.findall("connection")
        if connection.get("tl") == target
        and phase_state[int(connection.get("linkIndex"))] in "Gg"
    }
    if not lanes:
        raise ValueError(f"empty phase lane set for {target}")
    return lanes


def phase_vtype_features(
    record: dict,
    action: int,
    state: dict,
    net: ET.Element,
    phase_map: dict[str, dict[str, str]],
    types: dict[str, str],
) -> tuple[list[float], dict[str, int]]:
    target = str(record["target"])
    phase_state = phase_map[target][str(action)]
    lanes = phase_lanes(net, target, phase_state)
    ids = sorted(vehicle_id for vehicle_id, vehicle in state["vehicles"].items() if vehicle["lane"] in lanes)
    expected = int(record["phase_traffic"][action]["count"])
    if len(ids) != expected:
        raise ValueError(f"phase membership mismatch {target}/{action}: {len(ids)} != {expected}")
    counts = {label: 0 for label in TYPE_LABELS}
    for vehicle_id in ids:
        if vehicle_id not in types:
            raise ValueError(f"vehicle type missing for {vehicle_id}")
        counts[types[vehicle_id]] += 1
    if sum(counts.values()) != expected:
        raise ValueError(f"vType reconciliation mismatch {target}/{action}")
    features = [min(1.0, counts[label] / 20.0) for label in TYPE_LABELS]
    features.append(float(expected > 0))
    return features, counts


def action_design(record: dict, action: int, behavior: list[float] | None) -> list[float]:
    if action not in range(4) or len(record["phase_traffic"]) != 4:
        raise ValueError("unsupported action schema")
    traffic = [
        float(phase[key])
        for phase in record["phase_traffic"]
        for key in ("queue", "count", "mean_speed", "downstream_count")
    ]
    current = [float(record["current_phase"] == phase) for phase in range(4)]
    history = record["history"]
    availability = [float(history[key]) for key in ("available_fraction", "sample_count", "span")]
    slots = ([*behavior, 0.0, 0.0] if behavior is not None else [0.0] * 6)
    state = [1.0, *traffic, *current, *availability, *slots]
    if len(state) != 30 or not np.all(np.isfinite(state)):
        raise ValueError("invalid B25 state block")
    return [value if candidate == action else 0.0 for candidate in range(4) for value in state]


def main() -> None:
    if OUT.exists():
        raise FileExistsError("B25 audit output already exists; held-out reuse is forbidden")
    hashes: dict[str, str] = {
        str(PROTOCOL.relative_to(ROOT)): digest(PROTOCOL),
        str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
    }
    phase_report = read_json(PHASE_AUDIT, hashes)
    if not phase_report["passed"]:
        raise RuntimeError("phase membership source audit did not pass")
    phase_map = phase_report["training_cross_seed_phase_maps"]

    dataset: list[dict] = []
    reconciliation_rows: list[dict] = []
    for seed in (*TRAIN_SEEDS, *EVALUATION_SEEDS):
        directory = SOURCE / str(seed)
        report = read_json(directory / "decision.json", hashes)
        if not report["passed"]:
            raise RuntimeError(f"source seed {seed} did not pass")
        records = read_json(directory / "capture_pre_action.json", hashes)
        state = state_at_decision(directory / "capture.jsonl", hashes)
        config_path = ROOT / f"configs/sim/changsha4x4_h20_action_value_seed{seed}.cfg"
        config = read_json(config_path, hashes)
        net_path = ROOT / config["dir"] / config["roadnetFile"]
        route_path = ROOT / config["dir"] / config["flowFile"]
        hashes[str(net_path.relative_to(ROOT))] = digest(net_path)
        net = ET.parse(net_path).getroot()
        types = route_types(route_path, hashes)

        with (directory / "capture.jsonl").open() as stream:
            at_300p5 = None
            for line in stream:
                row = json.loads(line)
                if float(row["state"]["time"]) == 300.5:
                    at_300p5 = row
                    break
        if at_300p5 is None:
            raise ValueError(f"missing baseline action at seed {seed}")

        for rank in (0, 5, 10, 15):
            record = records[str(rank)]["record"]
            baseline = int(at_300p5["requested"][rank])
            for offset in range(4):
                action = (baseline + offset) % 4
                mode = "capture" if offset == 0 else f"rank{rank}_{offset}"
                behavior, counts = phase_vtype_features(record, action, state, net, phase_map, types)
                reconciliation_rows.append({
                    "seed": seed,
                    "rank": rank,
                    "target": record["target"],
                    "action": action,
                    "expected_count": record["phase_traffic"][action]["count"],
                    "calm": counts["behavior_calm"],
                    "neutral": counts["behavior_neutral"],
                    "aggressive": counts["behavior_aggressive"],
                })
                dataset.append({
                    "seed": seed,
                    "rank": rank,
                    "action": action,
                    "baseline_action": baseline,
                    "split": "train" if seed in TRAIN_SEEDS else "evaluation_touched",
                    "mode": mode,
                    "record": record,
                    "behavior": behavior,
                    "y": report["costs"][mode]["queue_mean"] - report["costs"]["capture"]["queue_mean"],
                })

    if len(dataset) != 96 or len(reconciliation_rows) != 96:
        raise RuntimeError("B25 dataset does not contain 96 action outcomes")
    train = np.array([row["seed"] in TRAIN_SEEDS for row in dataset])
    target = np.array([row["y"] for row in dataset], dtype=float)
    predictions: dict[str, np.ndarray] = {}
    models: dict[str, dict] = {}
    for name, use_behavior in (("traffic", False), ("phase_vtype", True)):
        x = np.asarray([
            action_design(row["record"], row["action"], row["behavior"] if use_behavior else None)
            for row in dataset
        ], dtype=float)
        scale, weights = fit_ridge(x[train], target[train])
        predictions[name] = x / scale @ weights
        z = x[train] / scale
        models[name] = {
            "heldout_mae": float(np.mean(np.abs(predictions[name][~train] - target[~train]))),
            "training_matrix_rank": int(np.linalg.matrix_rank(z)),
            "regularized_system_condition": float(np.linalg.cond(z.T @ z + np.eye(z.shape[1]))),
        }

    seeds = []
    choices = []
    for seed in EVALUATION_SEEDS:
        selected = np.array([row["seed"] == seed for row in dataset])
        effects = np.abs(target[selected])
        denominator = float(effects[effects > 0].mean()) if np.any(effects > 0) else 0.0
        regrets = {"traffic": [], "phase_vtype": []}
        for rank in (0, 5, 10, 15):
            indices = sorted(
                [index for index, row in enumerate(dataset) if row["seed"] == seed and row["rank"] == rank],
                key=lambda index: dataset[index]["action"],
            )
            for name in regrets:
                best = min(indices, key=lambda index: predictions[name][index])
                regret = float(target[best] - min(target[index] for index in indices))
                regrets[name].append(regret)
                choices.append({
                    "seed": seed,
                    "rank": rank,
                    "model": name,
                    "selected_action": dataset[best]["action"],
                    "regret": regret,
                    "paired_queue_change": float(target[best]),
                })
        traffic_regret = float(np.mean(regrets["traffic"]))
        behavior_regret = float(np.mean(regrets["phase_vtype"]))
        seeds.append({
            "seed": seed,
            "traffic_regret": traffic_regret,
            "phase_vtype_regret": behavior_regret,
            "phase_vtype_better": behavior_regret < traffic_regret,
            "nonzero_effect_scale": denominator,
            "degradation_gate": denominator > 0 and behavior_regret - traffic_regret <= 0.05 * denominator,
        })

    traffic_mae = models["traffic"]["heldout_mae"]
    behavior_mae = models["phase_vtype"]["heldout_mae"]
    mae_gain = (traffic_mae - behavior_mae) / traffic_mae if traffic_mae > 0 else None
    checks = {
        "source_phase_audit": True,
        "rows_96": len(dataset) == 96,
        "all_counts_reconciled": all(
            row["expected_count"] == row["calm"] + row["neutral"] + row["aggressive"]
            for row in reconciliation_rows
        ),
        "finite_predictions": all(np.all(np.isfinite(values)) for values in predictions.values()),
        "mae_gain_at_least_2pct": mae_gain is not None and mae_gain >= 0.02,
        "regret_better_2_of_3": sum(row["phase_vtype_better"] for row in seeds) >= 2,
        "no_large_regret_degradation": all(row["degradation_gate"] for row in seeds),
    }
    passed = all(checks.values())
    result = {
        "status": "COMPLETED",
        "passed": passed,
        "interpretation_scope": "EXPLORATORY_REUSED_EVALUATION_SEEDS",
        "independent_confirmation": False,
        "new_simulations": 0,
        "policy_updates": 0,
        "rows": len(dataset),
        "training_states": 12,
        "evaluation_states": 12,
        "mae_relative_improvement": mae_gain,
        "models": models,
        "seeds": seeds,
        "checks": checks,
        "decision": "AUTHORIZE_FRESH_ACTION_VALUE_VALIDATION_ONLY" if passed else "STOP_PHASE_VTYPE_ACTION_VALUE_BRANCH",
    }
    OUT.mkdir(parents=True)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (OUT / "action_choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    with (OUT / "phase_vtype_reconciliation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reconciliation_rows[0]))
        writer.writeheader()
        writer.writerows(reconciliation_rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

