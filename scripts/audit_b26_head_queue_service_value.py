"""Exploratory zero-simulation audit of head-of-queue behavior service value."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from scripts.audit_b25_phase_vtype_action_value import (
    ROOT,
    SOURCE,
    PHASE_AUDIT,
    TRAIN_SEEDS,
    EVALUATION_SEEDS,
    TYPE_LABELS,
    digest,
    read_json,
    fit_ridge,
    state_at_decision,
    route_types,
    phase_lanes,
)


OUT = ROOT / "outputs/behavior_signal_summary/b26_head_queue_service_value/audit_v1"
PROTOCOL = ROOT / "experiments/b26-head-queue-service-value-audit/protocol_v1.md"
WINDOW_METERS = 80.0
MAX_SPEED = 2.0
DEPTH_PER_LANE = 3
PROFILES = {
    "behavior_calm": {"accel": 1.8, "tau": 1.4},
    "behavior_neutral": {"accel": 2.4, "tau": 1.0},
    "behavior_aggressive": {"accel": 3.0, "tau": 0.8},
}
NEUTRAL_SERVICE = np.sqrt(2.4 / 2.4) / 1.0


def lane_lengths(net: ET.Element) -> dict[str, float]:
    values = {
        str(lane.get("id")): float(lane.get("length"))
        for lane in net.findall(".//lane")
        if lane.get("id") and lane.get("length")
    }
    if not values:
        raise ValueError("network has no lane lengths")
    return values


def head_queue_features(
    record: dict,
    action: int,
    state: dict,
    net: ET.Element,
    phase_map: dict[str, dict[str, str]],
    types: dict[str, str],
) -> tuple[list[float], dict[str, int | float]]:
    target = str(record["target"])
    lanes = phase_lanes(net, target, phase_map[target][str(action)])
    lengths = lane_lengths(net)
    phase_ids = {
        vehicle_id for vehicle_id, vehicle in state["vehicles"].items()
        if vehicle["lane"] in lanes
    }
    expected = int(record["phase_traffic"][action]["count"])
    if len(phase_ids) != expected:
        raise ValueError(f"phase membership mismatch {target}/{action}: {len(phase_ids)} != {expected}")

    selected: list[str] = []
    leaders: list[str] = []
    for lane in sorted(lanes):
        if lane not in lengths:
            raise ValueError(f"lane length missing for {lane}")
        eligible = []
        for vehicle_id in phase_ids:
            vehicle = state["vehicles"][vehicle_id]
            if vehicle["lane"] != lane:
                continue
            distance = lengths[lane] - float(vehicle["position"])
            speed = float(vehicle["speed"])
            if -1e-6 <= distance <= WINDOW_METERS and speed <= MAX_SPEED:
                eligible.append((distance, vehicle_id))
        eligible.sort()
        lane_selected = [vehicle_id for _, vehicle_id in eligible[:DEPTH_PER_LANE]]
        if lane_selected:
            leaders.append(lane_selected[0])
            selected.extend(lane_selected)

    for vehicle_id in selected:
        if vehicle_id not in types or types[vehicle_id] not in TYPE_LABELS:
            raise ValueError(f"known vType missing for selected vehicle {vehicle_id}")
    leader_counts = {label: sum(types[vehicle_id] == label for vehicle_id in leaders) for label in TYPE_LABELS}
    selected_counts = {label: sum(types[vehicle_id] == label for vehicle_id in selected) for label in TYPE_LABELS}
    if not selected:
        features = [0.0] * 6
        mean_service = 0.0
    else:
        leader_denominator = len(leaders)
        selected_denominator = len(selected)
        services = [
            np.sqrt(PROFILES[types[vehicle_id]]["accel"] / 2.4) / PROFILES[types[vehicle_id]]["tau"]
            for vehicle_id in selected
        ]
        mean_service = float(np.mean(services) / NEUTRAL_SERVICE)
        features = [
            leader_counts["behavior_calm"] / leader_denominator,
            leader_counts["behavior_neutral"] / leader_denominator,
            leader_counts["behavior_aggressive"] / leader_denominator,
            selected_counts["behavior_calm"] / selected_denominator,
            selected_counts["behavior_aggressive"] / selected_denominator,
            mean_service,
        ]
    if len(features) != 6 or not np.all(np.isfinite(features)):
        raise ValueError("invalid head-queue behavior features")
    summary: dict[str, int | float] = {
        "phase_vehicle_count": expected,
        "selected_count": len(selected),
        "leader_count": len(leaders),
        "selected_calm": selected_counts["behavior_calm"],
        "selected_neutral": selected_counts["behavior_neutral"],
        "selected_aggressive": selected_counts["behavior_aggressive"],
        "mean_service_index": mean_service,
    }
    return features, summary


def action_design(record: dict, action: int, behavior: list[float] | None) -> list[float]:
    traffic = [
        float(phase[key])
        for phase in record["phase_traffic"]
        for key in ("queue", "count", "mean_speed", "downstream_count")
    ]
    current = [float(record["current_phase"] == phase) for phase in range(4)]
    history = record["history"]
    availability = [float(history[key]) for key in ("available_fraction", "sample_count", "span")]
    slots = behavior if behavior is not None else [0.0] * 6
    state = [1.0, *traffic, *current, *availability, *slots]
    if len(state) != 30 or not np.all(np.isfinite(state)):
        raise ValueError("invalid B26 state block")
    return [value if candidate == action else 0.0 for candidate in range(4) for value in state]


def main() -> None:
    if OUT.exists():
        raise FileExistsError("B26 audit output already exists; held-out reuse is forbidden")
    hashes: dict[str, str] = {
        str(PROTOCOL.relative_to(ROOT)): digest(PROTOCOL),
        str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
    }
    phase_report = read_json(PHASE_AUDIT, hashes)
    if not phase_report["passed"]:
        raise RuntimeError("phase membership source audit did not pass")
    phase_map = phase_report["training_cross_seed_phase_maps"]
    dataset: list[dict] = []
    service_rows: list[dict] = []

    for seed in (*TRAIN_SEEDS, *EVALUATION_SEEDS):
        directory = SOURCE / str(seed)
        report = read_json(directory / "decision.json", hashes)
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
            at_300p5 = next(
                (json.loads(line) for line in stream if float(json.loads(line)["state"]["time"]) == 300.5),
                None,
            )
        if at_300p5 is None:
            raise ValueError(f"missing baseline action at seed {seed}")

        for rank in (0, 5, 10, 15):
            record = records[str(rank)]["record"]
            baseline = int(at_300p5["requested"][rank])
            for offset in range(4):
                action = (baseline + offset) % 4
                mode = "capture" if offset == 0 else f"rank{rank}_{offset}"
                behavior, summary = head_queue_features(record, action, state, net, phase_map, types)
                service_rows.append({"seed": seed, "rank": rank, "action": action, **summary})
                dataset.append({
                    "seed": seed,
                    "rank": rank,
                    "action": action,
                    "record": record,
                    "behavior": behavior,
                    "y": report["costs"][mode]["queue_mean"] - report["costs"]["capture"]["queue_mean"],
                })

    if len(dataset) != 96 or len(service_rows) != 96:
        raise RuntimeError("B26 dataset does not contain 96 action outcomes")
    train = np.array([row["seed"] in TRAIN_SEEDS for row in dataset])
    target = np.array([row["y"] for row in dataset], dtype=float)
    predictions: dict[str, np.ndarray] = {}
    models: dict[str, dict] = {}
    for name, use_behavior in (("traffic", False), ("head_queue_service", True)):
        x = np.asarray([
            action_design(row["record"], row["action"], row["behavior"] if use_behavior else None)
            for row in dataset
        ])
        scale, weights = fit_ridge(x[train], target[train])
        predictions[name] = x / scale @ weights
        models[name] = {
            "heldout_mae": float(np.mean(np.abs(predictions[name][~train] - target[~train]))),
            "training_matrix_rank": int(np.linalg.matrix_rank(x[train] / scale)),
        }

    seed_results = []
    choices = []
    for seed in EVALUATION_SEEDS:
        seed_mask = np.array([row["seed"] == seed for row in dataset])
        effects = np.abs(target[seed_mask])
        effect_scale = float(effects[effects > 0].mean()) if np.any(effects > 0) else 0.0
        regrets = {name: [] for name in predictions}
        for rank in (0, 5, 10, 15):
            indices = sorted(
                [i for i, row in enumerate(dataset) if row["seed"] == seed and row["rank"] == rank],
                key=lambda i: dataset[i]["action"],
            )
            for name in predictions:
                best = min(indices, key=lambda i: predictions[name][i])
                regret = float(target[best] - min(target[i] for i in indices))
                regrets[name].append(regret)
                choices.append({"seed": seed, "rank": rank, "model": name, "action": dataset[best]["action"], "regret": regret})
        traffic_regret = float(np.mean(regrets["traffic"]))
        candidate_regret = float(np.mean(regrets["head_queue_service"]))
        seed_results.append({
            "seed": seed,
            "traffic_regret": traffic_regret,
            "candidate_regret": candidate_regret,
            "candidate_better": candidate_regret < traffic_regret,
            "effect_scale": effect_scale,
            "degradation_gate": effect_scale > 0 and candidate_regret - traffic_regret <= 0.05 * effect_scale,
        })

    traffic_mae = models["traffic"]["heldout_mae"]
    candidate_mae = models["head_queue_service"]["heldout_mae"]
    mae_gain = (traffic_mae - candidate_mae) / traffic_mae
    checks = {
        "rows_96": len(dataset) == 96,
        "all_service_rows_valid": all(
            row["selected_count"] <= row["phase_vehicle_count"]
            and row["selected_count"] == row["selected_calm"] + row["selected_neutral"] + row["selected_aggressive"]
            for row in service_rows
        ),
        "behavior_service_observed": any(row["selected_count"] > 0 for row in service_rows),
        "finite_predictions": all(np.all(np.isfinite(value)) for value in predictions.values()),
        "mae_gain_at_least_2pct": mae_gain >= 0.02,
        "regret_better_2_of_3": sum(row["candidate_better"] for row in seed_results) >= 2,
        "no_large_regret_degradation": all(row["degradation_gate"] for row in seed_results),
    }
    passed = all(checks.values())
    result = {
        "status": "COMPLETED",
        "passed": passed,
        "interpretation_scope": "EXPLORATORY_REUSED_EVALUATION_SEEDS",
        "new_simulations": 0,
        "policy_updates": 0,
        "mae_relative_improvement": mae_gain,
        "models": models,
        "seeds": seed_results,
        "checks": checks,
        "decision": "AUTHORIZE_FRESH_ACTION_VALUE_VALIDATION_ONLY" if passed else "STOP_HEAD_QUEUE_SERVICE_VALUE_BRANCH",
    }
    OUT.mkdir(parents=True)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (OUT / "action_choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    with (OUT / "service_feature_audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(service_rows[0]))
        writer.writeheader()
        writer.writerows(service_rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
