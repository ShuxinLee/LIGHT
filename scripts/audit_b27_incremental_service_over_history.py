"""Final touched-seed audit of head-queue service value above observed history."""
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
    digest,
    read_json,
    fit_ridge,
    state_at_decision,
    route_types,
)
from scripts.audit_b26_head_queue_service_value import head_queue_features


OUT = ROOT / "outputs/behavior_signal_summary/b27_incremental_service_over_history/audit_v1"
PROTOCOL = ROOT / "experiments/b27-incremental-service-over-history-audit/protocol_v1.md"


def action_design(record: dict, action: int, service: list[float] | None) -> list[float]:
    if action not in range(4) or len(record["phase_traffic"]) != 4:
        raise ValueError("unsupported action schema")
    traffic = [
        float(phase[key])
        for phase in record["phase_traffic"]
        for key in ("queue", "count", "mean_speed", "downstream_count")
    ]
    current = [float(record["current_phase"] == phase) for phase in range(4)]
    history = record["history"]
    observed_history = [
        float(history[key])
        for key in (
            "available_fraction",
            "sample_count",
            "span",
            "accel_mean",
            "accel_std",
            "deceleration_share",
        )
    ]
    slots = service if service is not None else [0.0] * 6
    state = [1.0, *traffic, *current, *observed_history, *slots]
    if len(state) != 33 or not np.all(np.isfinite(state)):
        raise ValueError("invalid B27 state block")
    return [value if candidate == action else 0.0 for candidate in range(4) for value in state]


def main() -> None:
    if OUT.exists():
        raise FileExistsError("B27 output exists; touched evaluation reuse is forbidden")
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
        at_300p5 = None
        with (directory / "capture.jsonl").open() as stream:
            for line in stream:
                item = json.loads(line)
                if float(item["state"]["time"]) == 300.5:
                    at_300p5 = item
                    break
        if at_300p5 is None:
            raise ValueError(f"missing baseline action at seed {seed}")

        for rank in (0, 5, 10, 15):
            record = records[str(rank)]["record"]
            baseline = int(at_300p5["requested"][rank])
            for offset in range(4):
                action = (baseline + offset) % 4
                mode = "capture" if offset == 0 else f"rank{rank}_{offset}"
                service, summary = head_queue_features(record, action, state, net, phase_map, types)
                service_rows.append({"seed": seed, "rank": rank, "action": action, **summary})
                dataset.append({
                    "seed": seed,
                    "rank": rank,
                    "action": action,
                    "baseline_action": baseline,
                    "split": "train" if seed in TRAIN_SEEDS else "evaluation_touched_final_use",
                    "mode": mode,
                    "record": record,
                    "service": service,
                    "y": report["costs"][mode]["queue_mean"] - report["costs"]["capture"]["queue_mean"],
                })

    if len(dataset) != 96 or len(service_rows) != 96:
        raise RuntimeError("B27 dataset does not contain 96 action outcomes")
    train = np.array([row["seed"] in TRAIN_SEEDS for row in dataset])
    target = np.array([row["y"] for row in dataset], dtype=float)
    predictions: dict[str, np.ndarray] = {}
    models: dict[str, dict] = {}
    for name, use_service in (("history_control", False), ("history_plus_service", True)):
        x = np.asarray([
            action_design(row["record"], row["action"], row["service"] if use_service else None)
            for row in dataset
        ])
        scale, weights = fit_ridge(x[train], target[train])
        predictions[name] = x / scale @ weights
        z = x[train] / scale
        models[name] = {
            "heldout_mae": float(np.mean(np.abs(predictions[name][~train] - target[~train]))),
            "training_matrix_rank": int(np.linalg.matrix_rank(z)),
            "regularized_system_condition": float(np.linalg.cond(z.T @ z + np.eye(z.shape[1]))),
        }

    seed_results: list[dict] = []
    choices: list[dict] = []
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
                choices.append({
                    "seed": seed,
                    "rank": rank,
                    "model": name,
                    "selected_action": dataset[best]["action"],
                    "regret": regret,
                    "paired_queue_change": float(target[best]),
                })
        control_regret = float(np.mean(regrets["history_control"]))
        candidate_regret = float(np.mean(regrets["history_plus_service"]))
        seed_results.append({
            "seed": seed,
            "history_control_regret": control_regret,
            "history_plus_service_regret": candidate_regret,
            "candidate_better": candidate_regret < control_regret,
            "effect_scale": effect_scale,
            "degradation_gate": effect_scale > 0 and candidate_regret - control_regret <= 0.05 * effect_scale,
        })

    control_mae = models["history_control"]["heldout_mae"]
    candidate_mae = models["history_plus_service"]["heldout_mae"]
    mae_gain = (control_mae - candidate_mae) / control_mae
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
        "interpretation_scope": "EXPLORATORY_FINAL_REUSE_OF_TOUCHED_EVALUATION_SEEDS",
        "evaluation_seeds_retired_after_this_audit": True,
        "new_simulations": 0,
        "policy_updates": 0,
        "rows": len(dataset),
        "mae_relative_improvement": mae_gain,
        "models": models,
        "seeds": seed_results,
        "checks": checks,
        "decision": "AUTHORIZE_FRESH_ACTION_VALUE_VALIDATION_ONLY" if passed else "RETIRE_H20_FEATURE_PROPOSAL_DATASET_AND_PIVOT",
    }
    OUT.mkdir(parents=True)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (OUT / "action_choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    with (OUT / "predictions.csv").open("w", newline="") as stream:
        fields = ["seed", "rank", "action", "baseline_action", "split", "mode", "y", *predictions]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(dataset):
            writer.writerow({
                **{key: row[key] for key in fields[:7]},
                **{name: float(value[index]) for name, value in predictions.items()},
            })
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
