"""Execute the preregistered H18 common-heldout prediction gate, not PPO training."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/experiments_dbh_redesign_h18/predictive_gate_v1.json"
VARIANTS = ("count", "behavior", "shuffled")
LABELS = ("calm", "neutral", "aggressive")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def object_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to emit an empty result table")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_settings() -> dict[str, Any]:
    settings = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    required = {
        "train_seeds": [401, 402, 403], "heldout_seeds": [411, 412, 413],
        "model_seeds": [501, 502, 503], "simulation_steps": 3600,
        "decision_interval": 10, "intersections": 16, "actions": 4,
        "feature_dim": 11, "count_scale": 20.0, "shuffle_seed": 351,
        "predictor_hidden": 32, "epochs": 4, "batch_size": 64,
        "learning_rate": 0.001, "gradient_norm_cap": 1.0,
        "min_action_support": 16, "min_perturbed_observed_ratio": 0.1,
        "min_mean_mse_gain_pct": 1.0, "min_positive_seed_count": 2,
        "max_seed_degradation_pct": 5.0, "long_control_training_authorized": False,
    }
    for key, value in required.items():
        if settings.get(key) != value:
            raise ValueError(f"registered setting changed: {key}")
    if digest(ROOT / settings["protocol"]) != settings["protocol_sha256"]:
        raise ValueError("registered protocol changed")
    return settings


def frozen_snapshot(settings: dict[str, Any]) -> dict[str, Any]:
    from scripts.run_dbh_h18_smoke import audit
    from common.utils import load_config
    checked = audit("behavior")
    config, _, errors = load_config(str(ROOT / settings["reference_config"]))
    if errors or config["trainer"]["action_interval"] != settings["decision_interval"]:
        raise ValueError("reference action interval mismatch")
    paths = [
        CONFIG, settings["protocol"], settings["sim_config"],
        "scripts/run_dbh_h18_predictive_gate.py", "tests/test_dbh_h18_predictive_gate.py",
        "agent/behavior_queue_dynamics_ppo.py", "utils/behavior/action_queue_provider.py",
        "utils/behavior/phase_vtype_provider.py", "utils/traffic/phase_pressure.py",
        "world/world_sumo.py", "agent/ppo.py", "agent/shared_ppo.py",
        "scripts/run_dbh_h18_smoke.py", "trainer/tsc_trainer.py",
        "experiments/h17-phase-conditioned-behavior-service/frozen_implementation_hashes.json",
    ]
    paths += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "configs/experiments_dbh_redesign_h18").glob("*.yml"))
    return {
        "input_hashes": checked["input_hashes"],
        "implementation_hashes": {path: digest(ROOT / path) for path in paths},
        "settings": settings,
    }


def action_schedule(seed: int, decisions: int, intersections: int, actions: int) -> np.ndarray:
    """Draw the entire behavior-blind policy before reading a vehicle type."""
    return np.random.RandomState(seed).randint(actions, size=(decisions, intersections))


def build_runtime_configs(settings: dict[str, Any], directory: Path, seed: int) -> Path:
    original = json.loads((ROOT / settings["sim_config"]).read_text(encoding="utf-8"))
    # World ignores the JSON seed. An isolated SUMO config explicitly seeds BOTH starts.
    xml = ET.Element("configuration")
    inputs = ET.SubElement(xml, "input")
    for key, tag in (("roadnetFile", "net-file"), ("flowFile", "route-files")):
        ET.SubElement(inputs, tag, value=str((ROOT / original["dir"] / original[key]).resolve()))
    random = ET.SubElement(xml, "random_number")
    ET.SubElement(random, "seed", value=str(seed))
    time = ET.SubElement(xml, "time")
    ET.SubElement(time, "step-length", value="1")
    processing = ET.SubElement(xml, "processing")
    ET.SubElement(processing, "scale", value="1")
    xml_path = directory / "runtime.sumocfg"
    ET.indent(xml)
    ET.ElementTree(xml).write(xml_path, encoding="utf-8", xml_declaration=True)
    copied = deepcopy(original)
    copied.update(seed=seed, name=f"h18_predictive_seed{seed}",
                  combined_file=str(xml_path.resolve()))
    path = directory / "runtime.json"
    write_json(path, copied)
    return path


def collect_trajectory(settings: dict[str, Any], version_dir: Path, seed: int) -> None:
    from common.registry import Registry
    from common.utils import load_config
    from utils.behavior.action_queue_provider import ActionQueueProvider
    from world.world_sumo import World

    directory = version_dir / f"trajectory_{seed}"
    directory.mkdir(exist_ok=False)
    frozen = json.loads((version_dir / "registration.json").read_text(encoding="utf-8"))["snapshot"]
    if frozen_snapshot(settings) != frozen:
        raise ValueError("inputs/implementation changed after registration")
    reference, _, errors = load_config(str(ROOT / settings["reference_config"]))
    if errors:
        raise ValueError(errors)
    Registry.mapping["world_mapping"]["yaml_setting"] = SimpleNamespace(param=reference["world"])
    Registry.mapping["world_mapping"]["setting"] = SimpleNamespace(param={})
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(directory))
    runtime = build_runtime_configs(settings, directory, seed)
    decisions = settings["simulation_steps"] // settings["decision_interval"]
    schedule = action_schedule(seed, decisions, settings["intersections"], settings["actions"])
    world = World(str(runtime), interface="libsumo")
    opened = False
    buffers: dict[str, list[Any]] = {name: [] for name in (
        "behavior", "count", "shuffled", "actions", "targets", "intersection", "time", "next_time",
        "type_counts", "shuffled_type_counts", "phase_perturbation", "actual_phase_after",
    )}
    simulation_events = Counter(teleport_starts=0, collisions=0, departed=0, arrived=0)
    try:
        world.reset()
        opened = True
        effective_seed = int(world.eng.simulation.getOption("seed"))
        effective_scale = float(world.eng.simulation.getOption("scale"))
        if effective_seed != seed or effective_scale != 1.0:
            raise ValueError("effective simulator seed/demand mismatch")
        if not (world.only_signal_control and world.disable_route_guidance
                and world.disable_emv_injection and world.disable_emv_preemption):
            raise ValueError("only-signal-control boundary failed")
        if getattr(world, "ev_enable", False) or getattr(world, "emv_preemption", None) is not None:
            raise ValueError("unexpected vehicle injection or action override")
        if len(world.intersections) != settings["intersections"]:
            raise ValueError("intersection count mismatch")
        profile_path = next(p for p in frozen["input_hashes"] if p.endswith("behavior_vehicle_profiles.json"))
        profiles = json.loads((ROOT / profile_path).read_text(encoding="utf-8"))["profiles"]
        getters = {"accel": "getAccel", "decel": "getDecel", "tau": "getTau", "sigma": "getImperfection",
                   "speedFactor": "getSpeedFactor", "minGap": "getMinGap", "length": "getLength", "maxSpeed": "getMaxSpeed"}
        loaded_profiles = {}
        for label, profile in profiles.items():
            actual = {key: float(getattr(world.eng.vehicletype, getter)(profile["id"])) for key, getter in getters.items()}
            if any(not np.isclose(actual[key], profile[key]) for key in getters):
                raise ValueError(f"loaded vType differs from frozen profile: {label}")
            loaded_profiles[label] = actual
        providers = {mode: [ActionQueueProvider(world, inter, mode=mode,
                       count_scale=settings["count_scale"], mask_seed=settings["shuffle_seed"])
                           for inter in world.intersections] for mode in VARIANTS}
        topology = {str(p.intersection.id): [asdict(t) for t in p.topology] for p in providers["behavior"]}
        if any(len(t) != settings["actions"] for t in topology.values()):
            raise ValueError("phase count mismatch")
        print(json.dumps({"event": "START", "seed": seed, "effective_sumo_seed": effective_seed,
                          "only_signal_control": True, "policy": "uniform_behavior_blind",
                          "type_profile": "SYNTHETIC_CONTROLLED_UPPER_BOUND",
                          "command": world.sumo_cmd}), flush=True)
        for step in range(decisions):
            now = float(world.eng.simulation.getTime())
            if now != step * settings["decision_interval"]:
                raise ValueError("pre-action timestamp mismatch")
            for index, inter in enumerate(world.intersections):
                features = {mode: providers[mode][index].observe(int(inter.current_phase)) for mode in VARIANTS}
                aligned, shuffled = features["behavior"], features["shuffled"]
                for mode in VARIANTS:
                    if not np.array_equal(features[mode][:, :7], aligned[:, :7]):
                        raise ValueError("nonidentical current traffic snapshot")
                    buffers[mode].append(features[mode])
                counts = providers["behavior"][index].last_diagnostics["label_counts"]
                shuffled_counts = providers["shuffled"][index].last_diagnostics["label_counts"]
                if counts != shuffled_counts or providers["count"][index].last_diagnostics["type_reads"] != 0:
                    raise ValueError("permutation multiset/count-only type access failure")
                buffers["type_counts"].append([counts.get(label, 0) for label in LABELS])
                buffers["shuffled_type_counts"].append([shuffled_counts.get(label, 0) for label in LABELS])
                buffers["phase_perturbation"].append(float(np.abs(aligned[:, 7:10] - shuffled[:, 7:10]).sum()))
                buffers["intersection"].append(str(inter.id))
                buffers["time"].append(now)
                buffers["actions"].append(int(schedule[step, index]))
            for _ in range(settings["decision_interval"]):
                world.step(schedule[step].tolist())
                for name, getter in (("teleport_starts", "getStartingTeleportNumber"), ("collisions", "getCollidingVehiclesNumber"),
                                     ("departed", "getDepartedNumber"), ("arrived", "getArrivedNumber")):
                    simulation_events[name] += int(getattr(world.eng.simulation, getter)())
            after = float(world.eng.simulation.getTime())
            if after != now + settings["decision_interval"]:
                raise ValueError("post-action timestamp mismatch")
            for index, inter in enumerate(world.intersections):
                buffers["targets"].append(providers["behavior"][index].queue_target())
                buffers["next_time"].append(after)
                buffers["actual_phase_after"].append(int(inter.current_phase))
                if int(inter.current_phase) != int(schedule[step, index]):
                    raise ValueError("requested phase not realized at next decision")
            if (step + 1) % 60 == 0:
                print(json.dumps({"event": "PROGRESS", "seed": seed, "simulation_time": after,
                                  "transitions": len(buffers["targets"])}), flush=True)
        if frozen_snapshot(settings) != frozen:
            raise ValueError("frozen source changed during collection")
        arrays = {key: np.asarray(value) for key, value in buffers.items()}
        arrays["simulator_seed"] = np.full(len(arrays["targets"]), seed, dtype=np.int64)
        data_path = directory / "transitions.npz"
        np.savez_compressed(data_path, **arrays)
        metadata = {
            "status": "COMPLETED", "completed_at": utc_now(), "seed": seed, "action_policy_seed": seed,
            "effective_simulator_seed": effective_seed, "effective_demand_scale": effective_scale,
            "split": "train" if seed in settings["train_seeds"] else "heldout",
            "scenario": settings["scenario"], "transitions": len(arrays["targets"]),
            "simulation_steps": int(world.eng.simulation.getTime()), "topology": topology,
            "topology_sha256": object_digest(topology), "data_sha256": digest(data_path),
            "runtime_hashes": {p.name: digest(p) for p in (runtime, directory / "runtime.sumocfg")},
            "input_hashes": frozen["input_hashes"], "collector_sha256": frozen["implementation_hashes"]["scripts/run_dbh_h18_predictive_gate.py"],
            "only_signal_control": True, "route_changed": False, "reward_changed": False,
            "profile_kind": "SYNTHETIC_CONTROLLED_UPPER_BOUND", "sumo_version": world.eng.getVersion(),
            "sumo_command": world.sumo_cmd, "count_provider_type_reads": 0,
            "simulation_events": dict(simulation_events), "loaded_profiles": loaded_profiles,
            "future_targets_in_inputs": False,
        }
        write_json(directory / "metadata.json", metadata)
        print(json.dumps({"event": "COMPLETED", "seed": seed, "rows": len(arrays["targets"])}), flush=True)
    finally:
        if opened:
            world.eng.close()


def inspect_arrays(arrays: dict[str, np.ndarray], settings: dict[str, Any], seed: int) -> dict[str, Any]:
    expected = settings["simulation_steps"] // settings["decision_interval"] * settings["intersections"]
    if len(arrays["targets"]) != expected or any(len(a) != expected for a in arrays.values()):
        raise ValueError("incomplete trajectory")
    aligned = arrays["behavior"]
    if aligned.shape != (expected, settings["actions"], settings["feature_dim"]):
        raise ValueError("feature shape mismatch")
    for value in arrays.values():
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError("nonfinite transition data")
    for mode in VARIANTS:
        if arrays[mode].shape != aligned.shape or not np.array_equal(arrays[mode][:, :, :7], aligned[:, :, :7]):
            raise ValueError("traffic features differ across variants")
    if np.any(arrays["count"][:, :, 7:] != 0):
        raise ValueError("count-only contains types")
    for mode in ("behavior", "shuffled"):
        probs, observed = arrays[mode][:, :, 7:10], arrays[mode][:, :, 10]
        if np.any(probs < 0) or np.any(probs > 1) or not np.isin(observed, [0, 1]).all():
            raise ValueError("invalid probability/mask")
        if not np.allclose(probs.sum(axis=2), observed, atol=1e-6):
            raise ValueError("probability sums inconsistent with observation mask")
        if not np.array_equal(observed > 0, aligned[:, :, 2] > 0):
            raise ValueError("empty/nonempty lane mask mismatch")
    if not np.array_equal(arrays["type_counts"], arrays["shuffled_type_counts"]):
        raise ValueError("permutation changed type multiset")
    if not np.allclose(arrays["type_counts"].sum(axis=1), aligned[:, 0, 0] * settings["count_scale"], atol=1e-3):
        raise ValueError("type counts do not reconcile with vehicles")
    perturbation = np.abs(aligned[:, :, 7:10] - arrays["shuffled"][:, :, 7:10]).sum(axis=(1, 2))
    if not np.allclose(perturbation, arrays["phase_perturbation"]):
        raise ValueError("perturbation record mismatch")
    observed = np.any(aligned[:, :, 10] > 0, axis=1)
    if np.any(arrays["targets"] < 0) or not np.isin(arrays["actions"], range(settings["actions"])).all():
        raise ValueError("invalid action or queue target")
    if not np.array_equal(arrays["actions"], arrays["actual_phase_after"]):
        raise ValueError("action was not realized")
    if not np.all(arrays["next_time"] - arrays["time"] == settings["decision_interval"]):
        raise ValueError("label is not one decision after its features")
    if not np.all(arrays["simulator_seed"] == seed):
        raise ValueError("simulation seed identity mismatch")
    ids = sorted(set(arrays["intersection"].tolist()))
    keys = list(zip(arrays["time"].tolist(), arrays["intersection"].tolist()))
    expected_keys = {(t, i) for t in range(0, settings["simulation_steps"], settings["decision_interval"]) for i in ids}
    if len(ids) != settings["intersections"] or len(set(keys)) != expected or set(keys) != expected_keys:
        raise ValueError("duplicate or missing transition keys")
    expected_actions = action_schedule(seed, settings["simulation_steps"] // settings["decision_interval"],
                                      settings["intersections"], settings["actions"]).reshape(-1)
    if not np.array_equal(arrays["actions"], expected_actions):
        raise ValueError("behavior-blind schedule mismatch")
    return {"seed": seed, "transitions": expected, "observed_transitions": int(observed.sum()),
            "perturbed_observed_transitions": int(((perturbation > 1e-7) & observed).sum())}


def data_audit(settings: dict[str, Any], directory: Path) -> tuple[dict[str, Any], dict[int, dict[str, np.ndarray]]]:
    datasets, rows, topologies = {}, [], set()
    issues = []
    frozen = json.loads((directory / "registration.json").read_text(encoding="utf-8"))["snapshot"]
    for seed in settings["train_seeds"] + settings["heldout_seeds"]:
        trace = directory / f"trajectory_{seed}"
        metadata = json.loads((trace / "metadata.json").read_text(encoding="utf-8"))
        if metadata["data_sha256"] != digest(trace / "transitions.npz") or metadata["status"] != "COMPLETED":
            raise ValueError("dataset hash/completion mismatch")
        if metadata["input_hashes"] != frozen["input_hashes"] or metadata["effective_simulator_seed"] != seed:
            raise ValueError("dataset seed/input provenance mismatch")
        if metadata["topology_sha256"] != object_digest(metadata["topology"]):
            raise ValueError("topology hash mismatch")
        topologies.add(metadata["topology_sha256"])
        with np.load(trace / "transitions.npz", allow_pickle=False) as data:
            datasets[seed] = {k: data[k] for k in data.files}
        rows.append(inspect_arrays(datasets[seed], settings, seed))
    if len(topologies) != 1 or set(settings["train_seeds"]) & set(settings["heldout_seeds"]):
        raise ValueError("split/topology mismatch")
    split_rows = []
    for split in ("train", "heldout"):
        chosen = [r for r in rows if r["seed"] in settings[f"{split}_seeds"]]
        observed = sum(r["observed_transitions"] for r in chosen)
        perturbed = sum(r["perturbed_observed_transitions"] for r in chosen)
        ratio = perturbed / observed if observed else 0.0
        split_rows.append({"split": split, "observed": observed, "perturbed": perturbed, "ratio": ratio})
        if ratio < settings["min_perturbed_observed_ratio"]:
            issues.append(f"weak placebo in {split}: {ratio}")
    support: Counter[tuple[str, int]] = Counter()
    for seed in settings["train_seeds"]:
        support.update(zip(datasets[seed]["intersection"].tolist(), datasets[seed]["actions"].tolist()))
    support_rows = [{"intersection": i, "action": a, "training_targets": support[i, a]}
                    for i in sorted(set(datasets[settings["train_seeds"][0]]["intersection"].tolist()))
                    for a in range(settings["actions"])]
    if any(r["training_targets"] < settings["min_action_support"] for r in support_rows):
        issues.append("insufficient per-intersection training action support")
    return {"status": "INCONCLUSIVE" if issues else "PASS", "issues": issues,
            "trajectories": rows, "perturbation_by_split": split_rows, "action_support": support_rows,
            "identical_traffic_actions_targets_by_construction": True, "whole_trajectory_split": True}, datasets


def paired_gate(mse: dict[str, list[float]], settings: dict[str, Any]) -> dict[str, Any]:
    if set(mse) != {"count", "behavior", "shuffled", "persistence"}:
        raise ValueError("missing predictive variant")
    values = np.array(list(mse.values()), dtype=np.float64)
    if values.shape != (4, 3) or not np.isfinite(values).all() or np.any(values < 0):
        return {"status": "INCONCLUSIVE", "reason": "invalid or missing three-seed MSE", "comparisons": []}
    comparisons = []
    for control in ("count", "shuffled", "persistence"):
        baseline = np.asarray(mse[control])
        if np.any(baseline <= 0):
            return {"status": "INCONCLUSIVE", "reason": "nonpositive control MSE", "comparisons": []}
        gains = (baseline - np.asarray(mse["behavior"])) / baseline * 100
        mean, wins, worst = float(gains.mean()), int((gains > 0).sum()), float(gains.min())
        passed = wins >= settings["min_positive_seed_count"]
        if control == "persistence":
            passed = passed and mean > 0
        else:
            passed = passed and mean >= settings["min_mean_mse_gain_pct"] and worst >= -settings["max_seed_degradation_pct"]
        comparisons.append({"control": control, "paired_gain_pct": gains.tolist(),
                            "mean_gain_pct": mean, "std_gain_pct": float(gains.std(ddof=1)),
                            "positive_simulation_seeds": wins, "worst_gain_pct": worst, "passed": passed})
    return {"status": "PASS" if all(r["passed"] for r in comparisons) else "FAIL", "comparisons": comparisons}


def error_metrics(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    if prediction.shape != target.shape or not len(target) or not np.isfinite(prediction).all():
        raise ValueError("invalid scored predictions")
    difference = prediction.astype(np.float64) - target.astype(np.float64)
    return float(np.mean(difference ** 2)), float(np.mean(np.abs(difference)))


def fit_and_score(settings: dict[str, Any], directory: Path, data: dict[int, dict[str, np.ndarray]]) -> dict[str, Any]:
    import torch
    from agent.behavior_queue_dynamics_ppo import QueueDynamicsActor, chosen_action_loss

    torch.set_num_threads(settings["torch_threads"])
    torch.use_deterministic_algorithms(True)
    if settings["device"] != "cpu":
        raise ValueError("implementation v1 freezes CPU deterministic predictor fitting")
    models = directory / "models"
    models.mkdir(exist_ok=False)
    train_actions = torch.tensor(np.concatenate([data[s]["actions"] for s in settings["train_seeds"]]), dtype=torch.long)
    train_targets = torch.tensor(np.concatenate([data[s]["targets"] for s in settings["train_seeds"]]), dtype=torch.float32)
    scores, fits = [], []

    def states(array: np.ndarray) -> torch.Tensor:
        # The control placeholder is ignored by the unchanged H18 forecast method.
        return torch.tensor(np.concatenate([np.zeros((len(array), 1)), array.reshape(len(array), -1)], axis=1), dtype=torch.float32)

    for init_seed in settings["model_seeds"]:
        torch.manual_seed(init_seed)
        template = QueueDynamicsActor(1, settings["actions"], predictor_hidden=settings["predictor_hidden"])
        initial = deepcopy(template.state_dict())
        initial_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in template.predictor.parameters())).hexdigest()
        rng = np.random.RandomState(init_seed)
        permutations = [rng.permutation(len(train_targets)) for _ in range(settings["epochs"])]
        permutation_hash = hashlib.sha256(np.asarray(permutations).tobytes()).hexdigest()
        for variant in VARIANTS:
            model = deepcopy(template)
            model.load_state_dict(initial)
            for parameter in model.control_parameters():
                parameter.requires_grad_(False)
            optimizer = torch.optim.Adam(model.predictor.parameters(), lr=settings["learning_rate"])
            features = states(np.concatenate([data[s][variant] for s in settings["train_seeds"]]))
            history = []
            updates = 0
            for epoch, order in enumerate(permutations):
                total_loss = 0.0
                for start in range(0, len(order), settings["batch_size"]):
                    indices = torch.tensor(order[start:start + settings["batch_size"]], dtype=torch.long)
                    loss = chosen_action_loss(model.forecast(features[indices]), train_actions[indices], train_targets[indices])
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite training loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), settings["gradient_norm_cap"], error_if_nonfinite=True)
                    optimizer.step()
                    total_loss += float(loss.detach()) * len(indices)
                    updates += 1
                history.append(total_loss / len(order))
            checkpoint = models / f"{variant}_init{init_seed}.pt"
            torch.save({"predictor": model.predictor.state_dict(), "optimizer": optimizer.state_dict(),
                        "initial_predictor_sha256": initial_hash, "permutation_sha256": permutation_hash,
                        "variant": variant, "init_seed": init_seed, "settings": settings,
                        "training_seeds": settings["train_seeds"], "epochs_completed": settings["epochs"],
                        "updates": updates, "training_loss": history}, checkpoint)
            fits.append({"variant": variant, "model_seed": init_seed, "epochs": settings["epochs"],
                         "updates": updates, "predictor_parameters": sum(p.numel() for p in model.predictor.parameters()),
                         "initial_predictor_sha256": initial_hash, "permutation_sha256": permutation_hash,
                         "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "checkpoint_sha256": digest(checkpoint),
                         "last_training_loss": history[-1]})
            model.eval()
            with torch.no_grad():
                for sim_seed in settings["heldout_seeds"]:
                    trace = data[sim_seed]
                    actions = torch.tensor(trace["actions"], dtype=torch.long)
                    prediction = model.forecast(states(trace[variant])).gather(1, actions[:, None]).squeeze(1).numpy()
                    mse, mae = error_metrics(prediction, trace["targets"])
                    np.save(models / f"{variant}_init{init_seed}_heldout{sim_seed}_predictions.npy", prediction, allow_pickle=False)
                    scores.append({"variant": variant, "model_seed": init_seed, "heldout_seed": sim_seed,
                                   "mse": mse, "mae": mae, "transitions": len(prediction)})
            print(json.dumps({"event": "MODEL_COMPLETED", "variant": variant, "model_seed": init_seed,
                              "epochs": settings["epochs"], "updates": updates}), flush=True)
    for sim_seed in settings["heldout_seeds"]:
        trace = data[sim_seed]
        mse, mae = error_metrics(trace["behavior"][:, 0, 1], trace["targets"])
        scores.append({"variant": "persistence", "model_seed": "NOT_APPLICABLE", "heldout_seed": sim_seed,
                       "mse": mse, "mae": mae, "transitions": len(trace["targets"])})
    aggregated = []
    mse_by_variant: dict[str, list[float]] = {}
    for variant in (*VARIANTS, "persistence"):
        mse_by_variant[variant] = []
        for sim_seed in settings["heldout_seeds"]:
            rows = [r for r in scores if r["variant"] == variant and r["heldout_seed"] == sim_seed]
            expected = 1 if variant == "persistence" else len(settings["model_seeds"])
            if len(rows) != expected:
                raise ValueError("missing registered model initialization")
            mean_mse = float(np.mean([r["mse"] for r in rows]))
            mse_by_variant[variant].append(mean_mse)
            aggregated.append({"variant": variant, "heldout_seed": sim_seed, "n_model_initializations": expected,
                               "mse_mean_over_initializations": mean_mse,
                               "mse_std_over_initializations": float(np.std([r["mse"] for r in rows], ddof=1)) if expected > 1 else "NOT_APPLICABLE",
                               "mae_mean_over_initializations": float(np.mean([r["mae"] for r in rows]))})
    write_csv(directory / "model_fits.csv", fits)
    write_csv(directory / "heldout_metrics_by_model_seed.csv", scores)
    write_csv(directory / "heldout_metrics_by_simulator_seed.csv", aggregated)
    result = paired_gate(mse_by_variant, settings)
    paired = [{"control": r["control"], "heldout_seed": seed, "aligned_mse": mse_by_variant["behavior"][index],
               "control_mse": mse_by_variant[r["control"]][index], "mse_gain_pct": r["paired_gain_pct"][index]}
              for r in result["comparisons"] for index, seed in enumerate(settings["heldout_seeds"])]
    if paired:
        write_csv(directory / "paired_mse_reduction.csv", paired)
    result.update(predictor_fits=len(fits), heldout_simulation_seeds=settings["heldout_seeds"],
                  independent_n=3, aggregation="mean_of_model_seed_errors_NOT_ensemble_predictions",
                  long_control_training_authorized=False, traffic_control_improvement="UNTESTED",
                  settings=settings, completed_at=utc_now(), torch_version=torch.__version__)
    return result


def write_report(directory: Path, result: dict[str, Any], audit: dict[str, Any]) -> None:
    lines = ["# H18 common-heldout predictive gate", "", f"Decision: **{result['status']}**", "",
             "Six 3600-step trajectories; train seeds 401/402/403; held-out seeds 411/412/413.",
             "Three matched model initializations 501/502/503, four fixed training epochs, nine fitted models.",
             "This is supervised prediction, not RL control validation. The independent held-out unit is simulation seed (n=3).", "",
             f"Data integrity: {audit['status']}. Synthetic controlled vehicle profiles, not measured calibration.", "",
             "| Aligned versus | Mean paired MSE reduction (%) | SD (%) | Positive seeds | Worst reduction (%) | Pass |",
             "|---|---:|---:|---:|---:|---|"]
    for r in result.get("comparisons", []):
        lines.append(f"| {r['control']} | {r['mean_gain_pct']:.6f} | {r['std_gain_pct']:.6f} | {r['positive_simulation_seeds']}/3 | {r['worst_gain_pct']:.6f} | {r['passed']} |")
    lines += ["", "## Interpretation", "",
              "A positive predictive gain cannot establish a traffic-control gain. No 10% traffic benefit is claimed.",
              "PASS requires an independently frozen control-screen analyzer before any RL screening.",
              "FAIL stops H18 long control training under this hypothesis and budget; thresholds are not changed after scoring.",
              "INCONCLUSIVE is a data/provenance limitation, not a favorable or unfavorable efficacy finding.", "",
              "## Scope and audit", "",
              "All variants use identical traffic, requested/executed phase actions, next-step targets and held-out trajectories.",
              "Persistence uses current incoming halting queue/20. Predictor MSE and MAE use the same normalized units.",
              "Simulator seeds are explicitly set in isolated runtime SUMO files and verified through getOption('seed').",
              "No original simulator file, OD, departure schedule, route path, vehicle profile, action handling or reward was edited.",
              "No PPO optimizer, policy selection, early stopping, test tuning, omitted seed or reward-based comparison was used.",
              "Type labels are a synthetic privileged-information upper bound. Random-phase collection may differ from a trained policy's state distribution.",
              "The existing aggregate results and manuscripts have not been overwritten.", "",
              "## Source files", "", "- registration.json: protocol, implementation and original-input hashes before collection.",
              "- trajectory_*/metadata.json and transitions.npz: causal raw transitions and actual simulator settings.",
              "- data_audit.json: completeness, action support and permutation strength.",
              "- model_fits.csv and models/: all fixed-budget checkpoints.",
              "- heldout_metrics_by_model_seed.csv: every held-out model/trajectory combination.",
              "- heldout_metrics_by_simulator_seed.csv: mean of errors over model initializations.",
              "- paired_mse_reduction.csv and decision.json: preregistered decision inputs and outcome.", ""]
    (directory / "predictive_gate_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--collect-seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    settings = load_settings()
    if Path(args.version).name != args.version or args.version in (".", ".."):
        raise ValueError("invalid output version")
    directory = ROOT / settings["output_root"] / args.version
    if args.collect_seed is not None:
        if not args.execute or args.collect_seed not in settings["train_seeds"] + settings["heldout_seeds"]:
            raise ValueError("unregistered collection seed")
        collect_trajectory(settings, directory, args.collect_seed)
        return
    snapshot = frozen_snapshot(settings)
    if not args.execute:
        print(json.dumps({"status": "PRE_RUN_PASS", "snapshot": snapshot}, sort_keys=True))
        return
    if sys.platform != "linux":
        raise RuntimeError("use configured WSL SUMO environment")
    import fcntl
    parent = directory.parent
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / "controller.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if directory.exists() and not args.resume:
            raise FileExistsError("preserve existing version; use audited resume")
        directory.mkdir(exist_ok=args.resume)
        if (directory / "decision.json").exists():
            print((directory / "decision.json").read_text(encoding="utf-8"))
            return
        registration = directory / "registration.json"
        if registration.exists():
            if json.loads(registration.read_text(encoding="utf-8"))["snapshot"] != snapshot:
                raise ValueError("resume would change frozen implementation/settings")
        else:
            write_json(registration, {"registered_at": utc_now(), "snapshot": snapshot, "score_seen": False})
        status_path = directory / "run_status.json"
        status = {"status": "RUNNING", "controller_pid": os.getpid(), "started_at": utc_now(),
                  "trajectories": [], "models_completed": 0, "long_control_training": False}
        try:
            for seed in settings["train_seeds"] + settings["heldout_seeds"]:
                metadata_path = directory / f"trajectory_{seed}/metadata.json"
                row = {"seed": seed, "status": "PENDING", "log_path": f"trajectory_{seed}.log"}
                status["trajectories"].append(row)
                if metadata_path.exists():
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata["status"] != "COMPLETED":
                        raise ValueError("noncompleted existing trajectory requires recovery audit")
                    row["status"] = "COMPLETED"
                    continue
                row.update(status="RUNNING", start_time=utc_now())
                write_json(status_path, status)
                with (directory / row["log_path"]).open("x", encoding="utf-8") as log:
                    child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                              "--version", args.version, "--execute", "--collect-seed", str(seed)],
                                             stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
                    row["pid"] = child.pid
                    write_json(status_path, status)
                    try:
                        code = child.wait(timeout=settings["trajectory_timeout_seconds"])
                    except subprocess.TimeoutExpired:
                        child.terminate()
                        try:
                            child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        row.update(status="FAILED", failure="trajectory timeout", end_time=utc_now())
                        raise
                row.update(status="COMPLETED" if code == 0 else "FAILED", exit_code=code, end_time=utc_now())
                write_json(status_path, status)
                if code != 0:
                    raise RuntimeError(f"trajectory {seed} failed; original log retained")
                print(json.dumps(row), flush=True)
            audited, datasets = data_audit(settings, directory)
            write_json(directory / "data_audit.json", audited)
            if audited["status"] != "PASS":
                result = {"status": "INCONCLUSIVE", "reason": audited["issues"], "comparisons": [], "predictor_fits": 0}
            else:
                status["stage"] = "FITTING_FIXED_BUDGET_PREDICTORS"
                write_json(status_path, status)
                result = fit_and_score(settings, directory, datasets)
            if frozen_snapshot(settings) != snapshot:
                raise ValueError("frozen source changed before final decision")
            result["input_hashes_verified_after_execution"] = True
            write_json(directory / "decision.json", result)
            write_report(directory, result, audited)
            status.update(status="COMPLETED", decision=result["status"], models_completed=result.get("predictor_fits", 0))
        except Exception:
            for row in status["trajectories"]:
                if row["status"] == "RUNNING":
                    row.update(status="FAILED", end_time=utc_now())
            status.update(status="FAILED", failure=traceback.format_exc())
            raise
        finally:
            status["ended_at"] = utc_now()
            write_json(status_path, status)
        print(json.dumps({"execution": status["status"], "decision": status.get("decision"),
                          "output": directory.relative_to(ROOT).as_posix()}), flush=True)


if __name__ == "__main__":
    main()
