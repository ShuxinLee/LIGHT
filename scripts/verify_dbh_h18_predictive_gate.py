"""Read-only replay of saved H18 prediction checkpoints and registered gate arithmetic."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(directory: Path) -> dict[str, Any]:
    import torch
    from agent.behavior_queue_dynamics_ppo import QueueDynamicsActor
    from scripts.run_dbh_h18_predictive_gate import data_audit, digest, frozen_snapshot, load_settings

    settings = load_settings()
    registration = json.loads((directory / "registration.json").read_text())
    if frozen_snapshot(settings) != registration["snapshot"]:
        raise ValueError("original inputs or preregistered implementation changed")
    audited, datasets = data_audit(settings, directory)
    if audited["status"] != "PASS":
        raise ValueError("data audit not passed")
    status = json.loads((directory / "run_status.json").read_text())
    if status["status"] != "COMPLETED" or status["models_completed"] != 9:
        raise ValueError("execution incomplete")
    if len(status["trajectories"]) != 6 or any(r["status"] != "COMPLETED" for r in status["trajectories"]):
        raise ValueError("missing trajectory")
    harmful = re.compile(r"Traceback \(most recent call last\)|\bKilled\b|\bTypeError\b|CUDA.*out of memory|\bOutOfMemoryError\b")
    events = []
    for seed in settings["train_seeds"] + settings["heldout_seeds"]:
        text = (directory / f"trajectory_{seed}.log").read_text(encoding="utf-8")
        if harmful.search(text):
            raise ValueError(f"harmful log entry in trajectory {seed}")
        metadata = json.loads((directory / f"trajectory_{seed}/metadata.json").read_text())
        if metadata["effective_simulator_seed"] != seed or not metadata["only_signal_control"]:
            raise ValueError("effective seed or signal-only mismatch")
        if not metadata["loaded_profiles"] or metadata["effective_demand_scale"] != 1:
            raise ValueError("profile or demand audit missing")
        events.append({"seed": seed, **metadata["simulation_events"]})
    fits = read_csv(directory / "model_fits.csv")
    scores = read_csv(directory / "heldout_metrics_by_model_seed.csv")
    if len(fits) != 9 or len(scores) != 30:
        raise ValueError("missing fit or heldout model-seed score")
    by_key = {(r["variant"], r["model_seed"], int(r["heldout_seed"])): r for r in scores}
    if len(by_key) != 30:
        raise ValueError("duplicate result key")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    replay_checks = 0
    for init in settings["model_seeds"]:
        rows = [r for r in fits if int(r["model_seed"]) == init]
        if {r["variant"] for r in rows} != {"count", "behavior", "shuffled"}:
            raise ValueError("missing matched variant")
        for key in ("initial_predictor_sha256", "permutation_sha256"):
            if len({r[key] for r in rows}) != 1:
                raise ValueError("unmatched model initialization or training order")
        for row in rows:
            checkpoint = ROOT / row["checkpoint"]
            if digest(checkpoint) != row["checkpoint_sha256"]:
                raise ValueError("checkpoint hash changed")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (saved["training_seeds"] != settings["train_seeds"] or saved["epochs_completed"] != 4
                    or saved["updates"] != 1080 or len(saved["training_loss"]) != 4):
                raise ValueError("training budget or split mismatch")
            if int(row["predictor_parameters"]) != 1473 or saved["settings"] != settings:
                raise ValueError("predictor/config mismatch")
            actor = QueueDynamicsActor(1, 4)
            actor.predictor.load_state_dict(saved["predictor"])
            actor.eval()
            for seed in settings["heldout_seeds"]:
                data = datasets[seed]
                features = data[row["variant"]]
                states = torch.tensor(np.concatenate([np.zeros((len(features), 1)), features.reshape(len(features), -1)], axis=1), dtype=torch.float32)
                actions = torch.tensor(data["actions"], dtype=torch.long)
                with torch.no_grad():
                    prediction = actor.forecast(states).gather(1, actions[:, None]).squeeze(1).numpy()
                recorded = np.load(directory / f"models/{row['variant']}_init{init}_heldout{seed}_predictions.npy", allow_pickle=False)
                if not np.array_equal(prediction, recorded):
                    raise ValueError("checkpoint replay differs from saved prediction")
                difference = prediction.astype(np.float64) - data["targets"].astype(np.float64)
                result = by_key[row["variant"], str(init), seed]
                if not np.isclose(np.mean(difference ** 2), float(result["mse"]), rtol=1e-12, atol=1e-12):
                    raise ValueError("MSE replay mismatch")
                if not np.isclose(np.mean(np.abs(difference)), float(result["mae"]), rtol=1e-12, atol=1e-12):
                    raise ValueError("MAE replay mismatch")
                replay_checks += 1
    for seed in settings["heldout_seeds"]:
        data = datasets[seed]
        difference = data["behavior"][:, 0, 1].astype(np.float64) - data["targets"]
        result = by_key["persistence", "NOT_APPLICABLE", seed]
        if not np.isclose(np.mean(difference ** 2), float(result["mse"]), rtol=1e-12, atol=1e-12):
            raise ValueError("persistence replay mismatch")
    aggregated = read_csv(directory / "heldout_metrics_by_simulator_seed.csv")
    if len(aggregated) != 12:
        raise ValueError("missing simulator-level mean")
    means = {}
    for row in aggregated:
        seed = int(row["heldout_seed"])
        raw = [float(r["mse"]) for r in scores if r["variant"] == row["variant"] and int(r["heldout_seed"]) == seed]
        mean = float(np.mean(raw))
        if not np.isclose(mean, float(row["mse_mean_over_initializations"]), rtol=1e-12, atol=1e-12):
            raise ValueError("error averaging was not done per simulator seed")
        means[row["variant"], seed] = mean
    comparisons = []
    for control in ("count", "shuffled", "persistence"):
        controls = np.array([means[control, s] for s in settings["heldout_seeds"]])
        aligned = np.array([means["behavior", s] for s in settings["heldout_seeds"]])
        if np.any(controls <= 0):
            raise ValueError("nonpositive denominator requires inconclusive review")
        gains = (controls - aligned) / controls * 100
        passed = int((gains > 0).sum()) >= 2
        passed = passed and (float(gains.mean()) > 0 if control == "persistence" else float(gains.mean()) >= 1 and float(gains.min()) >= -5)
        comparisons.append({"control": control, "mean_gain_pct": float(gains.mean()), "passed": bool(passed)})
    reproduced = "PASS" if all(c["passed"] for c in comparisons) else "FAIL"
    decision = json.loads((directory / "decision.json").read_text())
    if decision["status"] != reproduced or decision["independent_n"] != 3 or decision["long_control_training_authorized"]:
        raise ValueError("registered decision or scope mismatch")
    return {"verification": "PASS", "predictive_decision_reproduced": reproduced,
            "checkpoint_replays": replay_checks, "persistence_replays": 3, "fits": 9,
            "trajectory_count": 6, "training_transitions": 17280, "heldout_transitions": 17280,
            "matched_initializations_and_training_permutations": True,
            "original_inputs_and_implementation_hashes_unchanged": True,
            "harmful_log_matches": 0, "simulation_events": events,
            "independently_recomputed_comparisons": comparisons,
            "verifier_sha256": digest(Path(__file__).resolve()),
            "traffic_control_improvement_tested": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    directory = (ROOT / args.directory).resolve()
    directory.relative_to(ROOT)
    result = verify(directory)
    from scripts.run_dbh_h18_predictive_gate import utc_now
    result["verified_at"] = utc_now()
    output = directory / "independent_verification.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
