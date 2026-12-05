"""Tests of H18 preregistered collection invariants and held-out decision rules."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from scripts.run_dbh_h18_predictive_gate import (
    ROOT, action_schedule, build_runtime_configs, error_metrics, inspect_arrays,
    load_settings, paired_gate, write_csv, write_json,
)


class PredictiveGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings()

    def fixture(self) -> tuple[dict, dict]:
        settings = {**self.settings, "simulation_steps": 20, "intersections": 2}
        phase = np.zeros((4, 4, 11), dtype=np.float32)
        phase[:, :, 0] = 1
        phase[:, :, 1] = 0.5
        phase[:, :, 2] = 1
        phase[:, :, 3] = 0.5
        phase[:, :, 7] = 1
        phase[:, :, 10] = 1
        count = phase.copy()
        count[:, :, 7:] = 0
        actions = action_schedule(401, 2, 2, 4).reshape(-1)
        arrays = {"behavior": phase, "shuffled": phase.copy(), "count": count,
                  "targets": np.array([0.4, 0.5, 0.6, 0.4]), "actions": actions,
                  "actual_phase_after": actions.copy(), "simulator_seed": np.full(4, 401),
                  "type_counts": np.tile([20, 0, 0], (4, 1)),
                  "shuffled_type_counts": np.tile([20, 0, 0], (4, 1)),
                  "phase_perturbation": np.zeros(4),
                  "intersection": np.array(["A", "B", "A", "B"]),
                  "time": np.array([0, 0, 10, 10]), "next_time": np.array([10, 10, 20, 20])}
        return arrays, settings

    def test_protocol_settings_frozen(self) -> None:
        self.assertEqual(self.settings["train_seeds"], [401, 402, 403])
        self.assertFalse(self.settings["long_control_training_authorized"])
        self.assertEqual(self.settings["epochs"], 4)
        self.assertFalse(set(self.settings["train_seeds"]) & set(self.settings["heldout_seeds"]))

    def test_action_rng_private_repeatable_and_seeded(self) -> None:
        np.random.seed(999)
        before = np.random.get_state()
        a = action_schedule(401, 360, 16, 4)
        np.testing.assert_array_equal(a, action_schedule(401, 360, 16, 4))
        self.assertFalse(np.array_equal(a, action_schedule(402, 360, 16, 4)))
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_complete_causal_fixture(self) -> None:
        arrays, settings = self.fixture()
        self.assertEqual(inspect_arrays(arrays, settings, 401)["transitions"], 4)

    def test_noncausal_target_rejected(self) -> None:
        arrays, settings = self.fixture()
        arrays["next_time"] = arrays["time"].copy()
        with self.assertRaisesRegex(ValueError, "one decision"):
            inspect_arrays(arrays, settings, 401)

    def test_future_traffic_or_mismatched_control_rejected(self) -> None:
        arrays, settings = self.fixture()
        arrays["count"][0, 0, 1] = 7
        with self.assertRaisesRegex(ValueError, "traffic features"):
            inspect_arrays(arrays, settings, 401)

    def test_count_type_leak_rejected(self) -> None:
        arrays, settings = self.fixture()
        arrays["count"][0, 0, 7] = 1
        with self.assertRaisesRegex(ValueError, "contains types"):
            inspect_arrays(arrays, settings, 401)

    def test_duplicate_transition_rejected(self) -> None:
        arrays, settings = self.fixture()
        arrays["intersection"][1] = "A"
        with self.assertRaisesRegex(ValueError, "duplicate or missing"):
            inspect_arrays(arrays, settings, 401)

    def test_nonpreserving_permutation_rejected(self) -> None:
        arrays, settings = self.fixture()
        arrays["shuffled_type_counts"][0] = [10, 10, 0]
        with self.assertRaisesRegex(ValueError, "multiset"):
            inspect_arrays(arrays, settings, 401)

    def test_invalid_probability_rejected(self) -> None:
        arrays, settings = self.fixture()
        arrays["behavior"][0, 0, 8] = 0.5
        with self.assertRaisesRegex(ValueError, "probability sums"):
            inspect_arrays(arrays, settings, 401)

    def test_chosen_action_realized(self) -> None:
        arrays, settings = self.fixture()
        arrays["actual_phase_after"][0] = (arrays["actions"][0] + 1) % 4
        with self.assertRaisesRegex(ValueError, "not realized"):
            inspect_arrays(arrays, settings, 401)

    def test_positive_all_controls_gate(self) -> None:
        score = {"behavior": [0.9, 0.91, 0.89], "count": [1, 1, 1],
                 "shuffled": [1, 1, 1], "persistence": [2, 2, 2]}
        decision = paired_gate(score, self.settings)
        self.assertEqual(decision["status"], "PASS")
        self.assertEqual(decision["comparisons"][0]["positive_simulation_seeds"], 3)

    def test_less_than_one_percent_does_not_pass(self) -> None:
        score = {"behavior": [0.995] * 3, "count": [1] * 3,
                 "shuffled": [2] * 3, "persistence": [3] * 3}
        self.assertEqual(paired_gate(score, self.settings)["status"], "FAIL")

    def test_one_good_seed_cannot_offset_two_losses(self) -> None:
        score = {"behavior": [0.1, 1.01, 1.01], "count": [1] * 3,
                 "shuffled": [1] * 3, "persistence": [2] * 3}
        self.assertEqual(paired_gate(score, self.settings)["status"], "FAIL")

    def test_worst_seed_guardrail(self) -> None:
        score = {"behavior": [0.7, 0.7, 1.06], "count": [1] * 3,
                 "shuffled": [1] * 3, "persistence": [2] * 3}
        self.assertEqual(paired_gate(score, self.settings)["status"], "FAIL")

    def test_persistence_not_optional(self) -> None:
        score = {"behavior": [0.9] * 3, "count": [1] * 3,
                 "shuffled": [1] * 3, "persistence": [0.8] * 3}
        self.assertEqual(paired_gate(score, self.settings)["status"], "FAIL")

    def test_zero_denominator_inconclusive(self) -> None:
        score = {"behavior": [0.9] * 3, "count": [0, 1, 1],
                 "shuffled": [1] * 3, "persistence": [2] * 3}
        self.assertEqual(paired_gate(score, self.settings)["status"], "INCONCLUSIVE")

    def test_nonfinite_or_missing_seed_inconclusive(self) -> None:
        score = {"behavior": [float("nan")] * 3, "count": [1] * 3,
                 "shuffled": [1] * 3, "persistence": [2] * 3}
        self.assertEqual(paired_gate(score, self.settings)["status"], "INCONCLUSIVE")

    def test_mse_uses_targets_not_aggregate_metrics(self) -> None:
        mse, mae = error_metrics(np.array([1, 3]), np.array([2, 1]))
        self.assertEqual(mse, 2.5)
        self.assertEqual(mae, 1.5)
        self.assertNotEqual(np.mean([1.0, 1.0]), float(np.mean(np.array([-1.0, 1.0]))) ** 2)

    def test_runtime_seed_is_explicit_and_source_unchanged(self) -> None:
        path = ROOT / self.settings["sim_config"]
        before = path.read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            runtime = build_runtime_configs(self.settings, Path(temporary), 411)
            copied = json.loads(runtime.read_text(encoding="utf-8"))
            xml = ET.parse(copied["combined_file"])
            self.assertEqual(xml.find("random_number/seed").get("value"), "411")
            self.assertEqual(xml.find("processing/scale").get("value"), "1")
            self.assertEqual(copied["flowFile"], json.loads(before)["flowFile"])
        self.assertEqual(before, path.read_bytes())

    def test_csv_newline_and_no_silent_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "test.csv"
            write_csv(path, [{"seed": 1, "value": 2}])
            self.assertEqual(path.read_text().splitlines(), ["seed,value", "1,2"])
            with self.assertRaises(FileExistsError):
                write_csv(path, [{"seed": 2, "value": 4}])

    def test_json_refuses_nan(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                write_json(Path(temporary) / "bad.json", {"mse": float("nan")})

    def test_exact_existing_forecast_and_matched_init(self) -> None:
        import torch
        from agent.behavior_queue_dynamics_ppo import QueueDynamicsActor
        torch.manual_seed(501)
        actor = QueueDynamicsActor(1, 4)
        clone = deepcopy(actor)
        for p, q in zip(actor.predictor.parameters(), clone.predictor.parameters()):
            self.assertTrue(torch.equal(p, q))
        states = torch.zeros(3, 45)
        self.assertEqual(actor.forecast(states).shape, (3, 4))
        self.assertTrue(torch.allclose(actor.forecast(states), torch.full((3, 4), float(np.log(2)))))
        self.assertEqual(sum(p.numel() for p in actor.predictor.parameters()), 1473)


if __name__ == "__main__":
    unittest.main()
