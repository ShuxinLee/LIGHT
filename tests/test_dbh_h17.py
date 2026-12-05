from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from agent.ppo import PPOActor, PPOCritic
from agent.shared_phase_behavior_residual_ppo import (
    ControlOnlyPhaseBehaviorPPOCritic,
    PhaseBehaviorResidualPPOActor,
    split_control_phase_behavior,
)
from common.utils import load_config
from utils.behavior.phase_vtype_provider import PhaseVTypeBehaviorProvider


ROOT = Path(__file__).resolve().parents[1]


class FakeLaneAPI:
    def __init__(self, vehicles_by_lane):
        self.vehicles_by_lane = vehicles_by_lane
        self.calls = []

    def getLastStepVehicleIDs(self, lane_id):
        self.calls.append(("getLastStepVehicleIDs", lane_id))
        return self.vehicles_by_lane.get(lane_id, [])


class FakeVehicleAPI:
    def __init__(self, types_by_vehicle):
        self.types_by_vehicle = types_by_vehicle
        self.calls = []

    def getTypeID(self, vehicle_id):
        self.calls.append(("getTypeID", vehicle_id))
        return self.types_by_vehicle[vehicle_id]


def fake_provider(vehicles_by_lane, types_by_vehicle):
    intersection = SimpleNamespace(
        id="I0",
        phases=[0, 1],
        phase_available_lanelinks=[
            [("in_0", "out_0"), ("in_1", "out_1"), ("in_0", "out_2")],
            [("in_2", "out_0")],
        ],
    )
    engine = SimpleNamespace(
        lane=FakeLaneAPI(vehicles_by_lane),
        vehicle=FakeVehicleAPI(types_by_vehicle),
    )
    world = SimpleNamespace(eng=engine)
    return PhaseVTypeBehaviorProvider(world, intersection, count_scale=20.0), world


class H17ProviderTests(unittest.TestCase):
    def test_phase_counts_are_current_deduplicated_and_action_aligned(self):
        provider, world = fake_provider(
            {
                "in_0": ["c", "a"],
                "in_1": ["a", "n"],
                "in_2": ["n2"],
            },
            {
                "c": "behavior_calm",
                "a": "behavior_aggressive",
                "n": "behavior_neutral",
                "n2": "behavior_neutral",
            },
        )
        value = provider.get_phase_behavior()
        np.testing.assert_allclose(
            value,
            np.asarray([[0.05, 0.05, 0.05, 1.0], [0.0, 0.05, 0.0, 1.0]], dtype=np.float32),
        )
        self.assertEqual(world.eng.vehicle.calls.count(("getTypeID", "a")), 1)
        snapshot = provider.snapshot()
        self.assertTrue(snapshot["all_queries_reconciled"])
        self.assertEqual(snapshot["reconciliation_failures"], 0)
        self.assertGreater(snapshot["nonconstant_action_query_count"], 0)

    def test_empty_phase_rows_are_exact_zero(self):
        provider, _ = fake_provider({}, {})
        value = provider.get_phase_behavior()
        self.assertTrue(np.array_equal(value, np.zeros((2, 4), dtype=np.float32)))

    def test_unknown_type_fails_closed(self):
        provider, _ = fake_provider({"in_0": ["x"]}, {"x": "unknown"})
        with self.assertRaises(ValueError):
            provider.get_phase_behavior()
        self.assertEqual(provider.snapshot()["unknown_type_counts"], {"unknown": 1})

    def test_provider_exposes_only_read_calls(self):
        provider, world = fake_provider({"in_0": ["c"]}, {"c": "behavior_calm"})
        provider.get_phase_behavior()
        calls = world.eng.lane.calls + world.eng.vehicle.calls
        self.assertTrue(all(call[0].startswith("get") for call in calls))


class H17ArchitectureTests(unittest.TestCase):
    def test_initial_actor_and_critic_exactly_match_h4(self):
        torch.manual_seed(1701)
        base_actor = PPOActor(5, 3, 8, 8)
        base_critic = PPOCritic(5, 8, 8)
        actor = PhaseBehaviorResidualPPOActor(5, 3, 8, 8, 16)
        critic = ControlOnlyPhaseBehaviorPPOCritic(5, 3, 8, 8)
        actor.fc1.load_state_dict(base_actor.fc1.state_dict())
        actor.fc2.load_state_dict(base_actor.fc2.state_dict())
        actor.out.load_state_dict(base_actor.out.state_dict())
        critic.load_state_dict(base_critic.state_dict())
        control = torch.randn(7, 5)
        phase_behavior = torch.randn(7, 12)
        full = torch.cat([control, phase_behavior], dim=1)
        self.assertTrue(torch.equal(actor(full, train=False), base_actor(control, train=False)))
        self.assertTrue(torch.equal(critic(full, train=False), base_critic(control, train=False)))

    def test_zero_final_layer_has_nonzero_gradient_path(self):
        actor = PhaseBehaviorResidualPPOActor(5, 3, 8, 8, 16)
        value = actor(torch.randn(9, 17), train=True)[:, 1].mean()
        value.backward()
        self.assertIsNotNone(actor.phase_out.weight.grad)
        self.assertGreater(float(actor.phase_out.weight.grad.abs().sum()), 0.0)

    def test_critic_is_exactly_behavior_independent(self):
        critic = ControlOnlyPhaseBehaviorPPOCritic(5, 3, 8, 8)
        control = torch.randn(4, 5)
        first = torch.cat([control, torch.zeros(4, 12)], dim=1)
        second = torch.cat([control, torch.full((4, 12), 100.0)], dim=1)
        self.assertTrue(torch.equal(critic(first, train=False), critic(second, train=False)))

    def test_feature_split_rejects_wrong_width(self):
        with self.assertRaises(ValueError):
            split_control_phase_behavior(torch.randn(2, 16), 5, 3, 4)


class H17ConfigAndBoundaryTests(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h17_shared_ppo_lc": (1, False),
        "smoke_redesign_h17_shared_phase_behavior_residual_ppo": (1, True),
        "exp_redesign_h17_shared_ppo_lc": (50, False),
        "exp_redesign_h17_shared_phase_behavior_residual_ppo": (50, True),
        "confirm_redesign_h17_shared_ppo_lc": (200, False),
        "confirm_redesign_h17_shared_phase_behavior_residual_ppo": (200, True),
    }

    def test_configs_preserve_frozen_boundaries(self):
        for name, (episodes, candidate) in self.CONFIGS.items():
            with self.subTest(config=name):
                config, _, duplicate_errors = load_config(
                    str(ROOT / "configs" / "tsc" / f"{name}.yml")
                )
                self.assertEqual(duplicate_errors, [])
                world = config["world"]
                self.assertTrue(world["only_signal_control"])
                self.assertTrue(world["disable_route_guidance"])
                self.assertTrue(world["disable_reroute"])
                self.assertTrue(world["disable_dynamic_assignment"])
                self.assertFalse(world["behavior_reward"]["enabled"])
                self.assertFalse(world["behavior_data"]["enabled"])
                self.assertFalse(world["behavior_state"]["enabled"])
                self.assertEqual(config["trainer"]["episodes"], episodes)
                h17 = config["redesign_h17"]
                self.assertEqual(h17["phase_behavior_residual"], candidate)
                self.assertEqual(h17["behavior_input"], candidate)
                self.assertFalse(h17["critic_behavior_input"])
                for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
                    self.assertFalse(h17[field])

    def test_sources_have_no_route_future_reward_or_simulator_mutation(self):
        source = (
            (ROOT / "agent/shared_phase_behavior_residual_ppo.py").read_text(encoding="utf-8")
            + (ROOT / "utils/behavior/phase_vtype_provider.py").read_text(encoding="utf-8")
        )
        for token in (
            "setRoute(",
            "rerouteTraveltime(",
            "changeTarget(",
            "vehicle.add(",
            "vehicle.remove(",
            "simulationStep(",
            "future_reward",
            "return_target",
            "route_choice",
        ):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
