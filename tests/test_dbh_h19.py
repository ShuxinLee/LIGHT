from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from agent.ppo import PPOActor, PPOCritic
from agent.shared_bcps_ppo import BCPSActor, H19ControlOnlyCritic
from common.utils import load_config
from utils.behavior.phase_service_provider import PhaseServiceProvider


ROOT = Path(__file__).resolve().parents[1]


class LaneAPI:
    def __init__(self):
        self.calls = []
        self.vehicles = {"l0": ["c", "a"], "l1": ["n"], "l2": ["a2"]}
        self.halts = {"l0": 1, "l1": 1, "l2": 0}

    def getLastStepVehicleIDs(self, lane):
        self.calls.append(("getLastStepVehicleIDs", lane))
        return self.vehicles.get(lane, [])

    def getLastStepHaltingNumber(self, lane):
        self.calls.append(("getLastStepHaltingNumber", lane))
        return self.halts.get(lane, 0)


class VehicleAPI:
    def __init__(self):
        self.calls = []
        self.types = {"c": "behavior_calm", "n": "behavior_neutral",
                      "a": "behavior_aggressive", "a2": "behavior_aggressive"}

    def getTypeID(self, vehicle):
        self.calls.append(("getTypeID", vehicle))
        return self.types[vehicle]


def provider(mode):
    inter = SimpleNamespace(id="I0", phases=[0, 1], phase_available_lanelinks=[
        [("l0", "o0"), ("l1", "o1")], [("l2", "o2")]
    ])
    lane, vehicle = LaneAPI(), VehicleAPI()
    world = SimpleNamespace(eng=SimpleNamespace(lane=lane, vehicle=vehicle))
    return PhaseServiceProvider(world, inter, mode=mode), lane, vehicle


class H19ProviderTests(unittest.TestCase):
    def test_aligned_features_are_finite_and_compositional(self):
        item, _, _ = provider("aligned")
        value = item.get_features()
        self.assertEqual(value.shape, (2, 7))
        np.testing.assert_allclose(value[:, 2:5].sum(axis=1), 1.0)
        self.assertTrue(np.all((value[:, 5] >= 0) & (value[:, 5] <= 1)))

    def test_traffic_control_zeros_only_behavior_fields(self):
        aligned, _, _ = provider("aligned")
        traffic, _, _ = provider("traffic_only")
        first, second = aligned.get_features(), traffic.get_features()
        np.testing.assert_allclose(first[:, :2], second[:, :2])
        np.testing.assert_allclose(first[:, 6], second[:, 6])
        self.assertTrue(np.array_equal(second[:, 2:6], np.zeros((2, 4))))

    def test_shuffle_preserves_marginals_and_changes_alignment(self):
        aligned, _, _ = provider("aligned")
        shuffled, _, _ = provider("shuffled")
        first, second = aligned.get_features(), shuffled.get_features()
        np.testing.assert_allclose(np.sort(first[:, 2:6], axis=0), np.sort(second[:, 2:6], axis=0))
        self.assertFalse(np.array_equal(first[:, 2:6], second[:, 2:6]))
        self.assertEqual(shuffled.snapshot()["shuffled_changed_query_count"], 1)

    def test_provider_uses_read_calls_only(self):
        item, lane, vehicle = provider("aligned")
        item.get_features()
        self.assertTrue(all(call[0].startswith("get") for call in lane.calls + vehicle.calls))


class H19ArchitectureTests(unittest.TestCase):
    def test_exact_h4_initialization(self):
        torch.manual_seed(19)
        base_actor, base_critic = PPOActor(5, 2, 8, 8), PPOCritic(5, 8, 8)
        actor, critic = BCPSActor(5, 2, 8, 8), H19ControlOnlyCritic(5, 2, 8, 8)
        actor.load_state_dict({**actor.state_dict(), **base_actor.state_dict()})
        critic.load_state_dict(base_critic.state_dict())
        control, service = torch.randn(6, 5), torch.randn(6, 14)
        state = torch.cat([control, service], dim=1)
        self.assertTrue(torch.equal(actor(state, False), base_actor(control, False)))
        self.assertTrue(torch.equal(critic(state, False), base_critic(control, False)))

    def test_zero_output_has_gradient_and_residual_is_bounded(self):
        actor = BCPSActor(5, 2, 8, 8)
        state = torch.randn(20, 19)
        actor(state, True)[:, 0].mean().backward()
        self.assertGreater(float(actor.service_out.weight.grad.abs().sum()), 0)
        with torch.no_grad():
            actor.service_out.weight.fill_(100)
            residual_bound = actor(state, False) - PPOActor._forward(actor, state[:, :5])
        self.assertLessEqual(float(residual_bound.abs().max()), 0.250001)


class H19BoundaryTests(unittest.TestCase):
    def test_all_smoke_configs_preserve_boundaries(self):
        for name in ("smoke_h19_base", "smoke_h19_phase_service", "smoke_h19_bcps", "smoke_h19_bcps_shuffled"):
            config, _, errors = load_config(str(ROOT / "configs" / "tsc" / f"{name}.yml"))
            self.assertEqual(errors, [])
            self.assertEqual(config["trainer"]["episodes"], 1)
            self.assertEqual(config["trainer"]["steps"], 300)
            self.assertTrue(config["world"]["only_signal_control"])
            self.assertTrue(config["world"]["disable_route_guidance"])
            self.assertTrue(config["world"]["disable_reroute"])
            self.assertTrue(config["world"]["disable_dynamic_assignment"])
            self.assertFalse(config["world"]["behavior_reward"]["enabled"])
            for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
                self.assertFalse(config["redesign_h19"][field])


if __name__ == "__main__":
    unittest.main()
