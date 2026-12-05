import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from agent.dbh_ppo_v2 import (
    LaneCountFiLMPPOActor,
    LaneCountFiLMPPOCritic,
    reliability_aware_behavior_context,
)
from agent.ppo import PPOActor, PPOCritic
from agent.shared_dbh_online_vtype_ppo import SharedDBHOnlineVTypeFiLMPPOAgent
from agent.shared_dbh_ppo import SharedDBHFiLMPPOAgent
from common.utils import load_config
from scripts.run_dbh_h9_jobs import NETWORK, build_jobs
from utils.behavior.online_vtype_provider import OnlineVTypeBehaviorProvider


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


def fake_world(vehicles_by_lane, types_by_vehicle):
    intersection = SimpleNamespace(
        id="I0",
        in_roads=["incoming"],
        out_roads=["outgoing"],
        road_lane_mapping={"incoming": ["in_0", "in_1"], "outgoing": ["out_0"]},
    )
    engine = SimpleNamespace(
        lane=FakeLaneAPI(vehicles_by_lane),
        vehicle=FakeVehicleAPI(types_by_vehicle),
    )
    return SimpleNamespace(id2intersection={"I0": intersection}, eng=engine)


class H9OnlineProviderTest(unittest.TestCase):
    def test_current_incoming_lane_composition_and_entropy(self):
        world = fake_world(
            {"in_0": ["c", "a1"], "in_1": ["n", "a2"], "out_0": ["ignored"]},
            {
                "c": "behavior_calm",
                "n": "behavior_neutral",
                "a1": "behavior_aggressive",
                "a2": "behavior_aggressive",
                "ignored": "behavior_calm",
            },
        )
        provider = OnlineVTypeBehaviorProvider(world)
        value = provider.get_behavior("I0", 10.0)
        self.assertAlmostEqual(value["calm_share"], 0.25)
        self.assertAlmostEqual(value["neutral_share"], 0.25)
        self.assertAlmostEqual(value["aggressive_share"], 0.5)
        expected_entropy = -(0.25 * math.log(0.25) * 2 + 0.5 * math.log(0.5))
        self.assertAlmostEqual(value["behavior_entropy"], expected_entropy)
        self.assertEqual(value["trip_count"], 4)
        self.assertFalse(value["is_default"])
        self.assertEqual(
            world.eng.lane.calls,
            [("getLastStepVehicleIDs", "in_0"), ("getLastStepVehicleIDs", "in_1")],
        )
        self.assertNotIn(("getLastStepVehicleIDs", "out_0"), world.eng.lane.calls)
        snapshot = provider.snapshot()
        self.assertTrue(snapshot["all_queries_reconciled"])
        self.assertEqual(snapshot["reconciliation_checks"], 1)
        self.assertEqual(snapshot["reconciliation_failures"], 0)

    def test_empty_lanes_use_exact_uniform_unobserved_fallback(self):
        provider = OnlineVTypeBehaviorProvider(fake_world({}, {}))
        value = provider.get_behavior("I0", 0.0)
        self.assertEqual(value["trip_count"], 0)
        self.assertTrue(value["is_default"])
        self.assertFalse(value["valid"])
        context = reliability_aware_behavior_context(value, max_trip_count=20.0)
        self.assertEqual(context[4], 0.0)
        self.assertEqual(context[5], 0.0)
        self.assertAlmostEqual(float(context[0]), 1.0 / 3.0, places=7)

    def test_unknown_vtype_fails_closed_and_is_audited(self):
        world = fake_world({"in_0": ["x"]}, {"x": "unmapped_type"})
        provider = OnlineVTypeBehaviorProvider(world, strict_unknown_types=True)
        with self.assertRaises(ValueError):
            provider.get_behavior("I0", 1.0)
        self.assertEqual(provider.snapshot()["unknown_type_counts"], {"unmapped_type": 1})

    def test_provider_exposes_only_read_calls(self):
        world = fake_world({"in_0": ["c"]}, {"c": "behavior_calm"})
        provider = OnlineVTypeBehaviorProvider(world)
        provider.get_behavior("I0", 1.0)
        all_calls = world.eng.lane.calls + world.eng.vehicle.calls
        self.assertTrue(all(call[0].startswith("get") for call in all_calls))


class H9ArchitectureTest(unittest.TestCase):
    def test_h9_reuses_h6_agent_and_identity_initialized_networks(self):
        self.assertTrue(issubclass(SharedDBHOnlineVTypeFiLMPPOAgent, SharedDBHFiLMPPOAgent))
        torch.manual_seed(171)
        baseline_actor = PPOActor(4, 2, 8, 8)
        baseline_critic = PPOCritic(4, 8, 8)
        actor = LaneCountFiLMPPOActor(4, 6, 2, 8, 8, 0.25)
        critic = LaneCountFiLMPPOCritic(4, 6, 8, 8, 0.25)
        for name in ("fc1", "fc2", "out"):
            getattr(actor, name).load_state_dict(getattr(baseline_actor, name).state_dict())
            getattr(critic, name).load_state_dict(getattr(baseline_critic, name).state_dict())
        control = torch.randn(5, 4)
        behavior = torch.randn(5, 6)
        behavior[:, 4] = torch.linspace(0.0, 1.0, 5)
        full = torch.cat([control, behavior], dim=1)
        torch.testing.assert_close(actor(full), baseline_actor(control))
        torch.testing.assert_close(critic(full), baseline_critic(control))

    def test_fallback_remains_exact_after_film_parameters_change(self):
        actor = LaneCountFiLMPPOActor(4, 6, 2, 8, 8, 0.25)
        critic = LaneCountFiLMPPOCritic(4, 6, 8, 8, 0.25)
        with torch.no_grad():
            actor.film.weight.fill_(0.2)
            actor.film.bias.fill_(0.1)
            critic.film.weight.fill_(0.2)
            critic.film.bias.fill_(0.1)
        control = torch.randn(3, 4)
        fallback = torch.tensor(
            [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 0.0, 0.0]]
        ).repeat(3, 1)
        full = torch.cat([control, fallback], dim=1)
        actor_base = actor.out(torch.relu(actor.fc2(torch.relu(actor.fc1(control)))))
        critic_base = critic.out(torch.relu(critic.fc2(torch.relu(critic.fc1(control)))))
        torch.testing.assert_close(actor(full), actor_base, rtol=0.0, atol=0.0)
        torch.testing.assert_close(critic(full), critic_base, rtol=0.0, atol=0.0)


class H9ConfigAndMatrixTest(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h9_shared_ppo_lc": (1, False),
        "smoke_redesign_h9_shared_dbh_online_vtype_film_ppo": (1, True),
        "exp_redesign_h9_shared_ppo_lc": (50, False),
        "exp_redesign_h9_shared_dbh_online_vtype_film_ppo": (50, True),
        "confirm_redesign_h9_shared_ppo_lc": (200, False),
        "confirm_redesign_h9_shared_dbh_online_vtype_film_ppo": (200, True),
    }

    def test_configs_preserve_frozen_boundaries(self):
        for name, (episodes, behavior_state) in self.CONFIGS.items():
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
                self.assertEqual(world["behavior_state"]["enabled"], behavior_state)
                self.assertEqual(config["trainer"]["episodes"], episodes)
                h9 = config["redesign_h9"]
                self.assertTrue(h9["controlled_upper_bound"])
                self.assertFalse(h9["deployable_method_claim"])
                self.assertFalse(h9["future_data_allowed"])
                self.assertFalse(h9["state_mutation_allowed"])
                for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
                    self.assertFalse(h9[field])

    def test_frozen_job_matrices_and_typed_network(self):
        smoke, _ = build_jobs(ROOT, "smoke")
        screen, _ = build_jobs(ROOT, "screen")
        confirm, _ = build_jobs(ROOT, "confirm")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(screen), 6)
        self.assertEqual(len(confirm), 6)
        self.assertEqual({int(row["seed"]) for row in screen}, {171, 172, 173})
        self.assertEqual({int(row["seed"]) for row in confirm}, {181, 182, 183})
        self.assertTrue(all(row["network"] == NETWORK for row in smoke + screen + confirm))
        self.assertEqual(
            {row["method"] for row in screen},
            {"Shared-PPO-LC", "Shared-DBH-OnlineVType-FiLM-PPO"},
        )


if __name__ == "__main__":
    unittest.main()
