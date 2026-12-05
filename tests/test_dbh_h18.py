from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agent.ppo import PPOActor, PPOCritic, _RolloutBuffer
from agent.behavior_queue_dynamics_ppo import (
    BehaviorQueueDynamicsPPOAgent, QueueDynamicsActor, QueueDynamicsCritic,
    chosen_action_loss, fit_dynamics,
)
from utils.behavior.action_queue_provider import ActionQueueProvider
from scripts.run_dbh_h18_smoke import audit, resolve_output_dir
from scripts.audit_dbh_h18_smoke import final_test_metrics


class LaneAPI:
    def __init__(self) -> None:
        self.ids = {"a": ["c", "n"], "b": ["x", "y"], "o": []}
        self.queues = {"a": 1, "b": 2, "o": 0}
        self.calls = []

    def getLastStepVehicleNumber(self, lane: str) -> int:
        self.calls.append("getLastStepVehicleNumber")
        return len(self.ids[lane])

    def getLastStepHaltingNumber(self, lane: str) -> int:
        self.calls.append("getLastStepHaltingNumber")
        return self.queues[lane]

    def getLastStepVehicleIDs(self, lane: str) -> list:
        self.calls.append("getLastStepVehicleIDs")
        return self.ids[lane]


class VehicleAPI:
    def __init__(self) -> None:
        self.labels = {"c": "behavior_calm", "n": "behavior_neutral", "x": "behavior_aggressive", "y": "behavior_aggressive"}
        self.calls = []

    def getTypeID(self, vehicle: str) -> str:
        self.calls.append(vehicle)
        return self.labels[vehicle]


def provider(mode: str = "behavior") -> ActionQueueProvider:
    time = SimpleNamespace(value=10.0)
    world = SimpleNamespace(eng=SimpleNamespace(
        lane=LaneAPI(), vehicle=VehicleAPI(), simulation=SimpleNamespace(getTime=lambda: time.value),
    ), clock=time)
    inter = SimpleNamespace(id="I0", phases=[0, 1], phase_available_lanelinks=[[("a", "o")], [("b", "o")]])
    return ActionQueueProvider(world, inter, mode=mode)


def states(n: int = 24) -> torch.Tensor:
    torch.manual_seed(1801)
    x = torch.rand(n, 24)
    phase = x[:, 2:].reshape(n, 2, 11)
    phase[:, 1, 1] = phase[:, 0, 1]
    return x


class ProviderTests(unittest.TestCase):
    def test_action_alignment(self) -> None:
        p = provider()
        x = p.observe(0)
        self.assertEqual(x.shape, (2, 11))
        np.testing.assert_allclose(x[:, 7:], [[0.5, 0.5, 0, 1], [0, 0, 1, 1]])
        np.testing.assert_allclose(x[:, 1], [3 / 20, 3 / 20])
        self.assertAlmostEqual(p.queue_target(), 3 / 20)

    def test_count_control_never_reads_types(self) -> None:
        p = provider("count")
        self.assertTrue(np.array_equal(p.observe(1)[:, 7:], np.zeros((2, 4))))
        self.assertEqual(p.world.eng.vehicle.calls, [])
        self.assertNotIn("getLastStepVehicleIDs", p.world.eng.lane.calls)

    def test_shuffled_preserves_traffic_and_global_composition(self) -> None:
        a, b = provider("behavior"), provider("shuffled")
        xa, xb = a.observe(0), b.observe(0)
        np.testing.assert_array_equal(xa[:, :7], xb[:, :7])
        self.assertEqual(a.last_diagnostics["label_counts"], b.last_diagnostics["label_counts"])
        self.assertGreater(b.last_diagnostics["changed_labels"], 0)
        self.assertFalse(np.array_equal(xa[:, 7:10], xb[:, 7:10]))

    def test_permutation_is_deterministic_without_global_rng_changes(self) -> None:
        p = provider("shuffled")
        np.random.seed(19)
        before = np.random.get_state()
        a = p.observe(0)
        b = p.observe(0)
        after = np.random.get_state()
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_empty_behavior_is_zero(self) -> None:
        p = provider()
        p.world.eng.lane.ids = {"a": [], "b": [], "o": []}
        p.world.eng.lane.queues = {"a": 0, "b": 0, "o": 0}
        self.assertTrue(np.array_equal(p.observe(0)[:, 7:], np.zeros((2, 4))))

    def test_unknown_type_fails_closed(self) -> None:
        p = provider()
        p.world.eng.vehicle.labels["c"] = "unknown"
        with self.assertRaises(ValueError):
            p.observe(0)

    def test_nonfinite_and_invalid_counts_rejected(self) -> None:
        for value in [float("nan"), -1, 20]:
            p = provider()
            p.world.eng.lane.queues["a"] = value
            with self.assertRaises(ValueError):
                p.observe(0)

    def test_no_simulator_mutation(self) -> None:
        p = provider()
        old = deepcopy(p.world.eng.lane.ids)
        p.observe(0)
        p.queue_target()
        self.assertEqual(old, p.world.eng.lane.ids)
        self.assertTrue(all(name.startswith("get") for name in p.world.eng.lane.calls))


class ModelTests(unittest.TestCase):
    def test_exact_h4_actor_and_critic_at_initialization(self) -> None:
        x = states()
        base = PPOActor(2, 2, 8, 8)
        critic_base = PPOCritic(2, 8, 8)
        actor = QueueDynamicsActor(2, 2, 8, 8)
        critic = QueueDynamicsCritic(2, 8, 8)
        for name in ("fc1", "fc2", "out"):
            getattr(actor, name).load_state_dict(getattr(base, name).state_dict())
        critic.load_state_dict(critic_base.state_dict())
        self.assertTrue(torch.equal(actor(x), base(x[:, :2])))
        self.assertTrue(torch.equal(critic(x), critic_base(x[:, :2])))

    def test_critic_ignores_behavior(self) -> None:
        x, critic = states(), QueueDynamicsCritic(2, 8, 8)
        y = x.clone()
        y[:, 2:] += 100
        self.assertTrue(torch.equal(critic(x), critic(y)))

    def test_future_targets_are_not_forward_inputs(self) -> None:
        x, actor = states(), QueueDynamicsActor(2, 2, 8, 8)
        before = actor(x).detach().clone()
        chosen_action_loss(actor.forecast(x), torch.zeros(len(x), dtype=torch.long), torch.ones(len(x)) * 20)
        self.assertTrue(torch.equal(before, actor(x)))

    def test_supervise_chosen_action_only(self) -> None:
        predictions = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        chosen_action_loss(predictions, torch.tensor([0, 1]), torch.zeros(2)).backward()
        self.assertEqual(float(predictions.grad[0, 1]), 0)
        self.assertEqual(float(predictions.grad[1, 0]), 0)

    def test_policy_gradients_do_not_manipulate_forecasts(self) -> None:
        actor, x = QueueDynamicsActor(2, 2, 8, 8), states()
        actor.action_samples.fill_(30)
        actor(x).sum().backward()
        self.assertTrue(all(p.grad is None for p in actor.predictor.parameters()))
        self.assertTrue(any(p.grad is not None for p in actor.control_parameters()))

    def test_supervised_updates_do_not_modify_base_actor(self) -> None:
        actor, x = QueueDynamicsActor(2, 2, 8, 8), states()
        old = [p.detach().clone() for p in actor.control_parameters()]
        opt = torch.optim.Adam(actor.predictor.parameters(), lr=0.001)
        d = fit_dynamics(actor, opt, x, torch.arange(len(x)) % 2, torch.zeros(len(x)))
        self.assertTrue(d["update_accepted"])
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(old, actor.control_parameters())))
        self.assertEqual(int(actor.action_samples.sum()), len(x))

    def test_bias_is_bounded_and_unsupported_actions_are_zero(self) -> None:
        actor, x = QueueDynamicsActor(2, 2, 8, 8), states()
        with torch.no_grad():
            actor.predictor[-1].weight.fill_(100)
        self.assertEqual(float(actor.forecast_bias(x).abs().max()), 0)
        actor.action_samples.fill_(100)
        self.assertLessEqual(float(actor.forecast_bias(x).abs().max()), 0.25)

    def test_kl_rejection_restores_predictor_optimizer_and_support(self) -> None:
        actor, x = QueueDynamicsActor(2, 2, 8, 8, min_action_samples=1), states(60)
        opt = torch.optim.Adam(actor.predictor.parameters(), lr=2)
        before = deepcopy(actor.state_dict())
        d = fit_dynamics(actor, opt, x, torch.arange(len(x)) % 2, torch.arange(len(x)).float(), max_kl=0)
        self.assertFalse(d["update_accepted"])
        self.assertTrue(all(torch.equal(value, actor.state_dict()[key]) for key, value in before.items()))
        self.assertEqual(opt.state_dict()["state"], {})

    def test_checkpoint_contains_forecaster_and_support(self) -> None:
        actor = QueueDynamicsActor(2, 2, 8, 8)
        actor.action_samples.fill_(100)
        other = QueueDynamicsActor(2, 2, 8, 8)
        other.load_state_dict(actor.state_dict())
        self.assertTrue(torch.equal(actor(states()), other(states())))

    def test_exception_restores_nonempty_adam_state(self) -> None:
        actor, x = QueueDynamicsActor(2, 2, 8, 8), states()
        opt = torch.optim.Adam(actor.predictor.parameters(), lr=0.001)
        actions, targets = torch.arange(len(x)) % 2, torch.zeros(len(x))
        fit_dynamics(actor, opt, x, actions, targets)
        previous = deepcopy(actor.state_dict())
        previous_opt = deepcopy(opt.state_dict())
        original_step = opt.step
        def broken_step(*args, **kwargs):
            original_step(*args, **kwargs)
            raise RuntimeError("injected optimizer failure")
        with patch.object(opt, "step", side_effect=broken_step):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                fit_dynamics(actor, opt, x, actions, targets)
        self.assertTrue(all(torch.equal(v, actor.state_dict()[k]) for k, v in previous.items()))
        self.assertEqual(previous_opt["param_groups"], opt.state_dict()["param_groups"])
        for key, values in previous_opt["state"].items():
            for field, value in values.items():
                self.assertTrue(torch.equal(value, opt.state_dict()["state"][key][field]))

    def test_invalid_labels_and_dimensions_rejected(self) -> None:
        actor = QueueDynamicsActor(2, 2, 8, 8)
        with self.assertRaises(ValueError):
            actor(torch.zeros(1, 23))
        with self.assertRaises(ValueError):
            chosen_action_loss(torch.ones(2, 2), torch.tensor([0, 2]), torch.ones(2))
        with self.assertRaises(ValueError):
            chosen_action_loss(torch.ones(2, 2), torch.tensor([0, 1]), torch.tensor([float("nan"), 1.]))


def fake_agent() -> BehaviorQueueDynamicsPPOAgent:
    a = BehaviorQueueDynamicsPPOAgent.__new__(BehaviorQueueDynamicsPPOAgent)
    a.provider = provider()
    a.world = a.provider.world
    a.phase, a.control_dim, a.side_dim = False, 2, 22
    a.mode, a.device = "behavior", torch.device("cpu")
    a.action_space = SimpleNamespace(n=2)
    a._cached_state = a._cached_time = a._cached_phase = None
    a._queue_targets, a.reward_scale = [], 1.
    a.buffer = _RolloutBuffer(4)
    a.actor = QueueDynamicsActor(2, 2, 8, 8, min_action_samples=1)
    a.critic = QueueDynamicsCritic(2, 8, 8)
    a.actor_opt = torch.optim.Adam(a.actor.control_parameters(), lr=0.001)
    a.critic_opt = torch.optim.Adam(a.critic.parameters(), lr=0.001)
    a.predictor_opt = torch.optim.Adam(a.actor.predictor.parameters(), lr=0.001)
    a._shared_leader, a._linked_agents, a._shared_link_complete = a, [a], True
    a.epsilon, a.epsilon_min, a.epsilon_decay = 0., 0., 1.
    a.gamma, a.gae_lambda, a.batch_size, a.ppo_epochs = .99, .95, 4, 1
    a.clip_range, a.entropy_coef, a.value_coef, a.grad_clip = .2, .01, .5, 1.
    a._dynamics_updates = 0
    return a


class IntegrationTests(unittest.TestCase):
    def test_cache_prevents_requery_for_action_probability(self) -> None:
        a = fake_agent()
        x = a._build_feature([[2, 2]], [0])
        calls = len(a.world.eng.vehicle.calls)
        self.assertTrue(np.array_equal(a._build_feature([[2, 2]], [0]), x))
        self.assertEqual(len(a.world.eng.vehicle.calls), calls)

    def test_target_time_must_follow_action(self) -> None:
        a = fake_agent()
        a._build_feature([[2, 2]], [0])
        with self.assertRaises(ValueError):
            a.remember([[2, 2]], [0], [0], [[.5, .5]], [-1], [[2, 2]], [0], False, "k")

    def test_ppo_rollout_keeps_targets_separate_and_trains(self) -> None:
        a = fake_agent()
        for index in range(4):
            x = a._build_feature([[2, 2]], [0])
            prob = torch.softmax(a.actor(torch.tensor(x), train=False), dim=1)
            a.world.clock.value += 10
            a.remember([[2, 2]], [0], [index % 2], prob, [-1], [[2, 2]], [0], index == 3, str(index))
            np.testing.assert_array_equal(a.buffer.s[-1], x[0])
            self.assertEqual(a.buffer.r[-1], -1)
        self.assertEqual(len(a._queue_targets), 4)
        self.assertTrue(np.isfinite(a.train()))
        self.assertEqual(len(a.buffer), 0)
        self.assertEqual(a._queue_targets, [])
        self.assertEqual(a._dynamics_updates, 1)

    def test_all_smoke_configs_have_bounded_budget_and_invariants(self) -> None:
        for mode in ("base", "count", "behavior", "shuffled"):
            result = audit(mode)
            self.assertEqual(result["status"], "PASS")
            self.assertFalse(result["long_training_enabled"])

    def test_frozen_h17_analyzer_unmodified(self) -> None:
        import hashlib
        root = Path(__file__).resolve().parents[1]
        value = hashlib.sha256((root / "scripts/summarize_dbh_h17.py").read_bytes()).hexdigest().upper()
        self.assertEqual(value, "B850CF512AD370F51E668D5BD7D20AF967801B10B8C3A533667F8AB9332CB46F")

    def test_output_directory_uses_existing_logger_mapping(self) -> None:
        path = resolve_output_dir("count", "unit_test_no_directory_created")
        self.assertIn("sumo_smoke_redesign_h18_count", path.parts)
        self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            resolve_output_dir("count", "../escape")

    def test_final_endpoint_not_training_metrics(self) -> None:
        train = "step:300/300, queue:2, delay:3, throughput:4\n"
        final = "Final Travel Time is 100, mean rewards: -2, queue: 8, delay: 0.2, throughput: 9\n"
        self.assertEqual(final_test_metrics(train + final)["queue"], 8)
        with self.assertRaises(ValueError):
            final_test_metrics(train)
        with self.assertRaises(ValueError):
            final_test_metrics(final + final)


if __name__ == "__main__":
    unittest.main()
