from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from utils.traffic.network_predictive_control_recovery1 import (
    NetworkPlanner, NetworkSnapshot, NetworkTopology, PlannerSettings, reward_cost,
    projected_reward_cost,
)


def fixture() -> tuple[NetworkPlanner, NetworkSnapshot]:
    settings = PlannerSettings(10, 3, 1, 3.0, 7.5, 0.1,
        {"calm": 3.0, "neutral": 2.6, "aggressive": 2.4},
        {"calm": 1.0, "neutral": 0.9, "aggressive": 0.8}, {})
    allowed = np.zeros((2, 2, 3))
    allowed[0, 0, 0] = allowed[0, 1, 1] = allowed[1, 0, 2] = 1
    topology = NetworkTopology(
        ("a", "b", "c", "exit"), ("north", "south"), (2, 1),
        np.array([0, 0, 1, -1]), np.array([0, 1, 2]), np.array([2, 2, 3]),
        np.array([0, 0, 1]), allowed, np.array([30, 30, 10, 30], dtype=float),
        np.array([5, 5, 5, 5]), np.array([[.5, .5, 0, 0], [0, 0, 1, 0]]),
        np.array([[1, 1, 0, 0], [0, 0, 1, 0]]),
        np.array([[0, 0, 1, 0], [0, 0, 0, 1]]),
    )
    state = NetworkSnapshot(
        np.array([8, 6, 4, 0], dtype=float), np.array([8, 6, 4, 0], dtype=float),
        np.zeros((31, 4)), np.ones(3), np.full(4, 2.6), np.full(4, .9),
        np.zeros(2, dtype=int), np.full(2, 10.0), {},
    )
    return NetworkPlanner(topology, settings), state


class NetworkControlTests(unittest.TestCase):
    def test_reward_adapter_exact_at_observation_despite_distinct_physical_state(self) -> None:
        model, state = fixture()
        reward_q = np.array([7, 5, 3, 0], dtype=float)
        reward_n = np.array([7, 5, 3, 0], dtype=float)
        adapted = replace(state, reward_queue=reward_q, reward_occupancy=reward_n)
        model.validate_snapshot(adapted)
        self.assertEqual(projected_reward_cost(model.topology, adapted, state.queue, state.occupancy),
                         reward_cost(model.topology, reward_q, reward_n))
        self.assertNotEqual(projected_reward_cost(model.topology, adapted, state.queue, state.occupancy),
                            reward_cost(model.topology, state.queue, state.occupancy))

    def test_reward_adapter_rejects_incomplete_or_impossible_observation(self) -> None:
        model, state = fixture()
        with self.assertRaises(ValueError):
            model.plan(replace(state, reward_queue=state.queue))
        with self.assertRaises(ValueError):
            model.plan(replace(state, reward_queue=state.queue + 1, reward_occupancy=state.occupancy))

    def test_scheme_a_reward_algebra(self) -> None:
        model, state = fixture()
        expected = 7 + 10 / 3 + 4 + 4 / 2
        self.assertAlmostEqual(reward_cost(model.topology, state.queue, state.occupancy), expected)

    def test_conservation_and_finite_storage(self) -> None:
        model, state = fixture()
        outcome = model.rollout(state, np.zeros((3, 2), dtype=int))
        self.assertLess(outcome.conservation_error, 1e-10)
        self.assertLess(outcome.capacity_excess, 1e-10)
        self.assertTrue(np.all(outcome.queue >= -1e-10))
        self.assertTrue(np.all(outcome.occupancy >= -1e-10))

    def test_initial_overfull_storage_is_not_artificially_deleted(self) -> None:
        model, state = fixture()
        values = np.array([8, 6, 12, 0], dtype=float)
        state = replace(state, queue=values, occupancy=values)
        outcome = model.rollout(state, np.zeros((3, 2), dtype=int))
        self.assertLess(outcome.conservation_error, 1e-10)
        self.assertLess(outcome.capacity_excess, 1e-10)

    def test_shared_receiver_limits_total_not_each_movement(self) -> None:
        model, state = fixture()
        allowed = model.topology.allowed.copy()
        allowed[0, 0, 1] = 1
        model = NetworkPlanner(replace(model.topology, allowed=allowed), model.settings)
        outcome = model.rollout(state, np.zeros((3, 2), dtype=int))
        self.assertLess(outcome.capacity_excess, 1e-10)
        self.assertLess(outcome.conservation_error, 1e-10)

    def test_delayed_arrivals_are_reserved_once(self) -> None:
        model, state = fixture()
        arrivals, occupancy = state.arrivals.copy(), state.occupancy.copy()
        occupancy[0] += 2
        arrivals[4, 0] = 2
        state = replace(state, arrivals=arrivals, occupancy=occupancy)
        outcome = model.rollout(state, np.zeros((3, 2), dtype=int))
        self.assertLess(outcome.conservation_error, 1e-10)
        self.assertGreaterEqual(float(outcome.occupancy.sum()) + outcome.exited, 20 - 1e-10)

    def test_rejects_added_future_demand_disguised_as_arrivals(self) -> None:
        model, state = fixture()
        arrivals = state.arrivals.copy()
        arrivals[0, 0] = 1
        with self.assertRaises(ValueError):
            model.plan(replace(state, arrivals=arrivals))

    def test_behavior_neutral_equivalence(self) -> None:
        model, state = fixture()
        actions, info = model.plan(state)
        clone = replace(state, headway=np.full(4, 2.6), startup=np.full(4, .9))
        other, other_info = model.plan(clone)
        np.testing.assert_array_equal(actions, other)
        self.assertEqual(info, other_info)

    def test_service_parameters_affect_rollout_not_action_definition(self) -> None:
        model, state = fixture()
        plan = np.zeros((3, 2), dtype=int)
        slow = replace(state, headway=np.full(4, 3.0))
        fast = replace(state, headway=np.full(4, 2.4))
        self.assertNotAlmostEqual(model.rollout(slow, plan).cost, model.rollout(fast, plan).cost)
        self.assertEqual(model.plan(slow)[0].shape, (2,))

    def test_yellow_and_startup_loss_reduce_early_service(self) -> None:
        model, state = fixture()
        continued = model.rollout(state, np.zeros((3, 2), dtype=int))
        newly_started = model.rollout(replace(state, green_age=np.full(2, -3.0)), np.zeros((3, 2), dtype=int))
        self.assertGreater(newly_started.cost, continued.cost)

    def test_input_arrays_immutable_and_registered_budget_bounded(self) -> None:
        model, state = fixture()
        before = [a.copy() for a in (state.queue, state.occupancy, state.arrivals, state.turn_share)]
        actions, info = model.plan(state)
        for original, saved in zip((state.queue, state.occupancy, state.arrivals, state.turn_share), before):
            np.testing.assert_array_equal(original, saved)
        model.validate_actions(actions)
        self.assertLessEqual(info["planned_cost"], info["initial_cost"] + 1e-9)
        self.assertEqual(info["evaluations"], 4)
        self.assertFalse(info["global_optimality_claim"])

    def test_invalid_action_and_duplicate_lane_rejected(self) -> None:
        model, state = fixture()
        with self.assertRaises(ValueError):
            model.plan(replace(state, current_actions=np.array([2, 0])))
        with self.assertRaises(ValueError):
            NetworkPlanner(replace(model.topology, lane_ids=("a", "a", "c", "exit")), model.settings)

    def test_double_counted_lane_service_rejected(self) -> None:
        model, state = fixture()
        topology = replace(model.topology, source=np.array([0, 0, 2]))
        with self.assertRaises(ValueError):
            NetworkPlanner(topology, model.settings).plan(state)


if __name__ == "__main__":
    unittest.main()
