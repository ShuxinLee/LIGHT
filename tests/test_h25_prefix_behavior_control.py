from collections import deque
from dataclasses import replace
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from tests.test_h24_network_predictive_control_recovery1 import fixture
from utils.traffic.prefix_behavior_network_control import (
    PrefixPlanner, PrefixSnapshot, append_cohort, consume_prefix, neutralize, service_potential,
    PrefixLiveModel,
)


def prefix_fixture():
    base, state = fixture()
    prefix = PrefixSnapshot(**state.__dict__,
        cohorts=tuple((("neutral", float(q)),) if q else () for q in state.queue))
    return base, PrefixPlanner(base.topology, base.settings), prefix


class PrefixTests(unittest.TestCase):
    def test_current_sensing_order_and_unknown_fallback_without_baseline_type_read(self):
        base, state = fixture()
        physical = replace(state, queue=np.array([3., 0, 0, 0]), occupancy=np.array([3., 0, 0, 0]))
        reads = []
        def kind(v):
            reads.append(v)
            return {"front": "known_fast", "middle": "unknown", "back": "known_calm"}[v]
        engine = SimpleNamespace(
            lane=SimpleNamespace(getLastStepVehicleIDs=lambda lane: ["back", "middle", "front"] if lane == "a" else []),
            vehicle=SimpleNamespace(getSpeed=lambda v: 0., getLanePosition=lambda v: {"front": 99., "middle": 50., "back": 1.}[v], getTypeID=kind))
        live = object.__new__(PrefixLiveModel)
        live.world = SimpleNamespace(eng=engine)
        live.settings = replace(base.settings, type_ids={"known_fast": "aggressive", "known_calm": "calm"})
        live.topology = base.topology
        live.lane_index = {lane: i for i, lane in enumerate(base.topology.lane_ids)}
        live.length = np.full(4, 100.)
        with patch("utils.traffic.network_predictive_control_recovery1.LiveNetworkModel.snapshot", return_value=physical):
            plain = live.snapshot(False)
            self.assertEqual(reads, [])
            self.assertEqual(plain.cohorts[0], (("neutral", 3.),))
            typed = live.snapshot(True)
        self.assertEqual(typed.cohorts[0], (("aggressive", 1.), ("neutral", 1.), ("calm", 1.)))
        self.assertEqual(typed.diagnostics["unknown_current_types"], 1)

    def test_neutral_rollout_and_actions_equal_original(self):
        base, model, state = prefix_fixture()
        for first in (0, 1):
            plan = np.tile([first, 0], (3, 1))
            old, new = base.rollout(state, plan), model.rollout(state, plan)
            self.assertAlmostEqual(old.cost, new.cost, places=10)
            np.testing.assert_allclose(old.queue, new.queue, atol=1e-10, rtol=0)
            np.testing.assert_allclose(old.occupancy, new.occupancy, atol=1e-10, rtol=0)
        old_action, old_info = base.plan(state)
        new_action, new_info = model.plan(state)
        np.testing.assert_array_equal(old_action, new_action)
        self.assertEqual(old_info["evaluations"], new_info["evaluations"])
        self.assertAlmostEqual(old_info["planned_cost"], new_info["planned_cost"], places=10)

    def test_fifo_conserves_styles(self):
        queue = deque([("calm", 1.), ("aggressive", 2.)])
        self.assertEqual(consume_prefix(queue, 1.5), [("calm", 1.), ("aggressive", .5)])
        self.assertEqual(list(queue), [("aggressive", 1.5)])
        append_cohort(queue, "aggressive", 1.)
        self.assertEqual(list(queue), [("aggressive", 2.5)])
        with self.assertRaises(ValueError):
            consume_prefix(queue, 3.)

    def test_queue_order_changes_service_with_same_histogram(self):
        _, model, _ = prefix_fixture()
        h = model.settings.headway_seconds
        self.assertLess(service_potential([("calm", 1), ("aggressive", 1)], 1., h),
                        service_potential([("aggressive", 1), ("calm", 1)], 1., h))

    def test_fractional_time_can_cross_cohort_boundary(self):
        h = {"calm": 3., "aggressive": 2.4}
        self.assertAlmostEqual(service_potential([("calm", .1), ("aggressive", 2)], 1., h),
                               .1 + .7 / 2.4)

    def test_typed_transfers_storage_and_mass(self):
        _, model, state = prefix_fixture()
        typed = replace(state, cohorts=((('aggressive', 8.),), (('calm', 6.),), (('neutral', 4.),), ()))
        before = typed.cohorts
        result = model.rollout(typed, np.zeros((3, 2), dtype=int))
        self.assertLess(result.style_mass_error, 1e-9)
        self.assertLess(result.conservation_error, 1e-9)
        self.assertLess(result.capacity_excess, 1e-9)
        self.assertEqual(typed.cohorts, before)

    def test_typed_arrivals_preserve_neutral_limit_and_no_added_demand(self):
        base, model, state = prefix_fixture()
        n, arrivals = state.occupancy.copy(), state.arrivals.copy()
        n[0] += 2
        arrivals[4, 0] = 2
        typed = replace(state, occupancy=n, arrivals=arrivals,
                        typed_arrivals=((4, 0, "aggressive", 2.),))
        model.validate_snapshot(typed)
        neutral = neutralize(typed)
        plan = np.zeros((3, 2), dtype=int)
        self.assertAlmostEqual(base.rollout(neutral, plan).cost, model.rollout(neutral, plan).cost, places=10)
        with self.assertRaises(ValueError):
            model.validate_snapshot(replace(typed, typed_arrivals=((4, 0, "calm", 3.),)))
        with self.assertRaises(ValueError):
            model.validate_snapshot(replace(typed, occupancy=state.occupancy))

    def test_prefix_mass_validation_and_neutral_fallback(self):
        _, model, state = prefix_fixture()
        with self.assertRaises(ValueError):
            model.validate_snapshot(replace(state, cohorts=((),) * 4))
        with self.assertRaises(ValueError):
            model.validate_snapshot(replace(state, cohorts=((('unknown', 8.),), *state.cohorts[1:])))
        self.assertEqual(neutralize(state).cohorts, state.cohorts)

    def test_leader_startup_not_histogram_average(self):
        _, model, state = prefix_fixture()
        state = replace(state, green_age=np.full(2, -3.0))
        calm = replace(state, cohorts=((('calm', 4.), ('aggressive', 4.)), *state.cohorts[1:]))
        fast = replace(state, cohorts=((('aggressive', 4.), ('calm', 4.)), *state.cohorts[1:]))
        plan = np.zeros((3, 2), dtype=int)
        self.assertLess(model.rollout(calm, plan).first_served[0], model.rollout(fast, plan).first_served[0])

    def test_shared_receiving_constraint(self):
        _, model, state = prefix_fixture()
        allowed = model.topology.allowed.copy()
        allowed[0, 0, 1] = 1
        model = PrefixPlanner(replace(model.topology, allowed=allowed), model.settings)
        result = model.rollout(state, np.zeros((3, 2), dtype=int))
        self.assertLess(result.style_mass_error, 1e-9)
        self.assertLess(result.capacity_excess, 1e-9)
        self.assertLess(result.conservation_error, 1e-9)


if __name__ == "__main__":
    unittest.main()
