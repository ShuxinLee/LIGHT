"""Compare real reward methods on fixtures; no SUMO dynamics are exercised."""
import unittest
from types import SimpleNamespace
import numpy as np
from generator.custom_reward import CustomRewardGenerator
from generator.lane_vehicle import LaneVehicleGenerator
from world.world_sumo import World
from utils.behavior.service_contracts import scheme_a_from_lanes, service_label


class ServiceContractTests(unittest.TestCase):
    def test_reward_replay(self) -> None:
        rng = np.random.default_rng(903)
        for index in range(128):
            roads = {'a': ['a0'], 'b': ['b0', 'b1', 'b2'], 'c': ['c0', 'c1']}
            inter = SimpleNamespace(id='junction', in_roads=['a', 'b'],
                                    out_roads=['c'], road_lane_mapping=roads)
            counts = {lane: float(rng.integers(0, 1000)) for road in roads.values() for lane in road}
            stopped = {lane: float(rng.integers(0, int(count)+1)) for lane, count in counts.items()}
            world = SimpleNamespace(intersections=[inter], get_lane_vehicle_count=lambda: counts)
            pressure = World.get_pressure(world)
            world.get_info = lambda fn: stopped if fn == 'lane_waiting_count' else pressure
            def generator(fn: str, average: str | None) -> LaneVehicleGenerator:
                obj = LaneVehicleGenerator.__new__(LaneVehicleGenerator)
                obj.world, obj.I, obj.lanes = world, inter, [roads['a'], roads['b']]
                obj.fns, obj.average, obj.negative = [fn], average, False
                obj.append_behavior_state, obj.apply_behavior_reward = False, False
                return obj
            obj = CustomRewardGenerator.__new__(CustomRewardGenerator)
            obj.I = inter
            obj._queue_gen = generator('lane_waiting_count', 'all')
            obj._pressure_gen = generator('pressure', None)
            clip = (200., None, 0., 5.)[index % 4]
            obj.scheme_cfg = {'alpha': 1., 'beta': 1., 'clip': clip}
            expected = obj._scheme_a()[0]
            actual = scheme_a_from_lanes([roads['a'], roads['b']], [roads['c']], stopped, counts, clip=clip)
            self.assertAlmostEqual(float(expected), float(actual), delta=1e-5)

    def label(self, **kwargs):
        fields = dict(start=10., end=11., feature_times=[9., 10.], discharge_count=0,
                      green_throughout=True, demand_available_throughout=True,
                      downstream_unblocked_throughout=True, crossing_coverage_complete=True)
        fields.update(kwargs)
        return service_label(**fields)

    def test_valid_zero_and_positive(self) -> None:
        self.assertEqual(self.label().rate, 0.)
        self.assertEqual(self.label(discharge_count=2).rate, 2.)

    def test_censoring_is_not_zero(self) -> None:
        for flag in ('green_throughout', 'demand_available_throughout',
                     'downstream_unblocked_throughout', 'crossing_coverage_complete'):
            result = self.label(**{flag: False})
            self.assertFalse(result.eligible)
            self.assertIsNone(result.rate)
            self.assertEqual(len(result.reasons), 1)

    def test_reject_leakage_and_bad_count(self) -> None:
        for changes in ({'feature_times': [10.1]}, {'discharge_count': -1},
                        {'discharge_count': 1.2}, {'end': 10.}, {'green_throughout': 'false'}):
            with self.assertRaises(ValueError):
                self.label(**changes)


if __name__ == '__main__':
    unittest.main()
