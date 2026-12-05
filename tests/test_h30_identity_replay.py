"""Source-only fixtures; no SUMO engine is started by these tests."""

from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from utils.traffic.h30_causal_features import features, proposal
from utils.traffic.h30_identity_replay import (WORLD_FIELDS, NODE_FIELDS, canonical,
    cache_state, cache_hash, restore_caches, capture, restore, mismatch)
from scripts.audit_h30_identity_replay import rebuild_features, metric_reconstruction, difference


def raw_fixture() -> dict:
    nodes = [{'id': str(i), 'roads': [[f'in{i}']],
              'phases': [{'links': [[f'in{i}', f'out{i}_{a}']], 'incoming': [f'in{i}'],
                          'outgoing': [f'out{i}_{a}']} for a in range(4)],
              'current_green': 0, 'pending_target': None, 'pending_elapsed': 0.,
              'phase_time': 10., 'yellow': 3.} for i in range(16)]
    lanes = {f'in{i}': {'stopped': 2, 'delay': .5, 'count': 4, 'capacity': 10}
             for i in range(16)}
    lanes.update({f'out{i}_{a}': {'count': a, 'capacity': 10}
                  for i in range(16) for a in range(4)})
    return {'nodes': nodes, 'lanes': lanes, 'rewards': [-5.] * 16,
            'label_source': 'PRIVILEGED_SYNTHETIC_CONTROLLED_INPUT',
            'vehicles': [{'id': str(i), 'node': i, 'lane': f'in{i}', 'speed': 0.,
                'distance': 5., 'style': i % 3, 'movement': [f'in{i}', f'out{i}_1']}
                         for i in range(16)]}


def cache_world() -> SimpleNamespace:
    world = SimpleNamespace(**{f: {} for f in WORLD_FIELDS})
    world.run, world.fns = 1, ['lane_count']
    node = SimpleNamespace(id='n', **{f: 0 for f in NODE_FIELDS})
    node.waiting_times = {'vehicle': 3.}
    node.full_observation = {'lane': {'count': 1}}
    node.last_step_vehicles = {'vehicle'}
    world.intersections = [node]
    return world


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw, self.ref = raw_fixture(), [0] * 16

    def test_frozen_dimensions(self) -> None:
        row = features(self.raw, self.ref, proposal(self.ref, 0, 2))
        self.assertEqual((len(row['traffic']), len(row['behavior'])), (12, 6))

    def test_reference_style_zero(self) -> None:
        self.assertEqual(features(self.raw, self.ref, self.ref)['behavior'], [0.] * 6)

    def test_positive_style_residual(self) -> None:
        row = features(self.raw, self.ref, [1] * 16)
        self.assertGreater(sum(row['behavior'][3:]), 0)

    def test_signed_swap(self) -> None:
        candidate = [1] * 16
        a = features(self.raw, self.ref, candidate)['behavior']
        b = features(self.raw, candidate, self.ref)['behavior']
        np.testing.assert_array_equal(a, -np.array(b))

    def test_unknown_style_exact_fallback(self) -> None:
        self.raw['vehicles'][0]['style'] = None
        row = features(self.raw, self.ref, [1] * 16)
        self.assertFalse(row['labels_available'])
        self.assertEqual(row['behavior'], [0.] * 6)
        self.assertEqual(row['unknown_label_ids'], ['0'])

    def test_unknown_intent_retained(self) -> None:
        self.raw['vehicles'][0]['movement'] = None
        row = features(self.raw, self.ref, [1] * 16)
        self.assertEqual(row['excluded_intent_ids'], ['0'])
        self.assertFalse(row['labels_available'])

    def test_no_data_mutation(self) -> None:
        before = deepcopy(self.raw)
        features(self.raw, self.ref, [1] * 16)
        self.assertEqual(before, self.raw)

    def test_queue_node_sum_not_lane_mean(self) -> None:
        # Existing network queue2, total network storage160 => 2/160.
        self.assertEqual(features(self.raw, self.ref, self.ref)['traffic'][0], 2 / 160)

    def test_delay_and_native_cost_scale(self) -> None:
        x = features(self.raw, self.ref, self.ref)['traffic']
        self.assertEqual(x[1:3], [.5, .025])

    def test_green_transition_budget(self) -> None:
        self.assertEqual(features(self.raw, self.ref, [1] * 16)['traffic'][4], .7)

    def test_pending_target_cannot_redirect(self) -> None:
        for n in self.raw['nodes']:
            n.update(pending_target=2, pending_elapsed=1.)
        self.assertEqual(features(self.raw, self.ref, [1] * 16)['traffic'][4], 0.)
        self.assertEqual(features(self.raw, self.ref, [2] * 16)['traffic'][4], .8)

    def test_empty_state_finite_neutral(self) -> None:
        self.raw['vehicles'] = []
        self.assertTrue(np.isfinite(features(self.raw, self.ref, self.ref)['traffic']).all())

    def test_no_support_claim_from_features(self) -> None:
        self.assertFalse(features(self.raw, self.ref, [1] * 16)['support_verified'])

    def test_schedule_cardinality(self) -> None:
        for index in (0, 15, 29):
            for c in (1, 2, 4, 8, 16):
                actual = proposal(self.ref, index, c)
                self.assertEqual(sum(a != b for a, b in zip(actual, self.ref)), c)
                self.assertTrue(all(0 <= a < 4 for a in actual))

    def test_no_unsupported_cardinality(self) -> None:
        with self.assertRaises(ValueError):
            proposal(self.ref, 1, 3)

    def test_all_nodes_required(self) -> None:
        with self.assertRaises(ValueError):
            features(self.raw, self.ref, [1])

    def test_boolean_phase_rejected(self) -> None:
        with self.assertRaises(ValueError):
            features(self.raw, self.ref, [True] * 16)

    def test_out_of_range_phase_rejected(self) -> None:
        with self.assertRaises(ValueError):
            features(self.raw, self.ref, [4] * 16)

    def test_missing_future_data_not_needed(self) -> None:
        self.assertFalse(features(self.raw, self.ref, self.ref)['future_data_access'])

    def test_capacity_not_force_feasibility(self) -> None:
        self.raw['lanes']['out0_1']['count'] = 100
        x = features(self.raw, self.ref, [1] * 16)['traffic']
        self.assertEqual(x[8], 0.)
        self.assertGreater(x[7], 0)


class ReplayCacheTests(unittest.TestCase):
    def test_canonical_serializes_numpy_tuple_keys_set(self) -> None:
        json.dumps(canonical({('v', 'l'): np.array([1.]), 'set': {'a', 'b'}}), allow_nan=False)

    def test_hash_independent_of_dict_insertion(self) -> None:
        a, b = cache_world(), cache_world()
        a.info = {'a': 1, 'b': 2}
        b.info = {'b': 2, 'a': 1}
        self.assertEqual(cache_hash(a), cache_hash(b))

    def test_deepcopy_snapshot(self) -> None:
        world = cache_world()
        saved = cache_state(world)
        world.intersections[0].waiting_times['vehicle'] = 9
        self.assertEqual(saved['nodes']['n']['waiting_times']['vehicle'], 3)

    def test_restore_all_caches_and_phase(self) -> None:
        world = cache_world()
        saved = cache_state(world)
        before = cache_hash(world)
        world.run, world.info = 50, {'broken': 3}
        world.intersections[0]._strict_transition_target = 2
        restore_caches(world, saved)
        self.assertEqual(cache_hash(world), before)

    def test_repeated_restore_does_not_mutate_snapshot(self) -> None:
        world = cache_world()
        saved = cache_state(world)
        restore_caches(world, saved)
        world.intersections[0].waiting_times.clear()
        restore_caches(world, saved)
        self.assertEqual(world.intersections[0].waiting_times, {'vehicle': 3.})

    def test_unknown_topology_raises(self) -> None:
        world = cache_world()
        saved = cache_state(world)
        world.intersections[0].id = 'new'
        with self.assertRaises(ValueError):
            restore_caches(world, saved)

    def test_unsupported_cache_value_fails_closed(self) -> None:
        with self.assertRaises(TypeError):
            canonical(object())

    def test_exact_clock_not_numeric_tolerance(self) -> None:
        self.assertIsNotNone(mismatch({'time': 1.}, {'time': 1. + 1e-8}))

    def test_speed_tolerance(self) -> None:
        self.assertIsNone(mismatch({'speed': 1.}, {'speed': 1. + 1e-8}))

    def test_missing_vehicle_or_type_is_failure(self) -> None:
        self.assertIsNotNone(mismatch({'v': {'type': 'a'}}, {'v': {'type': 'b'}}))
        self.assertIsNotNone(mismatch({'v': 1}, {}))

    def test_nan_rejected(self) -> None:
        self.assertIsNotNone(mismatch(float('nan'), float('nan')))

    def test_capture_restore_rng_and_native_time(self) -> None:
        class EngineState:
            time = 10.
            def getTime(self) -> float:
                return self.time
            def saveState(self, path: str) -> None:
                Path(path).write_text(str(self.time))
            def loadState(self, path: str) -> None:
                self.time = float(Path(path).read_text())
        world = cache_world()
        world.eng = SimpleNamespace(simulation=EngineState())
        with tempfile.TemporaryDirectory() as directory:
            saved = capture(world, Path(directory) / 'state.xml')
            draws = (random.random(), np.random.rand())
            world.eng.simulation.time = 20.
            restore(world, saved)
            self.assertEqual((random.random(), np.random.rand()), draws)

    def test_snapshot_hash_mutation_rejected(self) -> None:
        world = cache_world()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.xml'
            path.write_text('changed')
            with self.assertRaises(ValueError):
                restore(world, {'path': str(path), 'state_hash': 'invalid'})


class IndependentAuditFixtures(unittest.TestCase):
    def test_independent_feature_arithmetic_matches_all_cardinalities(self) -> None:
        raw, ref = raw_fixture(), [0] * 16
        for c in (1, 2, 4, 8, 16):
            candidate = proposal(ref, 13, c)
            x, z, available = rebuild_features(raw, ref, candidate)
            actual = features(raw, ref, candidate)
            np.testing.assert_allclose(x, actual['traffic'], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(z, actual['behavior'])
            self.assertEqual(available, actual['labels_available'])

    def test_independent_unknown_label_fallback(self) -> None:
        raw = raw_fixture()
        raw['vehicles'][3]['style'] = None
        _, z, available = rebuild_features(raw, [0] * 16, [1] * 16)
        self.assertFalse(available)
        self.assertEqual(z, [0.] * 6)

    def test_independent_exact_clock(self) -> None:
        self.assertIsNotNone(difference({'time': 1.}, {'time': 1. + 1e-7}, 1e-6))

    def test_metric_reward_reconstruction(self) -> None:
        raw = {'lanes': {'a': {'speeds': [0., 10.], 'limit': 10., 'halting': 1}},
               'nodes': {'n': {'roads': [['a']], 'queue': 1, 'delay': .5}},
               'reward_raw': [{'incoming_detector_queue': [[2]], 'incoming_counts': [2],
                               'outgoing_counts': [0], 'actual_reward': -3.}], 'queue': 1., 'delay': .5}
        q, d, rewards, error = metric_reconstruction(raw)
        self.assertEqual((q, d, rewards, error), (1., .5, [-3.], 0.))

    def test_metric_corruption_detected(self) -> None:
        raw = {'lanes': {'a': {'speeds': [0.], 'limit': 10., 'halting': 1}},
               'nodes': {'n': {'roads': [['a']], 'queue': 0, 'delay': 0.}},
               'reward_raw': [{'incoming_detector_queue': [[0]], 'incoming_counts': [0],
                               'outgoing_counts': [0], 'actual_reward': 0.}], 'queue': 0., 'delay': 0.}
        self.assertGreater(metric_reconstruction(raw)[-1], 0)


if __name__ == '__main__':
    unittest.main()
