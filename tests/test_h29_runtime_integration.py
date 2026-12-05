from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from utils.traffic.movement_competition_features import common_reward_from_native, movement_features, runtime_layout_audit, snapshot_node
from utils.traffic.movement_competition_learner import batch_movements, build_learner
from utils.traffic.movement_competition_q import build_movement_layout


def vehicle(style: int | None = 0, speed: float = 0, weight: float = 1, gap: float | None = None) -> dict:
    return {"style": style, "speed": speed, "speed_ratio": speed / 10, "accel": 0,
            "weight": weight, "gap": gap, "distance": 15}


class FeaturesTest(unittest.TestCase):
    def test_empty(self):
        x, b = movement_features([], {"count": 0, "stopped": 0}, False, 0)
        self.assertEqual(x.shape, (10,))
        self.assertEqual(b.shape, (15,))
        self.assertTrue(not x.any() and not b.any())

    def test_weighted_count_not_duplicate(self):
        x, _ = movement_features([vehicle(weight=.5)], {"count": 2, "stopped": 1}, True, 30)
        np.testing.assert_allclose(x[[0, 1, 2, 3, 8, 9]], [.025, .05, .025, .1, 1, .5])

    def test_current_approach(self):
        x, _ = movement_features([vehicle(speed=2), vehicle(speed=1)], {"count": 0, "stopped": 0}, False, 0)
        self.assertAlmostEqual(float(x[4]), .05)

    def test_unknown_not_neutral(self):
        _, b = movement_features([vehicle(None)], {"count": 0, "stopped": 0}, False, 0)
        self.assertFalse(b.any())

    def test_missing_class_gap_not_fabricated(self):
        _, b = movement_features([vehicle(0), vehicle(2, gap=20)], {"count": 0, "stopped": 0}, False, 0)
        np.testing.assert_allclose(b[:3], [.5, 0, .5])
        self.assertEqual(b[9], 0)
        self.assertEqual(b[10], 0)
        self.assertEqual(b[13], 0)

    def test_centered_motion(self):
        _, b = movement_features([vehicle(0, speed=2), vehicle(2, speed=4)], {"count": 0, "stopped": 0}, False, 0)
        np.testing.assert_allclose(b[3:6], [-.1, 0, .1], atol=1e-7)

    def test_reward_unchanged_not_stopped_queue(self):
        raw = {"incoming_detector_queue": [[2, 4], [8]], "incoming_counts": [3, 2, 4], "outgoing_counts": [1, 2]}
        self.assertAlmostEqual(common_reward_from_native(raw), -6.7, places=5)

    def test_reward_clip(self):
        raw = {"incoming_detector_queue": [[300]], "incoming_counts": [500], "outgoing_counts": [0]}
        self.assertEqual(common_reward_from_native(raw), -200)

    def test_live_map_native_order(self):
        links = [(('a', 'b', ''),), (('c', 'd', ''),), (('e', 'f', ''),), (('g', 'h', ''),)]
        inter = SimpleNamespace(id="junction", phases=[0, 1, 2, 3],
                                phase_available_lanelinks=[[('a', 'b')], [('c', 'd')], [('e', 'f')], [('g', 'h')]],
                                green_phases=[SimpleNamespace(state=state) for state in ['Grrr', 'rGrr', 'rrGr', 'rrrG']],
                                eng=SimpleNamespace(trafficlight=SimpleNamespace(getControlledLinks=lambda _: links)))
        self.assertTrue(runtime_layout_audit(inter, build_movement_layout(inter))["passed"])
        inter.green_phases.reverse()
        self.assertFalse(runtime_layout_audit(inter, build_movement_layout(inter))["passed"])

    def test_current_attribution_fallback_and_exclusion_conserve_mass(self):
        links = [(('a', 'b', ''),), (('a', 'd', ''),), (('e', 'f', ''),), (('g', 'h', ''),), (('a', 'outside', ''),)]
        engine = SimpleNamespace(
            trafficlight=SimpleNamespace(getControlledLinks=lambda _: links),
            simulation=SimpleNamespace(getTime=lambda: 10),
            lane=SimpleNamespace(getMaxSpeed=lambda _: 10, getLength=lambda _: 100, getEdgeID=lambda lane: lane.split('_')[0],
                                 getLastStepVehicleIDs=lambda lane: ['exact', 'missing', 'unrepresented'] if lane == 'a' else [],
                                 getLastStepHaltingNumber=lambda _: 0),
            vehicle=SimpleNamespace(getNextTLS=lambda v: [] if v == 'missing' else [('junction', 0 if v == 'exact' else 4, 5, 'r')],
                                    getLeader=lambda *_: None, getSpeed=lambda _: 0,
                                    getAcceleration=lambda _: 0, getLanePosition=lambda _: 95,
                                    getTypeID=lambda _: 'unknown'))
        inter = SimpleNamespace(id='junction', phases=[0, 1, 2, 3], eng=engine,
                                phase_available_lanelinks=[[('a', 'b')], [('a', 'd')], [('e', 'f')], [('g', 'h')]],
                                _strict_green_action=0, _strict_transition_target=None, current_phase_time=10)
        raw, (x, b, _) = snapshot_node(engine, inter, build_movement_layout(inter), {})
        self.assertEqual(raw['seen'], 3)
        self.assertEqual(len(raw['excluded']), 1)
        self.assertAlmostEqual(float(x[:, 0].sum()), .1)
        self.assertFalse(b.any())
        self.assertEqual([len(value['records']) for value in raw['movements']], [2, 1, 0, 0])

    def test_wrong_current_link_lane_is_marked_not_claimed_exact(self):
        links = [(('other', 'b', ''),)]
        engine = SimpleNamespace(
            trafficlight=SimpleNamespace(getControlledLinks=lambda _: links),
            lane=SimpleNamespace(getMaxSpeed=lambda _: 10, getLength=lambda _: 100, getEdgeID=lambda lane: lane.split('_')[0],
                                 getLastStepVehicleIDs=lambda lane: ['vehicle'] if lane == 'a' else [],
                                 getLastStepHaltingNumber=lambda _: 0),
            simulation=SimpleNamespace(getTime=lambda: 0),
            vehicle=SimpleNamespace(getNextTLS=lambda _: [('junction', 0, 5, 'r')],
                                    getLeader=lambda *_: None, getSpeed=lambda _: 0,
                                    getAcceleration=lambda _: 0, getLanePosition=lambda _: 95,
                                    getTypeID=lambda _: 'unknown'))
        inter = SimpleNamespace(id='junction', phases=[0], eng=engine,
                                phase_available_lanelinks=[[('a', 'b')]],
                                _strict_green_action=0, _strict_transition_target=None, current_phase_time=0)
        raw, _ = snapshot_node(engine, inter, build_movement_layout(inter), {})
        record = raw['movements'][0]['records'][0]
        self.assertEqual(record['attribution'], 'current_lane_link_disagreement_fallback')
        self.assertEqual(record['observed_next_tls_pair'], ('other', 'b'))

    def test_same_edge_first_tls_intent_uses_current_physical_motion(self):
        links = [(('a', 'b', ''),), (('a_1', 'd', ''),)]
        engine = SimpleNamespace(
            trafficlight=SimpleNamespace(getControlledLinks=lambda _: links),
            simulation=SimpleNamespace(getTime=lambda: 10),
            lane=SimpleNamespace(getMaxSpeed=lambda _: 10, getLength=lambda _: 100, getEdgeID=lambda lane: lane.split('_')[0],
                                 getLastStepVehicleIDs=lambda lane: ['vehicle'] if lane == 'a' else [],
                                 getLastStepHaltingNumber=lambda _: 0),
            vehicle=SimpleNamespace(getNextTLS=lambda _: [('junction', 1, 5, 'r'), ('future', 0, 200, 'G')],
                                    getLeader=lambda *_: None, getSpeed=lambda _: 2,
                                    getAcceleration=lambda _: 0, getLanePosition=lambda _: 95,
                                    getTypeID=lambda _: 'unknown'))
        inter = SimpleNamespace(id='junction', phases=[0, 1], eng=engine,
                                phase_available_lanelinks=[[('a', 'b')], [('a_1', 'd')]],
                                _strict_green_action=0, _strict_transition_target=None, current_phase_time=10)
        raw, (x, _, _) = snapshot_node(engine, inter, build_movement_layout(inter), {})
        self.assertEqual(len(raw['movements'][0]['records']), 0)
        record = raw['movements'][1]['records'][0]
        self.assertEqual(record['attribution'], 'current_tls_intent')
        self.assertEqual(record['lane'], 'a')
        self.assertEqual(record['first_tls_id'], 'junction')
        self.assertAlmostEqual(float(x[1, 5]), .2)


class LearnerTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = {"learning_rate": .001, "gamma": .99, "replay_capacity": 10000,
                    "minibatch_size": 32, "replay_start_size": 64, "update_interval": 16,
                    "target_update_interval": 256, "max_grad_norm": 5,
                    "epsilon_start": 1, "epsilon_end": .1, "epsilon_decay_transitions": 480}
        self.observation = (np.ones((4, 10), np.float32), np.ones((4, 15), np.float32), np.eye(4, dtype=bool))

    def test_padding_shape(self):
        other = (np.ones((6, 10), np.float32), np.zeros((6, 15), np.float32), np.ones((4, 6), bool))
        batch = batch_movements([self.observation, other], torch.device('cpu'), lambda x: x)
        self.assertEqual(tuple(batch[0].shape), (2, 6, 10))
        self.assertFalse(batch[2][0, :, 4:].any())

    def test_real_pfrl_update_and_eval_freeze(self):
        from pfrl.agents import DoubleDQN
        torch.manual_seed(0)
        learner = build_learner(True, self.cfg)
        self.assertIsInstance(learner, DoubleDQN)
        initial = copy.deepcopy(learner.model.state_dict())
        observations = [self.observation] * 16
        for step in range(30):
            learner.batch_act(observations)
            learner.batch_observe(observations, [-1.] * 16, [False] * 16, [step == 29] * 16)
        self.assertEqual(learner.optim_t, 27)
        self.assertEqual(learner.t, 480)
        self.assertEqual(len(learner.replay_buffer), 480)
        self.assertIsNone(learner.batch_last_obs[0])
        self.assertTrue(any(not torch.equal(value, learner.model.state_dict()[key]) for key, value in initial.items()))
        learner.training = False
        current = copy.deepcopy(learner.model.state_dict())
        learner.batch_act(observations)
        learner.batch_observe(observations, [-1.] * 16, [False] * 16, [True] * 16)
        self.assertEqual(learner.optim_t, 27)
        self.assertEqual(learner.t, 480)
        self.assertTrue(all(torch.equal(value, learner.model.state_dict()[key]) for key, value in current.items()))

    def test_same_initial_values_and_neutral_input_invariance(self):
        torch.manual_seed(0)
        neutral = build_learner(False, self.cfg)
        torch.manual_seed(0)
        behavior = build_learner(True, self.cfg)
        batch = batch_movements([self.observation], torch.device('cpu'), lambda x: x)
        torch.testing.assert_close(neutral.model(batch).q_values, behavior.model(batch).q_values, rtol=0, atol=0)
        polluted = (batch[0], batch[1] * 100, batch[2])
        torch.testing.assert_close(neutral.model(batch).q_values, neutral.model(polluted).q_values, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
