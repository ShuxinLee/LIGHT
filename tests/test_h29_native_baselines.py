from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch
import yaml

from utils.traffic.h29_baseline_adapters import (
    NativePPOAdapter, NativeMaxPressureAdapter, NeutralNetworkAdapter)

ROOT = Path(__file__).resolve().parents[1]


def fixture_world() -> object:
    from world.world_sumo import World
    world = object.__new__(World)
    inter = SimpleNamespace(id="fixture", phases=[0, 1, 2, 3], current_phase=1,
                            current_phase_time=20, in_roads=['a', 'c'], out_roads=['b', 'd'],
                            roads=['a', 'b', 'c', 'd'],
                            road_lane_mapping={r: [r + '_0', r + '_1'] for r in 'abcd'},
                            phase_available_lanelinks=[[('a_0', 'b_0')], [('c_0', 'd_0')],
                                                       [('a_1', 'd_1')], [('c_1', 'b_1')]])
    world.RIGHT = True
    world.intersection_ids = ['fixture']
    world.id2intersection = {'fixture': inter}
    world.intersections = [inter]
    world.subscribe = lambda _: None
    world.is_behavior_state_enabled = lambda: False
    world.is_behavior_reward_enabled = lambda: False
    values = {lane: i for i, lane in enumerate([r + '_' + str(j) for r in 'abcd' for j in range(2)])}
    world.get_info = lambda kind: {'fixture': 0} if kind == 'pressure' else values
    return world


class NativeBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        self.ppo = yaml.safe_load((ROOT / 'configs/tsc/b22_confirm_ppo_s1121.yml').read_text())
        self.mp = yaml.safe_load((ROOT / 'configs/tsc/b22_maxpressure_screen_s1111.yml').read_text())

    def test_native_ppo_1024_real_optimizer_and_gae(self) -> None:
        torch.manual_seed(1812)
        adapter = NativePPOAdapter(fixture_world(), self.ppo['model'], self.ppo['trainer'])
        agent = adapter.agents[0]
        self.assertEqual(agent.update_interval, 1024)
        self.assertEqual(agent.actor.fc1.out_features, 128)
        self.assertEqual(agent.actor.fc2.out_features, 128)
        initial = adapter.weight_hash()
        for k in range(1024):
            ob = np.full((1, agent.ob_generator.ob_length), (k % 7) / 7, dtype=np.float32)
            phase = np.array([k % 4])
            p = agent.get_action_prob(ob, phase)
            agent.remember(ob, phase, k % 4, p, -(k % 11) / 11,
                           ob + .05, phase, False, str(k))
        self.assertTrue(agent.buffer.ready())
        loss = agent.train()
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(len(agent.buffer), 0)
        self.assertNotEqual(initial, adapter.weight_hash())
        self.assertEqual(int(next(iter(agent.actor_opt.state.values()))['step']), 64)
        self.assertEqual(int(next(iter(agent.critic_opt.state.values()))['step']), 64)

    def test_ppo_cadence_and_evaluation_no_buffer_mutation(self) -> None:
        adapter = NativePPOAdapter(fixture_world(), self.ppo['model'], self.ppo['trainer'])
        adapter.reset(True)
        _, record = adapter.act()
        self.assertTrue(record['warmup_random'])
        adapter.observe([-1.25])
        self.assertEqual(adapter.agents[0].buffer.r, [-1.25])
        _, record = adapter.act()
        self.assertFalse(record['warmup_random'])
        adapter.reset(False)
        before = copy.deepcopy(adapter.agents[0].buffer.r)
        adapter.act()
        adapter.observe([-99])
        self.assertEqual(before, adapter.agents[0].buffer.r)
        self.assertEqual(adapter.update_rounds, 0)

    def test_native_maxpressure_exact_tie_and_minimum_green(self) -> None:
        world = fixture_world()
        adapter = NativeMaxPressureAdapter(world, self.mp['model'], self.mp['trainer'])
        adapter.reset(False)
        for age in (0, 9.5, 10, 20):
            world.intersections[0].current_phase_time = age
            actions, _ = adapter.act()
            a = adapter.agents[0]
            self.assertEqual(actions[0], a.get_action(a.get_ob(), a.get_phase()))
            if age < 10:
                self.assertEqual(actions, [1])
        world.get_info = lambda _: {r + '_' + str(j): 0 for r in 'abcd' for j in range(2)}
        self.assertEqual(adapter.act()[0], [0])

    def test_neutral_snapshot_no_style_input(self) -> None:
        settings = json.loads((ROOT / 'experiments/h24-literature-driven-network-control/settings_recovery1.json').read_text())['planner']
        adapter = NeutralNetworkAdapter(SimpleNamespace(), settings)
        state = SimpleNamespace(headway=np.ones(4)*2.6, startup=np.ones(4)*.9, diagnostics={})
        adapter.live = SimpleNamespace(snapshot=Mock(return_value=state))
        adapter.planner = SimpleNamespace(plan=Mock(return_value=(np.array([1]), {})))
        self.assertEqual(adapter.act()[0], [1])
        adapter.live.snapshot.assert_called_once_with(behavior=False)
        state.headway[0] = 3
        with self.assertRaises(ValueError):
            adapter.act()


if __name__ == '__main__':
    unittest.main()
