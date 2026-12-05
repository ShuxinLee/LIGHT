from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import yaml

from test_h29_native_baselines import fixture_world
from utils.traffic.h29_baseline_adapters import NativePPOAdapter
from utils.traffic.h29_screen_runtime import NativeRememberRecorder, frozen_commands, replay_reward_receipt
from utils.traffic.movement_competition_learner import build_learner

ROOT = Path(__file__).resolve().parents[1]


class ScreenRuntimeTests(unittest.TestCase):
    def test_predeclared_two_configuration_schedule(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            train, evaluation = p/'train.xml', p/'test.xml'
            train.touch(); evaluation.touch()
            base = ['sumo', '-c', str(train), '--no-warnings', 'true']
            scheduled = frozen_commands(base, train, evaluation)
            self.assertEqual(base, scheduled['train'])
            self.assertEqual(scheduled['test'][2], str(evaluation))
            self.assertEqual(base[2], str(train))
            with self.assertRaises(ValueError):
                frozen_commands(['sumo'], train, evaluation)

    def test_native_multiepisode_ppo_reward_receipt_and_cadence(self) -> None:
        torch.set_num_threads(1)
        reference = yaml.safe_load((ROOT/'configs/tsc/b22_confirm_ppo_s1121.yml').read_text())
        adapter = NativePPOAdapter(fixture_world(), reference['model'], reference['trainer'])
        recorder = NativeRememberRecorder(adapter.agents)
        for i in range(1030):
            if i % 180 == 0:
                adapter.reset(True)
            adapter.act(); adapter.observe([-float(i % 9)])
            self.assertEqual(recorder.values(1), [-float(i % 9)])
        self.assertEqual(adapter.update_rounds, 1)
        self.assertEqual(len(adapter.agents[0].buffer), 6)
        self.assertEqual(adapter.decisions, 1030)
        adapter.reset(False)
        adapter.act(); adapter.observe([1000])
        self.assertEqual(len(adapter.agents[0].buffer), 6)

    def test_pfrl_multiepisode_reset_actual_stored_rewards(self) -> None:
        torch.set_num_threads(1)
        config = json.loads((ROOT/'experiments/h29-movement-competitive-ddqn/bounded_screen_settings_v1.json').read_text())
        learner = build_learner(False, config['learner'])
        obs = [(np.ones((4,10),np.float32), np.zeros((4,15),np.float32), np.eye(4,dtype=bool))]*16
        for i in range(6):
            learner.batch_act(obs)
            reward = [float(i+j) for j in range(16)]
            learner.batch_observe(obs,reward,[False]*16,[i in (2,5)]*16)
            self.assertEqual(replay_reward_receipt(learner,16),reward)
        self.assertEqual(learner.t,96)
        self.assertEqual(learner.optim_t,3)
        before = learner.optim_t
        learner.training = False
        learner.batch_act(obs); learner.batch_observe(obs,[0]*16,[False]*16,[True]*16)
        self.assertEqual(before,learner.optim_t)


if __name__ == '__main__':
    unittest.main()
