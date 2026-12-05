from __future__ import annotations

import json
from pathlib import Path
import unittest

from scripts.analyze_h29_bounded_screen import paired_gains,gate

ROOT=Path(__file__).resolve().parents[1]


class ScreenArithmeticTests(unittest.TestCase):
    def setUp(self)->None:
        self.limits=json.loads((ROOT/'experiments/h29-movement-competitive-ddqn/bounded_screen_settings_v1.json').read_text())['gates']

    def test_paired_percentage_not_ratio_of_means(self)->None:
        baseline=[dict(queue=q,delay=q,travel_time=100,throughput=100) for q in (1,2,10)]
        method=[dict(queue=q,delay=q,travel_time=100,throughput=100) for q in (.9,1.8,10)]
        result=paired_gains(method,baseline)
        self.assertAlmostEqual(result['queue']['mean_pct'],20/3)
        self.assertEqual(result['queue']['positive_seeds'],2)
        self.assertTrue(gate(result,self.limits))

    def test_gate_guardrails_and_seed_count(self)->None:
        baseline=[dict(queue=100,delay=100,travel_time=100,throughput=100)]*3
        method=[dict(queue=95,delay=95,travel_time=106,throughput=100)]*3
        self.assertFalse(gate(paired_gains(method,baseline),self.limits))
        method=[dict(queue=95,delay=95,travel_time=100,throughput=96)]*3
        self.assertFalse(gate(paired_gains(method,baseline),self.limits))
        method=[dict(queue=q,delay=q,travel_time=100,throughput=100) for q in (90,101,101)]
        self.assertFalse(gate(paired_gains(method,baseline),self.limits))

    def test_missing_or_nonpositive_denominator_cannot_pass(self)->None:
        baseline=[dict(queue=0,delay=1,travel_time=None,throughput=100)]*3
        method=[dict(queue=0,delay=.5,travel_time=None,throughput=101)]*3
        result=paired_gains(method,baseline)
        self.assertIsNone(result['queue']['mean_pct'])
        self.assertFalse(gate(result,self.limits))

    def test_incremental_gate_is_separate(self)->None:
        baseline=[dict(queue=100,delay=100,travel_time=100,throughput=100)]*3
        method=[dict(queue=98.5,delay=98.5,travel_time=100,throughput=100)]*3
        result=paired_gains(method,baseline)
        self.assertFalse(gate(result,self.limits))
        self.assertTrue(gate(result,self.limits,increment=True))


if __name__=='__main__':unittest.main()
