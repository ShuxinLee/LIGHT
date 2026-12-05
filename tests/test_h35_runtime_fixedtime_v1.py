"""New runtime budget, independent feature and missing-output fallback fixtures."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest
import numpy as np

from scripts.run_h35_prediction_fixedtime_v1 import actual_flags,snapshot
from scripts.audit_h35_prediction_fixedtime_v1 import reference_rows
from tests.test_individual_arrival_release import fixture
from utils.traffic.individual_arrival_release import current_rows,permuted_styles
from utils.traffic.individual_prediction_models import IndividualPredictors,ARMS


class ConstantPredictor:
    def __init__(self,value:float) -> None:
        self.value=value
    def predict(self,inputs:np.ndarray) -> np.ndarray:
        return np.full(len(inputs),self.value)


class RuntimeFixtures(unittest.TestCase):
    def setUp(self) -> None:
        root=Path(__file__).resolve().parents[1]
        self.cfg=json.loads((root/"experiments/h35-individual-arrival-release/settings_fixedtime_v1.json").read_text())

    def test_registered_seed_signal_only_and_native_warnings(self) -> None:
        flags=actual_flags(self.cfg,{"world":{}},35120)
        self.assertTrue(flags["only_signal_control"])
        self.assertTrue(flags["disable_reroute"])
        self.assertFalse(flags["no_warning"])

    def test_old_or_unregistered_seed_rejected(self) -> None:
        with self.assertRaises(ValueError):
            actual_flags(self.cfg,{"world":{}},34101)

    def test_policy_training_not_authorized(self) -> None:
        cfg=deepcopy(self.cfg)
        cfg["rl_training_authorized"]=True
        with self.assertRaises(ValueError):
            actual_flags(cfg,{"world":{}},35120)

    def test_budget_and_action_unchanged(self) -> None:
        for key,value in (("actions",5),("action_ticks",10),("max_parallel",3),("yellow_seconds",1)):
            cfg=deepcopy(self.cfg)
            cfg[key]=value
            with self.assertRaises(ValueError):
                actual_flags(cfg,{"world":{}},35120)

    def test_original_failed_smoke_not_retried(self) -> None:
        with self.assertRaises(ValueError):
            actual_flags(self.cfg,{"world":{}},35100)

    def test_actual_collect_boundary_receives_typed_movements(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from utils.traffic.h33_causal_telemetry import NativeMovement
        layout=[{"tls":"J0","index":0,"incoming":"e0_0","receiver":"o0_0","via":":J0",
                 "incoming_edge":"e0","service":[0],"protected":[0]}]
        world=SimpleNamespace(eng=object(),intersections=[])
        with patch("utils.traffic.h33_causal_telemetry.collect_tick",return_value={"vehicles":{}}) as collect:
            snapshot(world,layout,self.cfg)
            actual=collect.call_args.args[1][0]
            self.assertIsInstance(actual,NativeMovement)
            self.assertEqual(actual.incoming_edge,"e0")
            self.assertEqual(actual.via,":J0")

    def test_explicit_independent_current_input_matches(self) -> None:
        raw,layout,nodes,greens,cfg=fixture()
        rows=current_rows(raw,layout,nodes,greens,[0]*16,cfg,35199,0)
        for row,style in zip(rows,permuted_styles(rows,35104)):
            row["permuted_style"]=style
        self.assertEqual(rows,reference_rows(raw,layout,nodes,greens,[0]*16,cfg,35199,0))

    def test_missing_label_exact_neutral_prediction_after_models_diverge(self) -> None:
        model=IndividualPredictors({},100)
        model.models={arm:[[ConstantPredictor(value),ConstantPredictor(value)] for _ in range(3)] for arm,value in zip(ARMS,[.2,.8,.9])}
        rows=[{"physical":[0.]*23,"style":None,"permuted_style":None},
              {"physical":[0.]*23,"style":0,"permuted_style":1}]
        outputs=model.predict(rows)
        self.assertTrue(np.array_equal(outputs["physical"][0],outputs["behavior"][0]))
        self.assertTrue(np.array_equal(outputs["physical"][0],outputs["permutation"][0]))
        self.assertFalse(np.array_equal(outputs["physical"][1],outputs["behavior"][1]))

    def test_fit_once_guard(self) -> None:
        model=IndividualPredictors({},100)
        model.models={"physical":[]}
        with self.assertRaises(RuntimeError):
            model.fit([])


if __name__=="__main__":
    unittest.main()
