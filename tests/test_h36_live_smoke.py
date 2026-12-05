"""Fresh H36 overlapping-cohort fixtures without traffic or fitting."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

from tests.test_individual_arrival_release import fixture
from utils.traffic.long_arrival_telemetry import LongArrivalLabels, cohort_starts, long_current_rows
from utils.traffic.source_scaled_long_arrival import long_arrival_inputs
from scripts.audit_h36_live_smoke import expected_phase, reference_rows


class LongRoadFixtures(unittest.TestCase):
    def setUp(self) -> None:
        self.raw, self.layout, self.nodes, self.greens, self.cfg = fixture()
        self.raw["lanes"]["e0_0"]["length"] = 1000.
        self.cfg.update(window_seconds=80, permutation_seed=36104)
        self.rows, self.plans = long_current_rows(self.raw, self.layout, self.nodes,
                                                self.greens, [0]*16, self.cfg, 36199, 0)

    def test_predefined_start_budget_and_empty_cohorts(self) -> None:
        self.assertEqual(cohort_starts(300), list(range(0,221,20)))
        self.assertEqual(len(cohort_starts(1800)), 87)
        self.assertEqual(self.rows[0]["physical"][0], 930.)

    def test_physical_leader_cap_not_long_road_radius(self) -> None:
        self.assertEqual(self.rows[0]["physical"][4], 200.)
        self.raw["vehicles"]["a"]["leader"] = {"gap":600.,"speed":7.,"id":"b"}
        rows,_ = long_current_rows(self.raw,self.layout,self.nodes,self.greens,[0]*16,self.cfg,36199,0)
        self.assertEqual(rows[0]["physical"][4:7], [200.,7.,1.])

    def test_known_plan_and_all28_inputs(self) -> None:
        row=self.rows[0]
        self.assertEqual(len(self.plans),16)
        self.assertEqual(len(self.plans["J0"]),160)
        self.assertEqual(len(long_arrival_inputs(row["physical"],row["plan"],row["style"])),28)
        self.assertEqual(row["plan"][0],0.)

    def test_scope_excludes_last200m_without_success_selection(self) -> None:
        self.raw["vehicles"]["a"]["position"]=800.
        rows,_=long_current_rows(self.raw,self.layout,self.nodes,self.greens,[0]*16,self.cfg,36199,0)
        self.assertEqual(rows,[])

    def test_current_missing_labels_remain_missing(self) -> None:
        self.raw["vehicles"]["a"]["style"]=None
        rows,_=long_current_rows(self.raw,self.layout,self.nodes,self.greens,[0]*16,self.cfg,36199,0)
        self.assertIsNone(rows[0]["permuted_style"])
        self.assertEqual(long_arrival_inputs(rows[0]["physical"],rows[0]["plan"],None)[-3:],[0.,0.,0.])

    def test_complete_censored_is_not_true_eta(self) -> None:
        labels=LongArrivalLabels(self.rows,self.raw,self.layout)
        for tick in range(1,161):
            now=deepcopy(self.raw)
            now["time"]=tick*.5
            labels.tick(now)
        row=labels.finish()[0]
        self.assertEqual((row["arrival_event"],row["arrival_restricted_time"],row["arrival_censored"]),(0,80.,True))

    def test_first_arrival_only_and_no_new_car_in_initial_cohort(self) -> None:
        labels=LongArrivalLabels(self.rows,self.raw,self.layout)
        for tick in range(1,161):
            now=deepcopy(self.raw)
            now["time"]=tick*.5
            if tick>=60:
                now["vehicles"]["a"]["position"]=985.
            now["vehicles"]["b"]=dict(now["vehicles"]["a"])
            labels.tick(now)
        rows=labels.finish()
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["arrival_restricted_time"],30.)

    def test_partial_or_discontinuous_cannot_finish(self) -> None:
        labels=LongArrivalLabels(self.rows,self.raw,self.layout)
        with self.assertRaises(ValueError):
            labels.finish()
        now=deepcopy(self.raw)
        now["time"]=1.
        with self.assertRaises(ValueError):
            labels.tick(now)

    def test_missing_car_preserves_uncertainty(self) -> None:
        labels=LongArrivalLabels(self.rows,self.raw,self.layout)
        for tick in range(1,161):
            now=deepcopy(self.raw)
            now.update(time=tick*.5,vehicles={})
            labels.tick(now)
        self.assertTrue(labels.finish()[0]["lost_without_observed_arrival"])

    def test_configuration_authorizes_only_one_fresh_smoke(self) -> None:
        path=Path(__file__).resolve().parents[1]/"experiments/h36-source-scaled-long-arrival/settings_live_smoke_v1.json"
        cfg=json.loads(path.read_text())
        self.assertEqual((cfg["smoke_seed"],cfg["smoke_seconds"],cfg["max_parallel"]),(36100,300,1))
        self.assertFalse(any(cfg[k] for k in ("training_collection_authorized","prediction_fit_authorized","heldout_authorized","rl_training_authorized","closed_loop_authorized","formal_authorized")))

    def test_independent_reference_current_inputs_and_plan(self) -> None:
        expected=reference_rows(self.raw,self.layout,self.nodes,self.greens,[0]*16,self.cfg,36199,0,self.plans)
        self.assertEqual(expected,self.rows)
        self.assertEqual(expected[0]["physical"],[930.,0.,0.,10.,200.,10.,0.,0.,0.,0.,1.,20.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.])
        self.assertEqual(expected[0]["plan"],[0.,10.])

    def test_independent_empty_scope(self) -> None:
        self.raw["vehicles"]["a"]["position"]=805.
        self.assertEqual(reference_rows(self.raw,self.layout,self.nodes,self.greens,[0]*16,self.cfg,36199,0,self.plans),[])

    def test_independent_unknown_current_intent_fails(self) -> None:
        self.raw["vehicles"]["a"]["first_tls"]=None
        with self.assertRaises(ValueError):
            reference_rows(self.raw,self.layout,self.nodes,self.greens,[0]*16,self.cfg,36199,0,self.plans)

    def test_independent_native_yellow_and_new_green_clock(self) -> None:
        p={"green":0,"yellow_target":None,"phase_age":30.,"state":"G"}
        p=expected_phase(p,1,["G","r","g","s"])
        self.assertEqual(p,{"green":0,"yellow_target":1,"phase_age":.5,"state":"y"})
        for _ in range(5):
            p=expected_phase(p,1,["G","r","g","s"])
        self.assertEqual(p["phase_age"],3.)
        self.assertEqual(expected_phase(p,1,["G","r","g","s"]),{"green":1,"yellow_target":None,"phase_age":.5,"state":"r"})

    def test_current_label_multiset_reference_and_runtime_match(self) -> None:
        self.raw["vehicles"]["b"]=dict(self.raw["vehicles"]["a"],style=2,position=50.)
        self.raw["vehicles"]["c"]=dict(self.raw["vehicles"]["a"],style=None,position=30.)
        self.raw["lanes"]["e0_0"]["ids"]=["a","b","c"]
        rows,plans=long_current_rows(self.raw,self.layout,self.nodes,self.greens,[0]*16,self.cfg,36199,0)
        expected=reference_rows(self.raw,self.layout,self.nodes,self.greens,[0]*16,self.cfg,36199,0,plans)
        self.assertEqual(rows,expected)
        self.assertEqual(sorted(r["permuted_style"] for r in rows if r["style"] is not None),[0,2])
        self.assertIsNone(rows[-1]["permuted_style"])


if __name__=="__main__":
    unittest.main()
