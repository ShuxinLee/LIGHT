"""H36 full-stage fixtures; true six-model source fit is not traffic evidence."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from scripts.fit_h36_prediction import arrival_metrics,coverage,paired_gates
from scripts.run_h36_prediction import validate_settings,collect_batch
from scripts.review_h36_prediction import inputs,tree_forward
from scripts.audit_h36_prediction import reference_rows
from tests.test_individual_arrival_release import fixture
from utils.traffic.long_arrival_prediction_models import ARMS,LongArrivalPredictors,identity_hash,predictor_inputs,selected_rows
from utils.traffic.long_arrival_telemetry import long_current_rows,cohort_starts

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/"experiments/h36-source-scaled-long-arrival/settings_prediction_v1.json").read_text())


def generated_rows(n:int=600) -> list[dict]:
    rows=[]
    rng=np.random.default_rng(36199)
    perm=rng.permutation(np.arange(n)%3)
    for i in range(n):
        style=i%3
        rows.append({"seed":36199,"decision":i//30*2,"vehicle":str(i),"node":f"J{i%16}","current_phase":i%4,
            "movement":f"J{i%16}:0","physical":[500.+i//3,0.,0.,10.,200.,10.,0.,0.,0.,0.,0.,20.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.],
            "plan":[0.,40.],"style":style,"permuted_style":int(perm[i]),"arrival_event":int(style!=2),
            "arrival_restricted_time":[20.,40.,80.][style],"arrival_censored":style==2})
    return rows


class ConstantHead:
    def __init__(self,value:float) -> None:
        self.value=value

    def predict(self,x:np.ndarray) -> np.ndarray:
        return np.full(len(x),self.value)


class FullPredictionFixtures(unittest.TestCase):
    def test_actual_seed_and_budget_registration(self) -> None:
        self.assertEqual(validate_settings(CFG),[36101,36102,36103,36201,36202])
        self.assertEqual(len(cohort_starts(CFG["seconds"])),87)
        self.assertEqual(CFG["seconds"]/.5*5,18000)

    def test_no_consumed_smoke_or_old_holdout_seed(self) -> None:
        cfg=deepcopy(CFG)
        cfg["train_seeds"]=[36100,36102]
        with self.assertRaises(ValueError):
            validate_settings(cfg)

    def test_no_control_or_rl_authorization(self) -> None:
        cfg=deepcopy(CFG)
        cfg["rl_training_authorized"]=True
        with self.assertRaises(ValueError):
            validate_settings(cfg)

    def test_no_threshold_or_window_shift(self) -> None:
        for key,value in (("window_seconds",60),("max_parallel",3),("feature_radius_m",1000)):
            cfg=deepcopy(CFG)
            cfg[key]=value
            with self.assertRaises(ValueError):
                validate_settings(cfg)

    def test_no_predictor_or_coverage_weakening(self) -> None:
        cfg=deepcopy(CFG)
        cfg["predictor"]["max_iter"]=81
        with self.assertRaises(ValueError):
            validate_settings(cfg)
        cfg=deepcopy(CFG)
        cfg["gate"]["training_cell_arrival_positives_min"]=1
        with self.assertRaises(ValueError):
            validate_settings(cfg)

    def test_batch_does_not_start_remaining_task_after_failure(self) -> None:
        seen=[]
        def fake(_reg:dict,seed:int) -> dict:
            seen.append(seed)
            return {"seed":seed,"status":"FAILED" if seed==36101 else "COMPLETED"}
        with patch("scripts.run_h36_prediction.execute_seed",side_effect=fake):
            outcome=collect_batch({"settings":CFG},[36101,36102,36103])
        self.assertEqual(set(seen),{36101,36102})
        self.assertEqual(next(r["status"] for r in outcome if r["seed"]==36103),"NOT_STARTED_AFTER_FAILURE")

    def test_28_matched_inputs_and_source_common_plan(self) -> None:
        r=generated_rows(3)[0]
        self.assertEqual(len(predictor_inputs(r,"behavior")),28)
        self.assertEqual(predictor_inputs(r,"physical")[:25],predictor_inputs(r,"behavior")[:25])
        self.assertEqual(predictor_inputs(r,"physical")[-3:],[0.,0.,0.])
        self.assertEqual(predictor_inputs(r,"behavior")[-3:],[1.,0.,0.])
        self.assertEqual(inputs([r],"behavior").tolist(),[predictor_inputs(r,"behavior")])

    def test_scope_and_actual_current_phase_audit_metadata(self) -> None:
        raw,layout,nodes,greens,cfg=fixture()
        raw["lanes"]["e0_0"]["length"]=1000.
        cfg.update(window_seconds=80,permutation_seed=36104)
        rows,plans=long_current_rows(raw,layout,nodes,greens,[0]*16,cfg,36199,0)
        for r in rows:
            r["current_phase"]=raw["phases"][r["node"]]["green"]
        self.assertEqual(rows,reference_rows(raw,layout,nodes,greens,[0]*16,cfg,36199,0,plans))
        self.assertEqual(rows[0]["physical"][4],200.)

    def test_selection_uses_only_id_not_events_style_or_order(self) -> None:
        rows=generated_rows(150)
        chosen=[identity_hash(r) for r in selected_rows(rows,100)]
        altered=[dict(r,arrival_event=1-r["arrival_event"],style=None) for r in reversed(rows)]
        self.assertEqual(chosen,[identity_hash(r) for r in selected_rows(altered,100)])

    def test_duplicate_cohort_ids_cannot_inflate_fitting(self) -> None:
        rows=generated_rows(150)
        with self.assertRaises(ValueError):
            selected_rows([*rows,rows[0]],100)

    def test_actual_selected_coverage_not_full_counts(self) -> None:
        rows=generated_rows(150)
        self.assertEqual(coverage(rows)["rows"],150)
        self.assertEqual(coverage(selected_rows(rows,100))["rows"],100)
        changed=[dict(r,current_phase=3,action=0) for r in rows]
        self.assertTrue(all(k.endswith(":3") for k in coverage(changed)["cells"]))

    def test_missing_label_exact_physical_prediction_fallback(self) -> None:
        model=LongArrivalPredictors(CFG["predictor"],100)
        model.models={"physical":[ConstantHead(.2),ConstantHead(70)],"behavior":[ConstantHead(.9),ConstantHead(15)],"permutation":[ConstantHead(.8),ConstantHead(30)]}
        row=dict(generated_rows(1)[0],style=None,permuted_style=None)
        predictions=model.predict([row])
        np.testing.assert_array_equal(predictions["behavior"],predictions["physical"])
        np.testing.assert_array_equal(predictions["permutation"],predictions["physical"])

    def test_time_clip80_not_old_h35_clip10(self) -> None:
        model=LongArrivalPredictors(CFG["predictor"],100)
        model.models={a:[ConstantHead(1.2),ConstantHead(90)] for a in ARMS}
        for p in model.predict(generated_rows(1)).values():
            np.testing.assert_array_equal(p,[[1.,80.]])

    def test_brier_time_falsearrival_and_emptycohort_normalization(self) -> None:
        rows=generated_rows(2)
        rows[0].update(arrival_event=1,arrival_restricted_time=20.)
        rows[1].update(arrival_event=0,arrival_restricted_time=80.)
        m=arrival_metrics(rows,np.array([[.8,30.],[.6,70.]]),87)
        self.assertAlmostEqual(m["arrival_brier"],.2)
        self.assertAlmostEqual(m["arrival_restricted_time_mae"],10.)
        self.assertEqual(m["false_arrival_rate"],.5)
        self.assertAlmostEqual(m["arrival_count_mae_diagnostic"],.8/(87*192))

    def test_paired_percent_and_false_cost_units(self) -> None:
        values={"physical":{"arrival_restricted_time_mae":10.,"arrival_brier":.2,"false_arrival_rate":.1},
                "behavior":{"arrival_restricted_time_mae":9.4,"arrival_brier":.1,"false_arrival_rate":.11},
                "permutation":{"arrival_restricted_time_mae":9.9,"arrival_brier":.2,"false_arrival_rate":.1}}
        row,failed=paired_gates(36201,values,CFG["gate"])
        self.assertFalse(failed)
        self.assertAlmostEqual(row["behavior_vs_physical_arrival_mae_improvement_percent"],6.)
        self.assertAlmostEqual(row["false_arrival_cost_pp"],1.)

    def test_zero_increment_is_fail_not_auto_supported(self) -> None:
        values={a:{"arrival_restricted_time_mae":10.,"arrival_brier":.2,"false_arrival_rate":.1} for a in ARMS}
        _,failed=paired_gates(36201,values,CFG["gate"])
        self.assertEqual({r["gate"] for r in failed},{"POSITIVE_PAIRED_ARRIVAL_GAIN","BEAT_SAME_CAPACITY_PERMUTATION"})

    def test_nonpositive_baseline_cannot_pass(self) -> None:
        values={a:{"arrival_restricted_time_mae":0.,"arrival_brier":.2,"false_arrival_rate":.1} for a in ARMS}
        row,failed=paired_gates(36201,values,CFG["gate"])
        self.assertIsNone(row["behavior_vs_physical_arrival_mae_improvement_percent"])
        self.assertEqual(len(failed),2)

    def test_real_six_model_fit_and_explicit_tree_forward(self) -> None:
        rows=generated_rows()
        model=LongArrivalPredictors(CFG["predictor"],600)
        model.fit(rows)
        self.assertEqual(sum(map(len,model.models.values())),6)
        for arm in ARMS:
            x=inputs(rows[:32],arm)
            for head in model.models[arm]:
                self.assertEqual(head.n_features_in_,28)
                np.testing.assert_allclose(tree_forward(head,x),head.predict(x),rtol=0,atol=1e-10)
                for key,value in CFG["predictor"].items():
                    self.assertEqual(head.get_params()[key],value)
        self.assertTrue(np.any(model.predict(rows)["physical"][:,1]>10.))
        with self.assertRaises(RuntimeError):
            model.fit(rows)


if __name__=="__main__":
    unittest.main()
