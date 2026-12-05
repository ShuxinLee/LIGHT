"""Small versioned read-only closure, actual style-bin witness and paired totals."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import joblib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h33_live_gate import digest,save_new,stamp


def main() -> None:
    parent=ROOT/"outputs/behavior_signal_summary/dbh_h36/prediction_v1"
    output=parent/"closure_accounting_v1"
    output.mkdir(exist_ok=False)
    seeds=[36101,36102,36103,36201,36202]
    paths=[parent/"registration.json",parent/"controller_result.json",parent/"model_manifest.json",parent/"prediction_decision.json",
           parent/"predictors.joblib",parent/"predictive_metrics_by_seed.csv",parent/"independent_outcome_review_v1/result.json"]
    paths += [parent/f"s{s}"/n for s in seeds for n in ("independent_audit.json","run_decision.json","runtime_receipts/result.json")]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in [*paths,Path(__file__)]}
    save_new(output/"registration.json",{"registered_utc":stamp(),"hashes":hashes,"read_only":True,"traffic_or_fit_authorized":False})
    checks=0

    def check(value:bool) -> None:
        nonlocal checks
        checks+=1
        if not value:
            raise AssertionError("closure check:"+str(checks))

    decision=json.loads((parent/"prediction_decision.json").read_text())
    outcome=json.loads((parent/"independent_outcome_review_v1/result.json").read_text())
    controller=json.loads((parent/"controller_result.json").read_text())
    manifest=json.loads((parent/"model_manifest.json").read_text())
    check(decision["status"]==controller["status"]=="FAIL_REGISTERED_PREDICTION_GATE")
    check(outcome["status"]=="PASS" and outcome["checks_failed"]==0 and outcome["checks_passed"]==sum(outcome["pass_categories"].values())==2150)
    check(outcome["prediction_gate_retained"]==decision["status"])
    check([r["seed"] for r in decision["paired"]]==[36201,36202])
    totals={"ticks":0,"cohorts":0,"rows":0,"events":0,"censored":0,"raw_checks":0,"collision":0,"teleport":0}
    by_seed=[]
    for seed in seeds:
        run=parent/f"s{seed}"
        audit=json.loads((run/"independent_audit.json").read_text())
        status=json.loads((run/"run_decision.json").read_text())
        raw=json.loads((run/"runtime_receipts/result.json").read_text())
        check(status["status"]=="COMPLETED" and audit["status"]=="PASS" and not audit["necessary_failures"] and audit["checks_failed"]==0)
        check(audit["checks_passed"]==sum(audit["pass_categories"].values()))
        check(raw["seed"]==seed and raw["ticks"]==audit["ticks"]==3600 and raw["complete_cohorts"]==audit["complete_cohorts"]==87)
        check(raw["sample_rows"]==audit["sample_rows"]==audit["event_rows"]+audit["censored_rows"]==sum(audit["style_rows"].values()))
        check(raw["rl_updates"]==raw["prediction_fit_updates"]==0 and raw["reward_observer_weights_unchanged"])
        check(raw["optimizer_entries"]==raw["buffer_rows"]==[0]*16)
        check(len(raw["unfinished_ids"])==audit["unfinished_count"] and raw["completed_trips"]==audit["completed_trips"])
        for key,field in (("ticks","ticks"),("cohorts","complete_cohorts"),("rows","sample_rows"),("events","event_rows"),("censored","censored_rows"),("raw_checks","checks_passed"),("collision","collision_count"),("teleport","teleport_count")):
            totals[key]+=audit[field]
        by_seed.append({"seed":seed,**{key:audit[key] for key in ("ticks","complete_cohorts","sample_rows","event_rows","censored_rows","checks_passed","negative_signed_delay_rows","completed_trips","unfinished_count","wall_seconds")}})
    check(totals["ticks"]==18000 and totals["cohorts"]==435 and totals["rows"]==totals["events"]+totals["censored"])
    check(totals["collision"]==totals["teleport"]==0)
    check(manifest["training_rows_selected"]==manifest["training_rows_full"]==by_seed[0]["sample_rows"]+by_seed[1]["sample_rows"]==83236)
    check(manifest["calibration_rows"]==by_seed[2]["sample_rows"]==41579)
    model=joblib.load(parent/"predictors.joblib")
    style_bins={}
    for arm,heads in model.models.items():
        style_bins[arm]=[]
        for head in heads:
            check(head.n_features_in_==28 and head.n_iter_==80)
            bins=head._bin_mapper.n_bins_non_missing_[25:28].tolist()
            expected=[1,1,1] if arm=="physical" else [2,2,2]
            check(bins==expected)
            style_bins[arm].append(bins)
            for col in range(25,28):
                thresholds=head._bin_mapper.bin_thresholds_[col].tolist()
                check(thresholds==([] if arm=="physical" else [.5]))
    check(outcome["style_split_counts_per_event_time_head"]=={"physical":[0,0],"behavior":[0,0],"permutation":[0,0]})
    with (parent/"predictive_metrics_by_seed.csv").open() as stream:
        values={(int(r["seed"]),r["arm"]):r for r in csv.DictReader(stream)}
    for r in decision["paired"]:
        seed=r["seed"]
        errors=[float(values[(seed,a)]["arrival_restricted_time_mae"]) for a in ("physical","behavior","permutation")]
        check(errors[0]>0 and errors[0]==errors[1]==errors[2])
        gain=(errors[0]-errors[1])/errors[0]*100
        check(gain==r["behavior_vs_physical_arrival_mae_improvement_percent"]==0.)
    check(decision["paired_seed_improvement_mean_percent"]==0. and not decision["closed_loop_authorized"])
    for name,sha in hashes.items():
        check(digest(ROOT/name)==sha)
    report={"status":"PASS","checks_passed":checks,"checks_failed":0,"totals":totals,"by_seed":by_seed,
        "actual_fitted_style_binary_bins":style_bins,"actual_style_feature_splits":outcome["style_split_counts_per_event_time_head"],
        "interpretation":"STYLE_INPUTS_PRESENT_BUT_NO_INCREMENT_IN_REGISTERED_HGB_PREDICTION_SCOPE_NOT_GLOBAL_BEHAVIOR_REFUTATION",
        "prediction_gate_retained":decision["status"],"traffic_or_refit_executed":False,"control_benefit_established":False,"finished_utc":stamp()}
    save_new(output/"result.json",report)
    print(json.dumps({k:report[k] for k in ("status","checks_passed","totals","actual_fitted_style_binary_bins","prediction_gate_retained")}))


if __name__=="__main__":
    main()
