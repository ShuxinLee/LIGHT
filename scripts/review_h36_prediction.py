"""Independent actual-tree, row-selection, coverage and paired-result review."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import joblib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_h33_live_gate import Review,digest
from scripts.run_h33_live_gate import save_new,stamp


def tree_forward(model:Any,values:np.ndarray) -> np.ndarray:
    out=np.full(len(values),float(model._baseline_prediction[0,0]))
    for iteration in model._predictors:
        if len(iteration)!=1:
            raise ValueError("registered scalar squared-error regression required")
        nodes=iteration[0].nodes
        for i,row in enumerate(values):
            index=0
            while not nodes[index]["is_leaf"]:
                n=nodes[index]
                if n["is_categorical"]:
                    raise ValueError("registered numeric features required")
                v=row[n["feature_idx"]]
                left=bool(n["missing_go_to_left"]) if np.isnan(v) else v<=n["num_threshold"]
                index=int(n["left"] if left else n["right"])
            out[i]+=nodes[index]["value"]
    return out


def rows_for(output:Path,seeds:list[int]) -> list[dict[str,Any]]:
    rows=[]
    for seed in seeds:
        with gzip.open(output/f"s{seed}"/"runtime_receipts/labels.jsonl.gz","rt") as stream:
            for line in stream:
                rows.extend(json.loads(line)["rows"])
    return rows


def inputs(rows:list[dict],arm:str) -> np.ndarray:
    result=[]
    for r in rows:
        style=None if arm=="physical" else r["style"] if arm=="behavior" else r["permuted_style"]
        result.append([*r["physical"],*r["plan"],*[float(style==k) if style is not None else 0. for k in range(3)]])
    return np.asarray(result,np.float64)


def review_outcome() -> None:
    cfg=json.loads((ROOT/"experiments/h36-source-scaled-long-arrival/settings_prediction_v1.json").read_text())
    output=ROOT/cfg["output_root"]
    target=output/"independent_outcome_review_v1"
    target.mkdir(exist_ok=False)
    review=Review()
    started=time.monotonic()
    reg=json.loads((output/"registration.json").read_text())
    for group in ("hashes","protected_hashes","library_hashes","runtime_hashes"):
        for name,sha in reg[group].items():
            review.check("original_registration_sha",digest(Path(name) if name.startswith("/") else ROOT/name)==sha,name)
    artifacts=[p for p in output.glob("*.json")]+[p for p in output.glob("*.csv")]+[output/"predictors.joblib"]
    frozen={str(p.relative_to(ROOT)):digest(p) for p in artifacts}
    save_new(target/"registration.json",{"registered_utc":stamp(),"artifact_hashes":frozen,"read_only":True})
    manifest=json.loads((output/"model_manifest.json").read_text())
    decision=json.loads((output/"prediction_decision.json").read_text())
    authorization=json.loads((output/"holdout_authorization.json").read_text())
    model=joblib.load(output/"predictors.joblib")
    review.check("six_actual_heads_28dim_80s",sum(len(v) for v in model.models.values())==6 and manifest["model_count"]==6 and manifest["input_dimensions"]==28 and manifest["horizon_seconds"]==80)
    review.check("frozen_profile_sha",digest(output/"predictors.joblib")==manifest["model_sha"]==decision["model_sha"]==authorization["model_sha"])
    review.check("manifest_authorization_sha",digest(output/"model_manifest.json")==authorization["manifest_sha"])
    fit_finished=datetime.fromisoformat(manifest["finished_utc"])
    auth=datetime.fromisoformat(authorization["authorized_utc"])
    review.check("fit_finished_before_heldout_authorization",fit_finished<=auth)
    for seed in [*cfg["train_seeds"],*cfg["calibration_seeds"],*cfg["holdout_seeds"]]:
        run=output/f"s{seed}"
        audit=json.loads((run/"independent_audit.json").read_text())
        status=json.loads((run/"run_decision.json").read_text())
        review.check("qualified_all_five_raw_runs",status["status"]=="COMPLETED" and audit["status"]=="PASS" and audit["checks_failed"]==0 and not audit["necessary_failures"])
        review.check("raw_check_count_sum",audit["checks_passed"]==sum(audit["pass_categories"].values()))
        review.check("full_ticks_cohorts_zero_native_safety",(audit["ticks"],audit["complete_cohorts"],audit["native_reward_windows"],audit["collision_count"],audit["teleport_count"])==(3600,87,180,0,0))
        for name,sha in json.loads((run/"sync_manifest.json").read_text())["hashes"].items():
            review.check("all_preserved_output_sync_sha",digest(ROOT/name)==sha,name)
        if seed in cfg["holdout_seeds"]:
            first=(run/"runtime_receipts/run.log").read_text().split("H36 seed=",1)[0]
            import re
            timestamps=re.findall(r"\[(2026-[^\]]+)\]",first)
            review.check("actual_heldout_start_after_freeze",bool(timestamps) and datetime.fromisoformat(timestamps[-1])>=auth)
    train=rows_for(output,cfg["train_seeds"])
    identities=[hashlib.sha256(f"{r['seed']}:{r['decision']}:{r['vehicle']}".encode()).hexdigest() for r in train]
    review.check("unique_fitting_identities",len(set(identities))==len(identities))
    order=sorted(range(len(train)),key=lambda i:identities[i])[:cfg["train_row_limit"]]
    chosen=[train[i] for i in order]
    expected_sha=hashlib.sha256("\n".join(identities[i] for i in order).encode()).hexdigest()
    review.check("outcome_independent_actual_training_selection",model.training_receipt["selected_row_keys_sha"]==manifest["training_receipt"]["selected_row_keys_sha"]==expected_sha)
    review.close("selected_fit_count",[manifest["training_rows_full"],manifest["training_rows_selected"]],[len(train),len(chosen)])
    cells=defaultdict(lambda:{"rows":0,"arrival_positive":0})
    styles=Counter()
    for r in chosen:
        key=f"{r['node']}:{r['current_phase']}"
        cells[key]["rows"]+=1
        cells[key]["arrival_positive"]+=r["arrival_event"]
        styles[str(r["style"])]+=1
    review.close("actual_selected_not_global_coverage",manifest["actual_selected_coverage"],{"cells":dict(cells),"style_rows":dict(styles),"rows":len(chosen)})
    for k in range(3):
        review.check("selected_style_training_minimum",styles[str(k)]>=cfg["gate"]["training_style_rows_min"])
    del train,chosen,order,identities
    calibration=rows_for(output,cfg["calibration_seeds"])
    cal_truth=np.asarray([r["arrival_restricted_time"] for r in calibration],float)
    diagnostic={}
    actual_parameters={}
    splits={}
    for arm in ("physical","behavior","permutation"):
        actual_parameters[arm]=[]
        splits[arm]=[]
        for head,learner in enumerate(model.models[arm]):
            params=learner.get_params()
            for key,value in cfg["predictor"].items():
                review.check("exact_registered_fit_parameter",params[key]==value,f"{arm}:{head}:{key}")
            actual_parameters[arm].append(params)
            probe=inputs(calibration[:64],arm)
            review.close("explicit_actual_tree_forward",tree_forward(learner,probe).tolist(),learner.predict(probe).tolist(),f"{arm}:{head}")
            splits[arm].append(sum(int(not n["is_leaf"] and n["feature_idx"]>=25) for iteration in learner._predictors for p in iteration for n in p.nodes))
        values=np.clip(model.models[arm][1].predict(inputs(calibration,arm)),0.,80.)
        if arm!="physical":
            missing=np.asarray([r["style"] is None for r in calibration])
            values[missing]=np.clip(model.models["physical"][1].predict(inputs(calibration, "physical")),0.,80.)[missing]
        diagnostic[arm]=float(np.quantile(np.abs(values-cal_truth),.9,method="higher"))
    review.close("independent_calibration_bound_quantiles",manifest["diagnostic_abs_error_90pct"],diagnostic)
    del calibration,cal_truth
    with (output/"predictive_metrics_by_seed.csv").open() as stream:
        metric_csv={(int(r["seed"]),r["arm"]):r for r in csv.DictReader(stream)}
    with (output/"paired_predictive_improvement.csv").open() as stream:
        paired_csv={int(r["seed"]):r for r in csv.DictReader(stream)}
    paired,failures=[],[]
    for seed in cfg["holdout_seeds"]:
        rows=rows_for(output,[seed])
        events=np.asarray([r["arrival_event"] for r in rows],float)
        times=np.asarray([r["arrival_restricted_time"] for r in rows],float)
        predictions,metrics={},{}
        unsupported=sorted({f"{r['node']}:{r['current_phase']}" for r in rows if cells.get(f"{r['node']}:{r['current_phase']}",{}).get("rows",0)<cfg["gate"]["training_cell_rows_min"] or cells.get(f"{r['node']}:{r['current_phase']}",{}).get("arrival_positive",0)<cfg["gate"]["training_cell_arrival_positives_min"]})
        if unsupported:
            failures.append({"seed":seed,"gate":"UNSUPPORTED_ACTUAL_FIT_NODE_CURRENT_PHASE","cells":unsupported})
        if len({r["node"] for r in rows})!=16:
            failures.append({"seed":seed,"gate":"MISSING_ALL16_CURRENT_COHORT_COVERAGE"})
        for arm in ("physical","behavior","permutation"):
            x=inputs(rows,arm)
            learner=model.models[arm]
            p=np.column_stack([np.clip(learner[0].predict(x),0.,1.),np.clip(learner[1].predict(x),0.,80.)])
            if arm!="physical":
                missing=np.asarray([r["style"] is None for r in rows])
                p[missing]=predictions["physical"][missing]
            predictions[arm]=p
            probe=x[:64]
            for head,l in enumerate(learner):
                review.close("actual_heldout_explicit_tree_forward",tree_forward(l,probe).tolist(),l.predict(probe).tolist())
            groups=defaultdict(lambda:[0.,0.])
            for r,v in zip(rows,p):
                key=(r["decision"],r["movement"])
                groups[key][0]+=v[0]
                groups[key][1]+=r["arrival_event"]
            values={"rows":len(rows),"arrival_brier":float(np.sum((p[:,0]-events)**2)/len(rows)),
                    "arrival_restricted_time_mae":float(sum(abs(a-b) for a,b in zip(p[:,1],times))/len(rows)),
                    "false_arrival_rate":sum(bool(a>=.5 and b==0) for a,b in zip(p[:,0],events))/len(rows),
                    "arrival_count_mae_diagnostic":sum(abs(a-b) for a,b in groups.values())/(87*192),
                    "nonempty_current_groups":len(groups),"diagnostic_bound_coverage":sum(abs(a-b)<=diagnostic[arm] for a,b in zip(p[:,1],times))/len(rows)}
            for key,value in values.items():
                review.close("independent_heldout_metric_csv",float(metric_csv[(seed,arm)][key]),float(value),f"{seed}:{arm}:{key}")
            metrics[arm]=values
        base,bh,perm=[metrics[a] for a in ("physical","behavior","permutation")]
        gain=(base["arrival_restricted_time_mae"]-bh["arrival_restricted_time_mae"])/base["arrival_restricted_time_mae"]*100 if base["arrival_restricted_time_mae"]>0 else None
        pgain=(perm["arrival_restricted_time_mae"]-bh["arrival_restricted_time_mae"])/perm["arrival_restricted_time_mae"]*100 if perm["arrival_restricted_time_mae"]>0 else None
        difference=bh["arrival_brier"]-base["arrival_brier"]
        false_cost=(bh["false_arrival_rate"]-base["false_arrival_rate"])*100
        expected={"seed":seed,"behavior_vs_physical_arrival_mae_improvement_percent":gain,"behavior_vs_permutation_arrival_mae_improvement_percent":pgain,
                  "arrival_brier_difference_behavior_minus_physical":difference,"false_arrival_cost_pp":false_cost}
        paired.append(expected)
        for key,value in expected.items():
            review.close("independent_paired_csv",float(paired_csv[seed][key]) if paired_csv[seed][key] else None,value)
        for condition,name in ((gain is not None and gain>0,"POSITIVE_PAIRED_ARRIVAL_GAIN"),(pgain is not None and pgain>0,"BEAT_SAME_CAPACITY_PERMUTATION"),
                               (difference<=0,"ARRIVAL_BRIER_NONWORSE"),(false_cost<=cfg["gate"]["false_arrival_cost_pp_max"],"FALSE_ARRIVAL_COST")):
            if not condition:
                failures.append({"seed":seed,"gate":name})
    mean=sum(r["behavior_vs_physical_arrival_mae_improvement_percent"] for r in paired)/2 if all(r["behavior_vs_physical_arrival_mae_improvement_percent"] is not None for r in paired) else None
    if mean is None or mean<5:
        failures.append({"gate":"MEAN_OF_TWO_PAIRED_PERCENTAGES_AT_LEAST_5","observed":mean})
    review.close("paired_mean_arithmetic",decision["paired_seed_improvement_mean_percent"],mean)
    review.close("actual_paired_decision_values",decision["paired"],paired)
    review.close("independent_all_frozen_gates",decision["failures"],failures)
    review.check("decision_scoped_not_control",decision["status"]==("FAIL_REGISTERED_PREDICTION_GATE" if failures else "PREDICTION_PASS_REQUIRES_SEPARATE_ACTION_CONTROL_REGISTRATION") and not decision["closed_loop_authorized"] and not decision["control_benefit_established"])
    for name,sha in frozen.items():
        review.check("post_review_artifact_sha",digest(ROOT/name)==sha,name)
    report={"status":"PASS" if not review.fail_counts else "FAIL","checks_passed":sum(review.pass_counts.values()),"checks_failed":sum(review.fail_counts.values()),
        "pass_categories":review.pass_counts,"fail_categories":review.fail_counts,"failures":review.failures,"prediction_gate_retained":decision["status"],
        "paired_mean_improvement_percent":mean,"style_split_counts_per_event_time_head":splits,"installed_actual_model_parameters":actual_parameters,
        "finished_utc":stamp(),"wall_seconds":time.monotonic()-started,"control_benefit_established":False}
    save_new(target/"result.json",report)
    print(json.dumps({k:report[k] for k in ("status","checks_passed","checks_failed","prediction_gate_retained","paired_mean_improvement_percent","style_split_counts_per_event_time_head")}))
    if report["status"]!="PASS":
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--review",action="store_true",required=True)
    parser.parse_args()
    review_outcome()
