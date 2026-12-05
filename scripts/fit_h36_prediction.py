"""Single six-model H36 fit; independent fresh paired evaluation, not control."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any,Sequence,Mapping
import joblib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h33_live_gate import digest,save_new,stamp,verify
from utils.traffic.long_arrival_prediction_models import ARMS,LongArrivalPredictors,selected_rows


def read_rows(output:Path,seeds:list[int]) -> list[dict[str,Any]]:
    rows=[]
    for seed in seeds:
        run=output/f"s{seed}"
        if json.loads((run/"run_decision.json").read_text())["status"]!="COMPLETED":
            raise RuntimeError("unsafe/incomplete data not eligible:"+str(seed))
        with gzip.open(run/"runtime_receipts/labels.jsonl.gz","rt") as stream:
            for line in stream:
                rows.extend(json.loads(line)["rows"])
    return rows


def coverage(rows:Sequence[Mapping[str,Any]]) -> dict[str,Any]:
    cells=defaultdict(lambda:{"rows":0,"arrival_positive":0})
    styles=Counter()
    for r in rows:
        key=f"{r['node']}:{r['current_phase']}"
        cells[key]["rows"]+=1
        cells[key]["arrival_positive"]+=r["arrival_event"]
        styles[str(r["style"])]+=1
    return {"cells":dict(cells),"style_rows":dict(styles),"rows":len(rows)}


def arrival_metrics(rows:list[dict],prediction:np.ndarray,cohorts:int) -> dict[str,Any]:
    if prediction.shape!=(len(rows),2) or cohorts<=0 or not rows:
        raise ValueError("nonempty full supported arrival population required")
    events=np.asarray([r["arrival_event"] for r in rows],float)
    times=np.asarray([r["arrival_restricted_time"] for r in rows],float)
    groups=defaultdict(lambda:[0.,0.])
    for r,p in zip(rows,prediction):
        key=(r["decision"],r["movement"])
        groups[key][0]+=p[0]
        groups[key][1]+=r["arrival_event"]
    return {"rows":len(rows),"arrival_brier":float(np.mean((prediction[:,0]-events)**2)),
        "arrival_restricted_time_mae":float(np.mean(np.abs(prediction[:,1]-times))),
        "false_arrival_rate":float(np.mean((prediction[:,0]>=.5)&(events==0))),
        "arrival_count_mae_diagnostic":float(sum(abs(p-t) for p,t in groups.values())/(cohorts*192)),
        "nonempty_current_groups":len(groups)}


def paired_gates(seed:int,metrics:dict[str,dict],gate:dict) -> tuple[dict,list[dict]]:
    physical,behavior,permutation=[metrics[a] for a in ARMS]
    base,placebo=physical["arrival_restricted_time_mae"],permutation["arrival_restricted_time_mae"]
    current=behavior["arrival_restricted_time_mae"]
    gain=(base-current)/base*100 if base is not None and base>0 else None
    permgain=(placebo-current)/placebo*100 if placebo is not None and placebo>0 else None
    brier_diff=behavior["arrival_brier"]-physical["arrival_brier"]
    false_cost=100*(behavior["false_arrival_rate"]-physical["false_arrival_rate"])
    row={"seed":seed,"behavior_vs_physical_arrival_mae_improvement_percent":gain,
         "behavior_vs_permutation_arrival_mae_improvement_percent":permgain,
         "arrival_brier_difference_behavior_minus_physical":brier_diff,"false_arrival_cost_pp":false_cost}
    failures=[]
    for condition,name in ((gain is not None and gain>0,"POSITIVE_PAIRED_ARRIVAL_GAIN"),
                           (permgain is not None and permgain>0,"BEAT_SAME_CAPACITY_PERMUTATION"),
                           (brier_diff<=0,"ARRIVAL_BRIER_NONWORSE"),
                           (false_cost<=gate["false_arrival_cost_pp_max"],"FALSE_ARRIVAL_COST")):
        if not condition:
            failures.append({"seed":seed,"gate":name})
    return row,failures


def fit(cfg:dict,output:Path) -> None:
    started=time.monotonic()
    verify(json.loads((output/"registration.json").read_text()))
    if (output/"fit_started.json").exists() or (output/"predictors.joblib").exists():
        raise RuntimeError("single registered fit already claimed, cannot rerun")
    rows=read_rows(output,cfg["train_seeds"])
    chosen=selected_rows(rows,cfg["train_row_limit"])
    full,actual=coverage(rows),coverage(chosen)
    save_new(output/"training_coverage.json",{"full":full,"selected":actual,"selection_outcome_independent":True,"fit_not_started_at_receipt":True})
    if any(actual["style_rows"].get(str(k),0)<cfg["gate"]["training_style_rows_min"] for k in range(3)):
        save_new(output/"fit_failure.json",{"reason":"INSUFFICIENT_ACTUAL_SELECTED_STYLE_COVERAGE","coverage":actual})
        raise SystemExit(1)
    save_new(output/"fit_started.json",{"started_utc":stamp(),"training_seeds":cfg["train_seeds"],"models_budget":6,"rl_budget":0})
    model=LongArrivalPredictors(cfg["predictor"],cfg["train_row_limit"])
    model.fit(rows)
    joblib.dump(model,output/"predictors.joblib",compress=3)
    calibration=read_rows(output,cfg["calibration_seeds"])
    predictions=model.predict(calibration)
    truth=np.asarray([r["arrival_restricted_time"] for r in calibration],float)
    diagnostic={a:float(np.quantile(np.abs(p[:,1]-truth),.9,method="higher")) for a,p in predictions.items()}
    manifest={"finished_utc":stamp(),"model_sha":digest(output/"predictors.joblib"),"model_count":6,"input_dimensions":28,"horizon_seconds":80,
        "training_seeds":cfg["train_seeds"],"calibration_seeds":cfg["calibration_seeds"],"holdout_unread_at_fit":True,
        "training_rows_full":len(rows),"training_rows_selected":len(chosen),"calibration_rows":len(calibration),
        "fit_settings":cfg["predictor"],"training_receipt":model.training_receipt,"actual_selected_coverage":actual,
        "diagnostic_abs_error_90pct":diagnostic,"physical_safety_certificate":False,
        "wall_seconds":time.monotonic()-started,"process_cpu_seconds":resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,"control_benefit_established":False}
    save_new(output/"model_manifest.json",manifest)
    print(json.dumps({k:manifest[k] for k in ("model_sha","model_count","training_rows_full","training_rows_selected","calibration_rows","wall_seconds")}))


def evaluate(cfg:dict,output:Path) -> None:
    started=time.monotonic()
    verify(json.loads((output/"registration.json").read_text()))
    manifest=json.loads((output/"model_manifest.json").read_text())
    if digest(output/"predictors.joblib")!=manifest["model_sha"]:
        raise RuntimeError("frozen profile hash changed before heldout analysis")
    model=joblib.load(output/"predictors.joblib")
    records,paired,failures=[],[],[]
    for seed in cfg["holdout_seeds"]:
        rows=read_rows(output,[seed])
        predictions=model.predict(rows)
        values={arm:arrival_metrics(rows,predictions[arm],87) for arm in ARMS}
        actual=manifest["actual_selected_coverage"]["cells"]
        unsupported=sorted({f"{r['node']}:{r['current_phase']}" for r in rows if
            actual.get(f"{r['node']}:{r['current_phase']}",{}).get("rows",0)<cfg["gate"]["training_cell_rows_min"] or
            actual.get(f"{r['node']}:{r['current_phase']}",{}).get("arrival_positive",0)<cfg["gate"]["training_cell_arrival_positives_min"]})
        if unsupported:
            failures.append({"seed":seed,"gate":"UNSUPPORTED_ACTUAL_FIT_NODE_CURRENT_PHASE","cells":unsupported})
        if len({r["node"] for r in rows})!=16:
            failures.append({"seed":seed,"gate":"MISSING_ALL16_CURRENT_COHORT_COVERAGE"})
        for arm in ARMS:
            truth=np.asarray([r["arrival_restricted_time"] for r in rows],float)
            bound=manifest["diagnostic_abs_error_90pct"][arm]
            records.append({"seed":seed,"arm":arm,**values[arm],"diagnostic_bound_coverage":float(np.mean(np.abs(predictions[arm][:,1]-truth)<=bound))})
        row,errors=paired_gates(seed,values,cfg["gate"])
        paired.append(row)
        failures+=errors
    gains=[r["behavior_vs_physical_arrival_mae_improvement_percent"] for r in paired]
    mean=float(np.mean(gains)) if len(gains)==2 and all(v is not None for v in gains) else None
    if mean is None or mean<cfg["gate"]["arrival_mae_mean_improvement_percent"]:
        failures.append({"gate":"MEAN_OF_TWO_PAIRED_PERCENTAGES_AT_LEAST_5","observed":mean})
    for name,data in (("predictive_metrics_by_seed.csv",records),("paired_predictive_improvement.csv",paired)):
        with (output/name).open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    decision={"status":"PREDICTION_PASS_REQUIRES_SEPARATE_ACTION_CONTROL_REGISTRATION" if not failures else "FAIL_REGISTERED_PREDICTION_GATE",
        "paired":paired,"paired_seed_improvement_mean_percent":mean,"failures":failures,"model_sha":manifest["model_sha"],"finished_utc":stamp(),"wall_seconds":time.monotonic()-started,
        "n_independent_holdout_seeds":2,"overlapping_repeated_cars_not_independent_n":True,"closed_loop_authorized":False,"control_benefit_established":False,"final_dual_ten_percent_established":False}
    save_new(output/"prediction_decision.json",decision)
    print(json.dumps(decision))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fit",action="store_true")
    parser.add_argument("--evaluate",action="store_true")
    args=parser.parse_args()
    if args.fit==args.evaluate:
        raise ValueError("choose oncefit or pairedheldout analysis")
    cfg=json.loads((ROOT/"experiments/h36-source-scaled-long-arrival/settings_prediction_v1.json").read_text())
    (fit if args.fit else evaluate)(cfg,ROOT/cfg["output_root"])
