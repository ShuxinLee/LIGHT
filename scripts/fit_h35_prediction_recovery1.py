"""One frozen fit, diagnostic calibration, then fresh paired predictor evaluation."""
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
from typing import Any

import joblib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h33_live_gate import digest,save_new,stamp,verify
from utils.traffic.individual_arrival_release import TARGETS
from utils.traffic.individual_prediction_models import IndividualPredictors,ARMS


def read_rows(output:Path,seeds:list[int]) -> list[dict[str,Any]]:
    result=[]
    for seed in seeds:
        run=output/f"s{seed}"
        decision=json.loads((run/"run_decision.json").read_text())
        if decision["status"]!="COMPLETED":
            raise RuntimeError("incomplete/unsafe dataset cannot fit or test:"+str(seed))
        with gzip.open(run/"runtime_receipts/labels.jsonl.gz","rt") as stream:
            for line in stream:
                result.extend(json.loads(line)["rows"])
    return result


def metrics(rows:list[dict],pred:np.ndarray,decisions:int) -> dict[str,Any]:
    result={}
    for target,name in enumerate(TARGETS):
        eligible=np.asarray([row["eligible"][target] for row in rows],bool)
        truth=np.asarray([row["event"][target] if row["eligible"][target] else 0 for row in rows],float)
        times=np.asarray([row["restricted_time"][target] if row["eligible"][target] else 0 for row in rows],float)
        result[name+"_rows"]=int(eligible.sum())
        result[name+"_brier"]=float(np.mean((pred[eligible,target,0]-truth[eligible])**2)) if eligible.any() else None
        result[name+"_restricted_time_mae"]=float(np.mean(np.abs(pred[eligible,target,1]-times[eligible]))) if eligible.any() else None
    groups=defaultdict(lambda:[0.,0.])
    for row,values in zip(rows,pred):
        key=(row["decision"],row["movement"])
        groups[key][0]+=values[1,0]
        groups[key][1]+=row["event"][1]
    # Missing groups are genuine empty CURRENT cohorts, not unobserved future demand.
    errors=[abs(p-t) for p,t in groups.values()]
    result["release_count_mae"]=float(sum(errors)/(decisions*192))
    result["false_release_rate"]=float(np.mean([(p[1,0]>=.5 and not row["event"][1]) for row,p in zip(rows,pred)])) if rows else None
    result["nonempty_current_groups"]=len(groups)
    return result


def fit(cfg:dict,output:Path) -> None:
    started=time.monotonic()
    verify(json.loads((output/"registration.json").read_text()))
    rows=read_rows(output,cfg["train_seeds"])
    coverage=defaultdict(lambda:{"rows":0,"release_positive":0})
    style_counts=Counter()
    for row in rows:
        key=f"{row['node']}:{row['action']}"
        coverage[key]["rows"]+=1
        coverage[key]["release_positive"]+=row["event"][1]
        style_counts[str(row["style"])]+=1
    save_new(output/"training_coverage.json",{"cells":dict(coverage),"style_rows":style_counts,"total_rows":len(rows),"fit_not_started_at_this_receipt":True})
    if any(style_counts[str(k)]<cfg["gate"]["training_style_rows_min"] for k in range(3)):
        save_new(output/"fit_failure.json",{"reason":"INSUFFICIENT_STYLE_TRAINING_COVERAGE","training_rows":len(rows)})
        raise SystemExit(1)
    model=IndividualPredictors(cfg["predictor"],cfg["train_row_limit"])
    model.fit(rows)
    path=output/"predictors.joblib"
    if path.exists():
        raise RuntimeError("cannot overwrite registered fit")
    joblib.dump(model,path,compress=3)
    calibration=read_rows(output,cfg["calibration_seeds"])
    predictions=model.predict(calibration)
    diagnostic={}
    for arm in ARMS:
        diagnostic[arm]={}
        for target,name in enumerate(TARGETS):
            eligible=np.asarray([row["eligible"][target] for row in calibration])
            values=np.asarray([row["restricted_time"][target] or 0. for row in calibration])
            error=np.abs(predictions[arm][eligible,target,1]-values[eligible])
            diagnostic[arm][name+"_abs_error_90pct"]=float(np.quantile(error,.9,method="higher")) if len(error) else None
    manifest={"finished_utc":stamp(),"model_sha":digest(path),"training_seeds":cfg["train_seeds"],
        "calibration_seeds":cfg["calibration_seeds"],"holdout_unread_at_fit":True,"model_count":18,
        "fit_settings":cfg["predictor"],"training_receipts":model.training_receipts,
        "training_coverage":dict(coverage),"diagnostic_bounds":diagnostic,"physical_safety_certificate":False,
        "training_rows":len(rows),"calibration_rows":len(calibration),"wall_seconds":time.monotonic()-started,
        "process_cpu_seconds":resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        "prediction_pass_is_control_benefit":False}
    save_new(output/"model_manifest.json",manifest)
    print(json.dumps({k:manifest[k] for k in ("model_sha","training_rows","calibration_rows","model_count","wall_seconds")}))


def evaluate(cfg:dict,output:Path) -> None:
    started=time.monotonic()
    manifest=json.loads((output/"model_manifest.json").read_text())
    if digest(output/"predictors.joblib")!=manifest["model_sha"]:
        raise RuntimeError("frozen trained model SHA changed")
    verify(json.loads((output/"registration.json").read_text()))
    model=joblib.load(output/"predictors.joblib")
    records,paired,failures=[],[],[]
    for seed in cfg["holdout_seeds"]:
        rows=read_rows(output,[seed])
        predictions=model.predict(rows)
        values={arm:metrics(rows,predictions[arm],cfg["seconds"]//10) for arm in ARMS}
        unsupported=sorted({f"{r['node']}:{r['action']}" for r in rows if
            manifest["training_coverage"].get(f"{r['node']}:{r['action']}",{}).get("rows",0)<cfg["gate"]["training_cell_rows_min"] or
            manifest["training_coverage"].get(f"{r['node']}:{r['action']}",{}).get("release_positive",0)<cfg["gate"]["training_cell_release_positives_min"]})
        if unsupported:
            failures.append({"seed":seed,"gate":"UNSUPPORTED_TRAINING_CELLS","cells":unsupported})
        for arm in ARMS:
            record={"seed":seed,"arm":arm,**values[arm]}
            for target,name in enumerate(TARGETS):
                eligible=np.asarray([r["eligible"][target] for r in rows])
                truth=np.asarray([r["restricted_time"][target] or 0. for r in rows])
                bound=manifest["diagnostic_bounds"][arm][name+"_abs_error_90pct"]
                record[name+"_diagnostic_bound_coverage"]=float(np.mean(np.abs(predictions[arm][eligible,target,1]-truth[eligible])<=bound)) if bound is not None and eligible.any() else None
            records.append(record)
        baseline,behavior,permutation=values["physical"],values["behavior"],values["permutation"]
        gain=(baseline["release_count_mae"]-behavior["release_count_mae"])/baseline["release_count_mae"]*100 if baseline["release_count_mae"]>0 else None
        placebo_gain=(permutation["release_count_mae"]-behavior["release_count_mae"])/permutation["release_count_mae"]*100 if permutation["release_count_mae"]>0 else None
        paired.append({"seed":seed,"behavior_vs_physical_count_mae_improvement_percent":gain,"behavior_vs_permutation_count_mae_improvement_percent":placebo_gain,
            "release_brier_difference_behavior_minus_physical":behavior["release_brier"]-baseline["release_brier"],
            "false_release_cost_pp":100*(behavior["false_release_rate"]-baseline["false_release_rate"])})
        if gain is None or gain<=0:
            failures.append({"seed":seed,"gate":"POSITIVE_COUNT_GAIN"})
        if placebo_gain is None or placebo_gain<=0:
            failures.append({"seed":seed,"gate":"BEAT_SAME_CAPACITY_PERMUTATION"})
        if behavior["release_brier"]>baseline["release_brier"]:
            failures.append({"seed":seed,"gate":"BRIER_NONWORSE"})
        if paired[-1]["false_release_cost_pp"]>cfg["gate"]["false_release_cost_pp_max"]:
            failures.append({"seed":seed,"gate":"FALSE_RELEASE_COST"})
    gains=[r["behavior_vs_physical_count_mae_improvement_percent"] for r in paired]
    mean=float(np.mean(gains)) if all(v is not None for v in gains) else None
    if mean is None or mean<cfg["gate"]["count_mae_mean_improvement_percent"]:
        failures.append({"gate":"MEAN_PAIRED_COUNT_GAIN_AT_LEAST_5_PERCENT","observed":mean})
    for filename,data in (("predictive_metrics_by_seed.csv",records),("paired_predictive_improvement.csv",paired)):
        with (output/filename).open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    decision={"status":"PREDICTION_PASS_REQUIRES_SEPARATE_CONTROL_REGISTRATION" if not failures else "FAIL_REGISTERED_PREDICTION_GATE",
        "finished_utc":stamp(),"n_independent_holdout_seeds":2,"paired_seed_improvement_mean_percent":mean,
        "paired":paired,"failures":failures,"model_sha":manifest["model_sha"],"wall_seconds":time.monotonic()-started,
        "control_gain_established":False,"closed_loop_authorized":False,"final_dual_ten_percent_established":False,
        "synthetic_labels_privileged_not_real_identification":True}
    save_new(output/"prediction_decision.json",decision)
    print(json.dumps(decision))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fit",action="store_true")
    parser.add_argument("--evaluate",action="store_true")
    args=parser.parse_args()
    if args.fit==args.evaluate:
        raise ValueError("choose one-time fit or fresh heldout evaluation")
    cfg=json.loads((ROOT/"experiments/h35-individual-arrival-release/settings_runtime_recovery1.json").read_text())
    output=ROOT/cfg["output_root"]
    (fit if args.fit else evaluate)(cfg,output)
