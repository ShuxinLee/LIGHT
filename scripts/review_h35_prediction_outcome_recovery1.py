"""Local review recovery: include installed quantile=None default; no result/gate change."""
from __future__ import annotations

from collections import Counter,defaultdict
from datetime import datetime
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import joblib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_h33_live_gate import Review,digest
from scripts.run_h33_live_gate import save_new,stamp


def read_rows(parent:Path,seed:int) -> list[dict]:
    with gzip.open(parent/f"s{seed}"/"runtime_receipts/labels.jsonl.gz","rt") as stream:
        return [row for line in stream for row in json.loads(line)["rows"]]


def manual_inputs(rows:list[dict],arm:str) -> np.ndarray:
    array=np.zeros((len(rows),26),float)
    for index,row in enumerate(rows):
        array[index,:23]=row["physical"]
        style=row["style"] if arm=="behavior" else row["permuted_style"] if arm=="permutation" else None
        if style is not None:
            array[index,23+style]=1.
    return array


def manual_tree_forward(model:object,x:np.ndarray) -> float:
    result=float(model._baseline_prediction[0,0])
    for stage in model._predictors:
        nodes=stage[0].nodes
        index=0
        while not nodes[index]["is_leaf"]:
            node=nodes[index]
            if node["is_categorical"]:
                raise ValueError("unexpected categorical split outside registered numpy inputs")
            value=x[int(node["feature_idx"])]
            left=bool(node["missing_go_to_left"]) if np.isnan(value) else value<=node["num_threshold"]
            index=int(node["left"] if left else node["right"])
        result+=float(nodes[index]["value"])
    return result


def predictions(bundle:object,rows:list[dict],review:Review,sample_count:int=64) -> dict:
    outputs={}
    selected=sorted(range(len(rows)),key=lambda i:hashlib.sha256(f"audit:{rows[i]['seed']}:{rows[i]['decision']}:{rows[i]['vehicle']}".encode()).hexdigest())[:sample_count]
    for arm in ("physical","behavior","permutation"):
        x=manual_inputs(rows,arm)
        result=np.empty((len(rows),3,2))
        for target,models in enumerate(bundle.models[arm]):
            for head,model in enumerate(models):
                values=model.predict(x)
                for index in selected:
                    review.close("independent_tree_forward",float(values[index]),manual_tree_forward(model,x[index]),[arm,target,head,index])
                result[:,target,head]=np.clip(values,0.,1. if head==0 else 10.)
        if arm!="physical":
            missing=np.array([row["style"] is None for row in rows])
            result[missing]=outputs["physical"][missing]
        outputs[arm]=result
    return outputs


def recompute_metrics(rows:list[dict],pred:np.ndarray) -> dict:
    metrics={}
    for target,name in enumerate(("arrival","release","start")):
        indices=[i for i,r in enumerate(rows) if r["eligible"][target]]
        y=np.array([rows[i]["event"][target] for i in indices])
        t=np.array([rows[i]["restricted_time"][target] for i in indices])
        metrics[name+"_rows"]=len(indices)
        metrics[name+"_brier"]=float(np.square(pred[indices,target,0]-y).sum()/len(indices))
        metrics[name+"_restricted_time_mae"]=float(np.abs(pred[indices,target,1]-t).sum()/len(indices))
    count=defaultdict(lambda:[0.,0.])
    false=0
    for i,row in enumerate(rows):
        values=count[(row["decision"],row["movement"])]
        values[0]+=float(pred[i,1,0])
        values[1]+=row["event"][1]
        false+=pred[i,1,0]>=.5 and row["event"][1]==0
    metrics["release_count_mae"]=sum(abs(a-b) for a,b in count.values())/(180*192)
    metrics["false_release_rate"]=false/len(rows)
    metrics["nonempty_current_groups"]=len(count)
    return metrics


def main() -> None:
    started=time.monotonic()
    cfg=json.loads((ROOT/"experiments/h35-individual-arrival-release/settings_fixedtime_v1.json").read_text())
    parent=ROOT/cfg["output_root"]
    output=parent/"outcome_review_default_recovery1"
    output.mkdir(exist_ok=False)
    reg=json.loads((parent/"registration.json").read_text())
    manifest=json.loads((parent/"model_manifest.json").read_text())
    controller=json.loads((parent/"controller_result.json").read_text())
    decision=json.loads((parent/"prediction_decision.json").read_text())
    evidence=[Path(__file__),parent/"model_manifest.json",parent/"predictors.joblib",parent/"predictive_metrics_by_seed.csv",parent/"prediction_decision.json",
        parent/"outcome_review_v1/registration.json",parent/"outcome_review_v1/independent_outcome_review.json",ROOT/"scripts/review_h35_prediction_outcome.py"]
    original_hashes={str(p.relative_to(ROOT)):digest(p) for p in evidence}
    save_new(output/"registration.json",{"registered_utc":stamp(),"hashes":original_hashes,"new_traffic_authorized":False})
    review=Review()
    for group in ("hashes","protected_hashes","library_hashes","runtime_hashes"):
        for name,sha in reg[group].items():
            path=Path(name) if name.startswith("/") else ROOT/name
            review.check("all_registered_inputs_unchanged",digest(path)==sha,name)
    review.check("frozen_model_sha",digest(parent/"predictors.joblib")==manifest["model_sha"]==decision["model_sha"])
    for result in controller["outcomes"]:
        seed=result["seed"]
        path=parent/f"s{seed}"
        audit=json.loads((path/"independent_audit.json").read_text())
        review.check("all_collection_gates_pass",result["status"]=="COMPLETED" and audit["status"]=="PASS" and not audit["checks_failed"] and not audit["necessary_failures"])
        review.check("scalar_checks_sum",audit["checks_passed"]==sum(audit["pass_categories"].values()))
        for name,sha in json.loads((path/"sync_manifest.json").read_text())["hashes"].items():
            review.check("all_receipt_sha",digest(ROOT/name)==sha,name)
    training=[r for seed in cfg["train_seeds"] for r in read_rows(parent,seed)]
    review.check("training_rows_count",len(training)==manifest["training_rows"])
    for target,receipt in enumerate(manifest["training_receipts"]):
        keys=sorted(hashlib.sha256(f"{r['seed']}:{r['decision']}:{r['vehicle']}".encode()).hexdigest() for r in training if r["eligible"][target])[:100000]
        review.check("outcome_independent_training_selection",receipt["rows"]==len(keys) and receipt["selected_row_keys_sha"]==hashlib.sha256("\n".join(keys).encode()).hexdigest())
    model=joblib.load(parent/"predictors.joblib")
    split_counts={}
    for arm in ("physical","behavior","permutation"):
        for target,heads in enumerate(model.models[arm]):
            for head,estimator in enumerate(heads):
                review.check("actual_model_budget",estimator.get_params()==dict(cfg["predictor"],categorical_features="from_dtype",interaction_cst=None,max_features=1.0,monotonic_cst=None,n_iter_no_change=10,quantile=None,scoring="loss",tol=1e-7,validation_fraction=.1,verbose=0,warm_start=False))
                # Source defaults may vary by installed version; compare every frozen key separately.
                for key,value in cfg["predictor"].items():
                    review.check("frozen_hyperparameter",estimator.get_params()[key]==value,[arm,target,head,key])
                nodes=[stage[0].nodes for stage in estimator._predictors]
                split_counts[f"{arm}:{target}:{head}"]=sum(int(np.sum((~r["is_leaf"].astype(bool)) & (r["feature_idx"]>=23))) for r in nodes)
                review.check("actual_numerical_input_dimensions",estimator.n_features_in_==26 and len(nodes)==80)
    calibration=[r for seed in cfg["calibration_seeds"] for r in read_rows(parent,seed)]
    cpred=predictions(model,calibration,review)
    for arm in cpred:
        for target,name in enumerate(("arrival","release","start")):
            indices=[i for i,r in enumerate(calibration) if r["eligible"][target]]
            errors=np.abs(cpred[arm][indices,target,1]-np.array([calibration[i]["restricted_time"][target] for i in indices]))
            review.close("calibration_quantile_rebuild",manifest["diagnostic_bounds"][arm][name+"_abs_error_90pct"],float(np.quantile(errors,.9,method="higher")))
    with (parent/"predictive_metrics_by_seed.csv").open() as stream:
        recorded={(int(r["seed"]),r["arm"]):r for r in csv.DictReader(stream)}
    paired,known_style_counts=[],{}
    for seed in cfg["holdout_seeds"]:
        rows=read_rows(parent,seed)
        outputs=predictions(model,rows,review)
        known_style_counts[str(seed)]=dict(Counter(str(r["style"]) for r in rows))
        review.check("style_inputs_actually_nonzero",sum(r["style"] is not None for r in rows)==len(rows) and np.count_nonzero(manual_inputs(rows,"behavior")[:,23:])==len(rows))
        values={arm:recompute_metrics(rows,outputs[arm]) for arm in outputs}
        for arm,m in values.items():
            for key,expected in m.items():
                observed=float(recorded[(seed,arm)][key])
                review.close("independent_all_metric_arithmetic",observed,float(expected),[seed,arm,key])
        base,bh,placebo=values["physical"],values["behavior"],values["permutation"]
        gain=100*(base["release_count_mae"]-bh["release_count_mae"])/base["release_count_mae"]
        pgain=100*(placebo["release_count_mae"]-bh["release_count_mae"])/placebo["release_count_mae"]
        actual=next(p for p in decision["paired"] if p["seed"]==seed)
        review.close("paired_seed_rate",actual["behavior_vs_physical_count_mae_improvement_percent"],gain)
        review.close("paired_seed_placebo_rate",actual["behavior_vs_permutation_count_mae_improvement_percent"],pgain)
        paired.append(gain)
        first=re.search(r"\[([^\]]+)\] H35 seed="+str(seed)+r" time=10",(parent/f"s{seed}/runtime_receipts/run.log").read_text())
        review.check("fit_before_actual_holdout_log",first is not None and datetime.fromisoformat(manifest["finished_utc"])<datetime.fromisoformat(first[1]))
    review.close("paired_mean_not_grandmean",decision["paired_seed_improvement_mean_percent"],float(np.mean(paired)))
    review.check("original_prediction_failure_not_promoted",decision["status"]=="FAIL_REGISTERED_PREDICTION_GATE" and not decision["control_gain_established"] and not decision["closed_loop_authorized"])
    for name,sha in original_hashes.items():
        review.check("review_sources_and_outputs_unchanged",digest(ROOT/name)==sha,name)
    report={"status":"PASS" if not review.fail_counts else "FAIL","finished_utc":stamp(),"wall_seconds":time.monotonic()-started,
        "checks_passed":sum(review.pass_counts.values()),"checks_failed":sum(review.fail_counts.values()),
        "pass_categories":review.pass_counts,"fail_categories":review.fail_counts,"failures":review.failures,
        "style_feature_split_counts":split_counts,"heldout_known_style_rows":known_style_counts,
        "prediction_gate_retained":decision["status"],"new_simulation_ticks":0,"control_gain_established":False}
    save_new(output/"independent_outcome_review.json",report)
    print(json.dumps({k:report[k] for k in ("status","checks_passed","checks_failed","style_feature_split_counts")}))
    if review.fail_counts:
        raise SystemExit(1)


if __name__=="__main__":
    main()
