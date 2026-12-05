"""Freeze and run H36 SOURCE ONLY, including independent real-native-source replay."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h33_live_gate import digest,save_new,stamp,verify


def main() -> None:
    settings=ROOT/"experiments/h36-source-scaled-long-arrival/settings_source_v1.json"
    cfg=json.loads(settings.read_text())
    if cfg["traffic_authorized"] or cfg["future_simulation_authorized"]:
        raise RuntimeError("source protocol does not authorize traffic")
    prior=json.loads((ROOT/cfg["prior_registration"]).read_text())
    verify(prior)
    outcome=json.loads((ROOT/cfg["prior_outcome_review"]).read_text())
    if outcome["status"]!="PASS" or outcome["prediction_gate_retained"]!="FAIL_REGISTERED_PREDICTION_GATE":
        raise RuntimeError("H35 negative outcome must stay independently verified")
    output=ROOT/cfg["output_root"]
    output.mkdir(parents=True,exist_ok=False)
    files=[settings,Path(__file__),ROOT/cfg["protocol"],ROOT/cfg["network_file"],ROOT/cfg["native_collector_config"],
        ROOT/"utils/traffic/source_scaled_long_arrival.py",ROOT/"tests/test_source_scaled_long_arrival.py",ROOT/cfg["prior_outcome_review"],
        ROOT/"outputs/behavior_signal_summary/dbh_h35/prediction_fixedtime_v1/model_manifest.json",
        ROOT/"outputs/behavior_signal_summary/dbh_h35/prediction_fixedtime_v1/predictors.joblib",
        ROOT/"outputs/behavior_signal_summary/dbh_h35/prediction_fixedtime_v1/prediction_decision.json"]
    hashes={str(path.relative_to(ROOT)):digest(path) for path in files}
    save_new(output/"registration.json",{"registered_utc":stamp(),"source_hashes":hashes,"prior_hash_groups":prior,
        "traffic_ticks":0,"no_model_or_gate_fit_from_retired_holdout":True})
    env=dict(os.environ,SUMO_HOME="/usr/share/sumo",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="",PYTHONPATH=str(ROOT))
    run=subprocess.run([sys.executable,"-m","unittest","tests.test_source_scaled_long_arrival","-v"],cwd=ROOT,env=env,
        capture_output=True,text=True,timeout=cfg["source_timeout_seconds"])
    (output/"tests.log").write_text(run.stdout+run.stderr)
    verify(prior)
    for name,sha in hashes.items():
        if digest(ROOT/name)!=sha:
            raise RuntimeError("frozen H36 source changed during tests")
    report={"status":"SOURCE_PASS" if run.returncode==0 else "SOURCE_FAIL","test_code":run.returncode,
        "finished_utc":stamp(),"traffic_ticks":0,"rl_updates":0,"live_runtime_ready":False,
        "control_or_prediction_gain_established":False,"next":"IMPLEMENT_AND_INDEPENDENTLY_REGISTER_ACTUAL_LONG_ARRIVAL_RUNTIME_ONLY_IF_SOURCE_PASS"}
    save_new(output/"source_result.json",report)
    print(json.dumps(report))
    if run.returncode:
        raise SystemExit(1)


if __name__=="__main__":
    main()
