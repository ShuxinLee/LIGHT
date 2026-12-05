"""Bounded tail/accounting review only; no original auditor or simulation rerun."""

from __future__ import annotations

import argparse
from collections import deque
import gzip
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_h32_architecture import digest, save_new, stamp, verify


def run() -> None:
    cfg=json.loads((ROOT/"experiments/h32-pareto-asymmetric-ppo/settings_genuine_update_recording_recovery1.json").read_text())
    out=ROOT/cfg["output_root"]; review=out/"negative_receipt_review_v1"; review.mkdir(exist_ok=False)
    reg=json.loads((out/"registration.json").read_text()); verify(reg)
    manifest=json.loads((out/"sync_manifest.json").read_text())
    protected={**reg["hashes"],**reg["protected_hashes"],**reg["library_hashes"],**manifest["hashes"]}
    registration={"registered_utc":stamp(),"hashes":{p.relative_to(ROOT).as_posix():digest(p) for p in
        (Path(__file__),ROOT/"experiments/h32-pareto-asymmetric-ppo/protocol_failed_probe_receipt_review_v1.md")},
        "protected_hashes":protected,"library_hashes":{np.__file__:digest(Path(np.__file__))},
        "tail_parsed_rows_per_arm":21,"no_simulation":True}
    save_new(review/"registration.json",registration); verify(registration)
    checks:dict[str,bool]={}; receipts=[]; action_sequences=[]
    controller=json.loads((out/"controller_result.json").read_text())
    checks["four_failed_child_codes"]=controller["child_returncodes"]=={a:1 for a in cfg["arms"]}
    checks["original_audit_failed_retained"]=controller["status"]=="FAILED" and controller["audit_returncode"]==1
    source=ROOT/cfg["source_output_root"]
    source_review=json.loads((source/"independent_review.json").read_text())
    checks["source616_preserved"]=source_review["checks_passed"]==616 and source_review["checks_failed"]==0
    checks["source22_preserved"]="Ran 22 tests" in (source/"software.log").read_text() and (source/"software.log").read_text().rstrip().endswith("OK")
    checks["source_failed_v1_preserved"]=json.loads((ROOT/"outputs/behavior_signal_summary/dbh_h32/genuine_update_source_v1/software_result.json").read_text())["returncode"]==1
    for arm in cfg["arms"]:
        audit=json.loads((out/(arm+"_independent_audit.json")).read_text()); d=out/"runtime_receipts"/arm
        partial=json.loads((d/"partial_result.json").read_text())
        expected={"budget:complete","safety:zero","update:one_round","buffer:56_residual",
                  "native:16_updates" if arm=="native_ppo" else "candidate:update_present"}
        checks[arm+":exact_expected_failures"]=set(audit["failure_examples"])==expected and audit["checks_failed"]==5
        checks[arm+":category_arithmetic"]=sum(v[0] for v in audit["categories"].values())==audit["checks_passed"] and sum(v[1] for v in audit["categories"].values())==audit["checks_failed"]
        checks[arm+":no_update"]=audit["traffic_updates"]==partial["traffic_updates"]==audit["attempts"]==audit["committed"]==0
        with gzip.open(d/"ticks.jsonl.gz","rt") as f: tail=deque(f,maxlen=21)
        raw=[json.loads(line) for line in tail]; metric_error=0.
        for index,row in enumerate(raw):
            checks[f"{arm}:clock:{index}"]=row["time"]==(row["decision"]*20+row["interval_tick"]+1)*.5
            qs=[]; ds=[]
            for node,n in row["nodes"].items():
                roads=n["roads"]
                q=sum(sum(s<.1 for s in row["lanes"][l]["speeds"]) for road in roads for l in road)
                values=[]
                for road in roads:
                    values.append(sum(1-sum(row["lanes"][l]["speeds"])/len(row["lanes"][l]["speeds"])/row["lanes"][l]["limit"] if row["lanes"][l]["speeds"] else 0. for l in road)/len(road))
                delay=sum(values)/len(values); qs.append(q); ds.append(delay)
                checks[f"{arm}:node_metric:{index}:{node}"]=abs(q-n["queue"])<1e-9 and abs(delay-n["delay"])<1e-9
            metric_error=max(metric_error,abs(sum(qs)/16-row["queue"]),abs(sum(ds)/16-row["delay"]))
            for i,reward in enumerate(row["reward_raw"]):
                roads=reward["incoming_detector_queue"]; q=sum(sum(r)/len(r) for r in roads)/len(roads)
                p=sum(reward["incoming_counts"])-sum(reward["outgoing_counts"])
                denom=max(1,len(reward["incoming_counts"])+len(reward["outgoing_counts"]))
                expected_reward=float(np.float32(min(200,max(-200,-q-abs(p)/denom))))
                checks[f"{arm}:reward:{index}:{i}"]=expected_reward==reward["actual_reward"]==row["native_agent_rewards"][i]
        last=raw[-1]; ids=sorted(last["route_type_guards"])
        checks[arm+":tail_native_failure"]=last["time"]==partial["safety_failure"]["time"]==1033. and last["teleports"]==partial["safety_failure"]["teleports"]==["1.89"] and last["collisions"]==[]
        checks[arm+":tail_metric_error"]=metric_error<cfg["metric_tolerance"]
        with gzip.open(d/"intervals.jsonl.gz","rt") as f: actions=[json.loads(line)["actions"] for line in f]
        action_sequences.append(actions); checks[arm+":103_actual_decisions"]=len(actions)==103
        receipts.append({"arm":arm,"actual_ticks":partial["actual_ticks"],"tail_parsed_ticks":len(raw),
            "first_teleport_time":last["time"],"teleport_ids":last["teleports"],"zero_traffic_updates":True,
            "unfinished_current_vehicle_ids":ids,"unfinished_current_vehicle_count":len(ids),
            "completed_trips_partial_summary":"UNAVAILABLE_IN_PARTIAL_RESULT",
            "completed_only_travel_time_partial_summary":"UNAVAILABLE_IN_PARTIAL_RESULT",
            "last_queue":last["queue"],"last_signed_dimensionless_delay":last["delay"],
            "tail_metric_max_error":metric_error,"original_checks_passed":audit["checks_passed"],
            "original_checks_failed":audit["checks_failed"],"actual_wall_seconds":partial["wall_seconds"]})
    checks["four_paired_action_prefixes_equal"]=all(a==action_sequences[0] for a in action_sequences)
    verify(registration)
    failed=sum(not v for v in checks.values())
    decision={"status":"NEGATIVE_RECEIPTS_VERIFIED" if not failed else "UNEXPECTED_REVIEW_FAILURE",
        "checks":checks,"checks_passed":len(checks)-failed,"checks_failed":failed,"receipts":receipts,
        "close_registered_engineering_direction":not failed,"trained_policy_ineffective_proven":False,
        "behavior_effect_absent_proven":False,"screen_authorized":False,"finished_utc":stamp()}
    save_new(review/"independent_review.json",decision)
    print(json.dumps({k:v for k,v in decision.items() if k not in ("checks","receipts")}))
    if failed: raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--review",required=True,action="store_true"); p.parse_args(); run()
