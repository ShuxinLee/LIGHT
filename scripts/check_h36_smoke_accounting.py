"""Post-stage read-only cross-receipt accounting; never reruns a live auditor."""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h33_live_gate import digest,save_new,stamp


def main() -> None:
    parent=ROOT/"outputs/behavior_signal_summary/dbh_h36/live_smoke_v1"
    output=parent/"closure_accounting_v1"
    output.mkdir(exist_ok=False)
    names=["registration.json","independent_audit.json","controller_result.json","runtime_receipts/result.json","runtime_receipts/cohorts.jsonl.gz","runtime_receipts/labels.jsonl.gz"]
    hashes={str((parent/n).relative_to(ROOT)):digest(parent/n) for n in names}
    hashes[str(Path(__file__).relative_to(ROOT))]=digest(Path(__file__))
    save_new(output/"registration.json",{"registered_utc":stamp(),"hashes":hashes,"read_only":True,"traffic_ticks":0,"fit_updates":0})
    audit=json.loads((parent/"independent_audit.json").read_text())
    result=json.loads((parent/"runtime_receipts/result.json").read_text())
    controller=json.loads((parent/"controller_result.json").read_text())
    cfg=json.loads((parent/"registration.json").read_text())["settings"]
    checks=0

    def check(condition:bool) -> None:
        nonlocal checks
        checks+=1
        if not condition:
            raise AssertionError(f"independent closure accounting check{checks}")

    check(audit["checks_passed"]==sum(audit["pass_categories"].values())==1291365)
    check(audit["checks_failed"]==sum(audit["fail_categories"].values())==0)
    check(audit["status"]=="PASS" and not audit["necessary_failures"])
    check(result["ticks"]==audit["ticks"]==600 and result["seed"]==cfg["smoke_seed"]==36100)
    check(controller["status"]=="LIVE_SMOKE_PASS_REQUIRES_SEPARATE_FIT_COLLECTION_REGISTRATION")
    check(result["rl_updates"]==result["prediction_fit_updates"]==0)
    check(audit["collision_count"]==audit["teleport_count"]==0)
    check(not any(cfg[k] for k in ("training_collection_authorized","prediction_fit_authorized","heldout_authorized","rl_training_authorized","closed_loop_authorized","formal_authorized")))
    counts,styles=Counter(),Counter()
    with gzip.open(parent/"runtime_receipts/cohorts.jsonl.gz","rt") as starts,gzip.open(parent/"runtime_receipts/labels.jsonl.gz","rt") as labels:
        for index,(s,l) in enumerate(zip(starts,labels)):
            cohort,label=json.loads(s),json.loads(l)
            check(cohort["time"]==index*20 and cohort["decision"]==index*2)
            check(label["start_time"]==cohort["time"] and label["time"]==cohort["time"]+80)
            check(len(label["rows"])==len(cohort["samples"]))
            for current,observed in zip(cohort["samples"],label["rows"]):
                check(all(observed[k]==v for k,v in current.items()))
                check(200.<observed["physical"][0] and len(observed["physical"])==23 and len(observed["plan"])==2)
                check(observed["arrival_event"] in (0,1) and observed["arrival_censored"]==(observed["arrival_event"]==0))
                check((0.<observed["arrival_restricted_time"]<=80.) if observed["arrival_event"] else observed["arrival_restricted_time"]==80.)
                counts["rows"]+=1
                counts["events"]+=observed["arrival_event"]
                counts["censored"]+=observed["arrival_censored"]
                styles[str(observed["style"])]+=1
            counts["cohorts"]+=1
        check(not starts.readline() and not labels.readline())
    check(counts["cohorts"]==result["complete_cohorts"]==audit["complete_cohorts"]==12)
    check(counts["rows"]==result["sample_rows"]==audit["sample_rows"]==1485)
    check(counts["events"]==audit["event_rows"]==1041 and counts["censored"]==audit["censored_rows"]==444)
    check(dict(styles)==audit["style_rows"] and sum(styles.values())==1485)
    for name,sha in hashes.items():
        check(digest(ROOT/name)==sha)
    save_new(output/"result.json",{"status":"PASS","checks_passed":checks,"checks_failed":0,"counts":dict(counts),"style_rows":dict(styles),"finished_utc":stamp(),"gain_established":False,"traffic_or_fit_executed":False})
    print(json.dumps({"status":"PASS","checks_passed":checks,"counts":dict(counts)}))


if __name__=="__main__":
    main()
