"""Same independent raw audit, scalar-reset repair only; explicit new settings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import audit_h32_genuine_update_probe as original
from scripts.check_h32_architecture import digest, save_new, stamp, verify
from utils.traffic.h32_update_recording_recovery1 import explicit_targets

original.explicit_targets=explicit_targets
SETTINGS=ROOT/"experiments/h32-pareto-asymmetric-ppo/settings_genuine_update_recording_recovery1.json"


def source_review() -> None:
    from tests.test_h32_update_recording import transaction_fixture
    from utils.traffic.h32_update_recording import TransactionObserver
    from utils.traffic.pareto_asymmetric_ppo import guarded_transaction
    cfg=json.loads(SETTINGS.read_text()); out=ROOT/cfg["source_output_root"]
    reg=json.loads((out/"registration.json").read_text()); verify(reg); checks=original.Checks()
    log=(out/"software.log").read_text(); checks.add("source:same21plus1","Ran 22 tests" in log and log.rstrip().endswith("OK"))
    rng=np.random.default_rng(cfg["software_seed"])
    for shape in ((1024,16,3),(1024,)):
        s=rng.normal(size=shape); v=rng.normal(size=shape); n=rng.normal(size=shape)
        terminal=[False]*1024; terminal[539]=True; reset=[(i+1)%180==0 for i in range(1024)]
        adv,target=explicit_targets(s,v,n,terminal,reset)
        for t in (0,179,180,539,540,1023):
            end=next((j for j in range(t,1024) if reset[j]),1023); expected=np.zeros_like(s[t]); w=1.
            for j in range(t,end+1):
                expected=expected+w*(s[j]+.99*(not terminal[j])*n[j]-v[j]); w*=.99*.95
                if terminal[j]: break
            for error in np.asarray(expected-adv[t]).reshape(-1): checks.add("forward:gae",abs(error)<1e-11)
            for error in np.asarray(expected+v[t]-target[t]).reshape(-1): checks.add("forward:target",abs(error)<1e-11)
    m,a,c,f=transaction_fixture(); rows=[]; wrapped=TransactionObserver(rows.append).wrap(guarded_transaction)
    wrapped(m,a,c,*f()); wrapped(m,a,c,*f(True))
    for row in rows: original.check_transaction(row,checks)
    checks.add("observed:nonempty_rejection",rows[0]["result"]["committed"] and not rows[1]["result"]["committed"] and min(rows[1]["before_optimizer_entries"])>0)
    save_new(out/"observer_fixture.json",rows)
    receipt={"status":"SOURCE_RECORDING_PASS" if not checks.failed else "SOURCE_RECORDING_FAIL",**checks.result(),"finished_utc":stamp(),"traffic_ticks":0}
    save_new(out/"independent_review.json",receipt); print(json.dumps(receipt))
    if checks.failed: raise SystemExit(1)


def audit() -> None:
    import xml.etree.ElementTree as ET
    cfg=json.loads(SETTINGS.read_text()); out=ROOT/cfg["output_root"]
    reg=json.loads((out/"registration.json").read_text()); verify(reg); checks=original.Checks()
    for p,h in reg["runtime_hashes"].items(): checks.add("input:runtime",digest(Path(p))==h)
    manifest=json.loads((out/"sync_manifest.json").read_text())
    for p,h in manifest["hashes"].items(): checks.add("output:sync",digest(ROOT/p)==h)
    base=out/"runtime_receipts"
    static={v.attrib["id"]:(v.find("route").attrib["edges"].split(),v.attrib.get("type")) for v in ET.parse(base/"inputs/traffic.rou.xml").getroot().findall("vehicle")}
    arms=[]
    for arm in cfg["arms"]:
        r=original.audit_arm(base/arm,arm,cfg,static); save_new(out/(arm+"_independent_audit.json"),r); arms.append(r)
        print(json.dumps({k:v for k,v in r.items() if k not in ("categories","unfinished_preserved")}),flush=True)
    status="GENUINE_UPDATE_ENGINEERING_PASS" if not checks.failed and all(a["checks_failed"]==0 for a in arms) else "ENGINEERING_FAIL"
    result={"status":status,"hash_audit":checks.result(),"arms":[{k:v for k,v in a.items() if k!="unfinished_preserved"} for a in arms],"finished_utc":stamp(),"screen_authorized":False,"control_gain_verified":False}
    save_new(out/"independent_audit.json",result)
    if status!="GENUINE_UPDATE_ENGINEERING_PASS": raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source-review",action="store_true"); g.add_argument("--audit",action="store_true"); args=p.parse_args()
    if args.source_review: source_review()
    else: audit()
