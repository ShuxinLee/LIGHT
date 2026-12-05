"""Bounded recording recovery, retaining all failed frozen v1 source artifacts."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_h32_genuine_update_probe as original
from scripts.check_h32_architecture import digest, save_new, stamp, verify
from scripts.run_h31_current_feature_probe import atomic_status

SETTINGS=ROOT/"experiments/h32-pareto-asymmetric-ppo/settings_genuine_update_recording_recovery1.json"
original.SETTINGS=SETTINGS
original.__file__=__file__


def source_check() -> None:
    import numpy as np
    import torch
    cfg=json.loads(SETTINGS.read_text()); out=ROOT/cfg["source_output_root"]
    out.mkdir(parents=True,exist_ok=False)
    prior=json.loads((ROOT/cfg["failed_source_registration"]).read_text()); verify(prior)
    files=[SETTINGS,Path(__file__),ROOT/cfg["protocol"],ROOT/"utils/traffic/h32_update_recording_recovery1.py",
           ROOT/"tests/test_h32_update_recording_recovery1.py",ROOT/"scripts/audit_h32_genuine_update_recording_recovery1.py"]
    reg={"registered_utc":stamp(),"settings":cfg,"hashes":{p.relative_to(ROOT).as_posix():digest(p) for p in files},
        "protected_hashes":{**prior["protected_hashes"],**prior["hashes"],**prior["library_hashes"]},
        "library_hashes":{m.__file__:digest(Path(m.__file__)) for m in (np,torch)},"simulation_ticks":0}
    save_new(out/"registration.json",reg); verify(reg); start=time.monotonic()
    p=subprocess.run([sys.executable,"-m","unittest","tests.test_h32_update_recording_recovery1","-v"],cwd=ROOT,env=original.ENV,capture_output=True,text=True,timeout=240)
    (out/"software.log").write_text(p.stdout+p.stderr)
    verify(reg); save_new(out/"software_result.json",{"returncode":p.returncode,"finished_utc":stamp(),"wall_seconds":time.monotonic()-start,"traffic_ticks":0})
    if p.returncode: raise RuntimeError("bounded recording recovery source failed")
    p=subprocess.run([sys.executable,str(ROOT/"scripts/audit_h32_genuine_update_recording_recovery1.py"),"--source-review"],cwd=ROOT,env=original.ENV,capture_output=True,text=True,timeout=240)
    (out/"review.log").write_text(p.stdout+p.stderr)
    if p.returncode: raise RuntimeError("bounded source independent review failed")
    print(p.stdout)


def run(reg: dict[str,Any]) -> None:
    original.freeze_check(reg); cfg=reg["settings"]; root=Path(cfg["runtime_root"]); out=ROOT/cfg["output_root"]
    with (root/"controller.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/"controller_result.json").exists(): raise RuntimeError("already finished")
        active:dict[str,Any]={}; queue=cfg["arms"].copy(); results={}
        while queue or active:
            while queue and len(active)<2:
                arm=queue.pop(0); d=root/arm
                if json.loads((d/"status.json").read_text())["status"]!="PENDING": raise RuntimeError("stale/claimed requires audit")
                atomic_status(d/"status.json",{"status":"CLAIMED","controller_pid":__import__("os").getpid(),"started_utc":stamp()})
                log=(d/"run.log").open("x")
                p=subprocess.Popen([sys.executable,"-u",str(Path(__file__)),"--child",arm],cwd=ROOT,env=original.ENV,stdout=log,stderr=subprocess.STDOUT)
                active[arm]=(p,log,time.monotonic())
            for arm,(p,log,started) in list(active.items()):
                if p.poll() is None and time.monotonic()-started>cfg["wall_timeout_seconds"]:
                    p.kill(); p.wait(); save_new(root/arm/"timeout.json",{"finished_utc":stamp()})
                if p.poll() is not None:
                    log.close(); results[arm]=p.returncode
                    atomic_status(root/arm/"status.json",{"status":"RAW_COMPLETED_AUDIT_PENDING" if not p.returncode else "FAILED","returncode":p.returncode})
                    del active[arm]
            if active: time.sleep(2)
        synced={}
        for p in root.rglob("*"):
            if not p.is_file() or p.name=="controller.lock": continue
            dest=out/"runtime_receipts"/p.relative_to(root); dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists(): raise RuntimeError("duplicate output")
            shutil.copy2(p,dest)
            if digest(p)!=digest(dest): raise RuntimeError("sync SHA")
            synced[dest.relative_to(ROOT).as_posix()]=digest(dest)
        save_new(out/"sync_manifest.json",{"hashes":synced,"child_returncodes":results,"finished_utc":stamp()})
        original.freeze_check(reg)
        a=subprocess.run([sys.executable,"-u",str(ROOT/"scripts/audit_h32_genuine_update_recording_recovery1.py"),"--audit"],cwd=ROOT,env=original.ENV,capture_output=True,text=True,timeout=cfg["audit_timeout_seconds"])
        (out/"audit.log").write_text(a.stdout+a.stderr)
        receipt={"status":"COMPLETED" if not a.returncode and not any(results.values()) else "FAILED","child_returncodes":results,"audit_returncode":a.returncode,"finished_utc":stamp()}
        save_new(out/"controller_result.json",receipt); print(json.dumps(receipt))


if __name__=="__main__":
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    for name in ("source-check","prepare","run"): g.add_argument("--"+name,action="store_true")
    g.add_argument("--child",choices=["native_ppo","pa","bh","permutation"]); args=p.parse_args()
    if args.source_check: source_check()
    elif args.prepare: original.prepare()
    else:
        cfg=original.cfg_read(); reg=json.loads((ROOT/cfg["output_root"]/"registration.json").read_text())
        if args.child: original.child(reg,args.child)
        else: run(reg)
