"""Registered feedback-continuation diagnostic, six frozen-policy runs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_h20_multi_actions as base
base.OUT=ROOT/'outputs/behavior_signal_summary/dbh_h20_closed_loop/v1'
base.MODES=('capture','rank5')
base.name=lambda seed: f'changsha4x4_h20_feedback_seed{seed}'
original_child=base.child
base.child=lambda seed,mode: original_child(seed,mode,feedback=True)
base.__file__=__file__
original_digest=base.digest

def registered_digest(path: Path) -> str:
    if Path(path).resolve()==Path(__file__).resolve():
        import hashlib
        paths=(Path(__file__), ROOT/'scripts/run_h20_multi_actions.py',ROOT/'experiments/h20-service-dynamics/protocol_closed_loop_probe_v1.md')
        return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()
    return original_digest(path)

base.digest=registered_digest

def seed_batch(seed: int, hashes: dict, manifest: dict) -> dict:
    d=base.OUT/str(seed)
    try:
        for mode in base.MODES:
            assert all(base.digest(ROOT/p)==h for p,h in hashes.items())
            assert all(base.digest(base.target(seed,mode)/'model'/p).lower()==h.lower() for p,h in manifest.items())
            start=time.monotonic()
            with (d/f'{mode}.log').open('x') as log:
                p=subprocess.Popen([sys.executable,'-u',__file__,'--child',str(seed),mode],env=dict(os.environ,SUMO_HOME='/usr/share/sumo'),stdout=log,stderr=subprocess.STDOUT)
                base.save(d/'status.json',dict(status='RUNNING',pid=p.pid,mode=mode))
                try:
                    code=p.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    p.kill();p.wait();raise
                assert code==0, f'{mode} exit{code}'
            base.save(d/f'{mode}_completed.json',dict(seconds=time.monotonic()-start))
        a,b=([json.loads(s) for s in (d/f'{m}.jsonl').open()] for m in base.MODES)
        assert len(a)==len(b)==1200
        meta=json.loads((d/'rank5_runtime.json').read_text())
        idx,n=meta['index'],meta['phases']
        prefix=base.first_mismatch(a[:600],b[:600]) is None
        requests=all(r['action']==base.expected_action(r['requested'],idx,n,i,b[600]['requested'][idx]) for i,r in enumerate(b))
        costs={}
        clean=all(not r['state']['collision'] and not r['state']['teleport'] for rows in (a,b) for r in rows)
        yellow=all(base.yellow_check(rows) for rows in (a,b))
        for mode,rows in zip(base.MODES,(a,b)):
            costs[mode]={str(end):dict(queue_vehicle_seconds=sum(r['queue']*.5 for r in rows[600:end*2]),lane_speed_loss=sum(r['lane_delay_mean'] for r in rows[600:end*2])/(end*2-600)) for end in (360,600)}
        unchanged=all(base.digest(ROOT/p)==h for p,h in hashes.items())
        result=dict(seed=seed,prefix=prefix,requests=requests,clean=clean,yellow=yellow,hashes_unchanged=unchanged,costs=costs,feedback_action_differences=sum(a[i]['action']!=b[i]['action'] for i in range(620,1200)),passed=prefix and requests and clean and yellow and unchanged)
        base.save(d/'decision.json',result)
        base.save(d/'status.json',dict(status='COMPLETED',passed=result['passed']))
        return result
    except Exception as e:
        base.save(d/'status.json',dict(status='FAILED',error=repr(e)))
        return dict(seed=seed,passed=False,error=repr(e))

base.seed_batch=seed_batch
if __name__=='__main__':
    base.main()
