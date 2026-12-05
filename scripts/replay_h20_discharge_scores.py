"""Saved-checkpoint inference replay, without optimization or simulation."""
from pathlib import Path
import sys
import json
from collections import defaultdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.behavior.discharge_features import discharge_features
from utils.behavior.discharge_duration import duration_label
from utils.behavior.startup_likelihood import interval_nll
OUT=ROOT/'outputs/behavior_signal_summary/dbh_h20_discharge/predictive_v1'

def main() -> None:
    torch.set_num_threads(2)
    saved=json.loads((OUT/'decision.json').read_text())['scores']
    scalers=json.loads((OUT/'scalers.json').read_text())
    checks=[]
    for seed in (691,692,693):
        pairs=[]
        for row in map(json.loads,(OUT/str(seed)/'discharge_cohorts.jsonl').read_text().splitlines()):
            label=duration_label(row)
            if label['status']=='OK': pairs.append((row,label))
        f=[discharge_features(r) for r,_ in pairs]
        common=np.asarray([x['common'] for x in f],dtype=np.float32)
        oracle=np.asarray([x['oracle'] for x in f],dtype=np.float32)
        history=np.asarray([x['history'] for x in f],dtype=np.float32)
        shuffled=oracle.copy(); groups=defaultdict(list)
        for i,(r,_) in enumerate(pairs):
            groups[(r['features']['intersection_id'],int(r['onset']//300),len(r['cohort']))].append(i)
        rng=np.random.default_rng(791)
        for ids in groups.values(): shuffled[ids]=oracle[rng.permutation(ids)]
        lo,hi,event=[torch.tensor([l[k] for _,l in pairs],dtype=t) for k,t in
                     [('lower',torch.float64),('upper',torch.float64),('event',torch.bool)]]
        for variant,extra in [('traffic',oracle*0),('oracle',oracle),('shuffled',shuffled),('history',history)]:
            scaler=scalers[variant]
            x=torch.tensor((np.column_stack((common,extra))-np.asarray(scaler['mean'],dtype=np.float32))/np.asarray(scaler['std'],dtype=np.float32))
            for model_seed in (781,782,783):
                model=torch.nn.Sequential(torch.nn.Linear(20,32),torch.nn.Tanh(),torch.nn.Linear(32,2))
                model.load_state_dict(torch.load(OUT/f'{variant}_{model_seed}.pt',map_location='cpu',weights_only=True))
                model.eval()
                with torch.no_grad(): score=float(interval_nll(model(x),lo,hi,event))
                original=next(r['nll'] for r in saved if (r['variant'],r['model_seed'],r['simulation_seed'])==(variant,model_seed,seed))
                checks.append(dict(seed=seed,variant=variant,model_seed=model_seed,score=score,error=abs(score-original)))
    result=dict(status='PASS' if max(r['error'] for r in checks)<1e-8 else 'FAIL',
                count=len(checks),max_absolute_error=max(r['error'] for r in checks),checks=checks,
                new_training=False,control_effect='UNTESTED')
    with (OUT/'checkpoint_replay_audit.json').open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
    assert result['status']=='PASS'

if __name__=='__main__': main()
