"""Frozen discharge duration prediction, derived isolated execution harness."""
from pathlib import Path
import sys
import json
from collections import defaultdict, Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_startup_prediction as harness
from scripts import run_h20_predictive_gate as base
OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_discharge/predictive_v1'
SEEDS = (681,682,683,691,692,693)

def child(seed: int) -> None:
    from utils.behavior.discharge_collector import DischargeCollector
    import utils.behavior.startup_prediction_collector as module
    module.StartupPredictionCollector = DischargeCollector
    harness_child(seed)

harness_child = harness.child

def fit() -> dict:
    import numpy as np
    import torch
    from utils.behavior.discharge_features import discharge_features
    from utils.behavior.discharge_duration import duration_label
    from utils.behavior.startup_likelihood import interval_nll
    torch.set_num_threads(2)
    data, samples, changes = {}, {}, {}
    for seed in SEEDS:
        rows = list(map(json.loads,(OUT/str(seed)/'discharge_cohorts.jsonl').read_text().splitlines()))
        selected=[]; counts=Counter()
        for row in rows:
            label=duration_label(row); counts[label['status']]+=1
            if label['status']=='UNAVAILABLE_EARLIEST_CENSOR_TIME':
                raise ValueError(f'unknown censor time seed{seed}')
            if label['status']=='OK': selected.append((row,label))
        assert sum(label['event'] for _,label in selected)>=100
        samples[seed]=dict(counts)
        f=[discharge_features(row) for row,_ in selected]
        common=np.array([v['common'] for v in f],dtype=np.float32)
        oracle=np.array([v['oracle'] for v in f],dtype=np.float32)
        history=np.array([v['history'] for v in f],dtype=np.float32)
        shuffled=oracle.copy(); groups=defaultdict(list)
        for i,(row,_) in enumerate(selected):
            groups[(row['features']['intersection_id'],int(row['onset']//300),len(row['cohort']))].append(i)
        rng=np.random.default_rng(791)
        for idx in groups.values(): shuffled[idx]=oracle[rng.permutation(idx)]
        changes[seed]=float(np.any(shuffled!=oracle,axis=1).mean())
        data[seed]={v:np.column_stack((common,extra)) for v,extra in
                    [('traffic',oracle*0),('oracle',oracle),('shuffled',shuffled),('history',history)]}
        data[seed].update(lo=np.array([l['lower'] for _,l in selected]),
                          hi=np.array([l['upper'] for _,l in selected]),
                          event=np.array([l['event'] for _,l in selected]))
    scores=[]; scalers={}
    for variant in ('traffic','oracle','shuffled','history'):
        x=np.concatenate([data[s][variant] for s in SEEDS[:3]])
        mean=x.mean(0); std=x.std(0); std[std<1e-6]=1
        scalers[variant]=dict(mean=mean.tolist(),std=std.tolist())
        x=torch.tensor((x-mean)/std)
        lo,hi,event=[torch.tensor(np.concatenate([data[s][k] for s in SEEDS[:3]])) for k in ('lo','hi','event')]
        for model_seed in (781,782,783):
            torch.manual_seed(model_seed)
            model=torch.nn.Sequential(torch.nn.Linear(20,32),torch.nn.Tanh(),torch.nn.Linear(32,2))
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            for epoch in range(20):
                for idx in torch.randperm(len(x)).split(256):
                    opt.zero_grad(); loss=interval_nll(model(x[idx]),lo[idx],hi[idx],event[idx])
                    if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
                    loss.backward(); opt.step()
            torch.save(model.state_dict(),OUT/f'{variant}_{model_seed}.pt')
            with torch.no_grad():
                for s in SEEDS[3:]:
                    d=data[s]
                    value=float(interval_nll(model(torch.tensor((d[variant]-mean)/std)),
                        torch.tensor(d['lo']),torch.tensor(d['hi']),torch.tensor(d['event'])))
                    if not np.isfinite(value): raise ValueError('nonfinite test loss')
                    scores.append(dict(variant=variant,model_seed=model_seed,simulation_seed=s,nll=value))
            base.save(OUT/'fit_progress.json',dict(completed=len(scores)//3,total=12))
    comparisons=[]
    for method,control in [('oracle','traffic'),('oracle','shuffled'),('history','traffic')]:
        gains=[]; differences=[]
        for s in SEEDS[3:]:
            avg={v:float(np.mean([r['nll'] for r in scores if r['simulation_seed']==s and r['variant']==v])) for v in (method,control)}
            if avg[control]<=0: raise ValueError('INCONCLUSIVE_SCALE')
            gains.append(100*(avg[control]-avg[method])/avg[control]); differences.append(avg[method]-avg[control])
        comparisons.append(dict(method=method,baseline=control,seed_gains_percent=gains,
            raw_loss_differences=differences,mean_gain_percent=float(np.mean(gains)),
            passed=bool(np.mean(gains)>=1 and sum(g>0 for g in gains)>=2 and min(gains)>=-5)))
    safe=all(json.loads((OUT/str(s)/'safety.json').read_text())['gate_pass'] for s in SEEDS)
    eligible=safe and min(changes.values())>=.1
    base.save(OUT/'scalers.json',scalers)
    return dict(scores=scores,comparisons=comparisons,samples=samples,shuffle_fraction=changes,
        oracle_gate_pass=eligible and all(c['passed'] for c in comparisons[:2]),
        history_gate_pass=eligible and comparisons[2]['passed'],physical_safety_all_pass=safe,
        policy_training_authorized=False,control_gain='UNTESTED')

def main() -> None:
    harness.OUT=OUT; harness.SEEDS=SEEDS; harness.__file__=__file__
    harness.child=child; harness.fit=fit
    if '--child' not in sys.argv:
        paths=['scripts/run_h20_discharge_prediction.py','scripts/run_h20_startup_prediction.py',
            'utils/behavior/discharge_collector.py','utils/behavior/discharge_cohort.py',
            'utils/behavior/discharge_duration.py','utils/behavior/discharge_features.py',
            'utils/behavior/exact_startup.py','experiments/h20-service-dynamics/protocol_discharge_prediction_v1.md']
        hashes={p:base.digest(ROOT/p) for p in paths}
        OUT.parent.mkdir(parents=True,exist_ok=True)
        with (OUT.parent/'predictive_v1_registration.json').open('x') as stream:
            json.dump(dict(hashes=hashes,train=list(SEEDS[:3]),test=list(SEEDS[3:])),stream,indent=2)
        harness.main()
        assert all(base.digest(ROOT/p)==h for p,h in hashes.items())
        base.save(OUT/'extended_hash_audit.json',dict(passed=True))
    else: harness.main()

if __name__=='__main__': main()
