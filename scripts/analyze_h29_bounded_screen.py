"""Frozen paired H29E screen arithmetic; never calls smoke performance evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1'
METRICS=('queue','delay','travel_time','throughput')


def paired_gains(method:list[dict[str,Any]],baseline:list[dict[str,Any]])->dict[str,Any]:
    result={}
    for metric in METRICS:
        values=[]
        for m,b in zip(method,baseline):
            if m[metric] is None or b[metric] is None or b[metric]<=0:
                values.append(None)
            else:
                direction=1 if metric=='throughput' else -1
                values.append(direction*(m[metric]-b[metric])/b[metric]*100)
        available=all(v is not None for v in values)
        result[metric]={'paired_pct':values,'mean_pct':float(np.mean(values)) if available else None,
                        'std_pct':float(np.std(values,ddof=1)) if available else None,
                        'positive_seeds':sum(v is not None and v>0 for v in values)}
    return result


def gate(gains:dict[str,Any],limits:dict[str,Any],increment:bool=False)->bool:
    q=limits['incremental_queue_gain_pct' if increment else 'external_queue_gain_pct']
    d=limits['incremental_delay_gain_pct' if increment else 'external_delay_gain_pct']
    if any(gains[m]['mean_pct'] is None for m in METRICS):return False
    return (gains['queue']['mean_pct']>=q and gains['delay']['mean_pct']>=d and
            gains['queue']['positive_seeds']>=limits['positive_seed_count_per_metric'] and
            gains['delay']['positive_seeds']>=limits['positive_seed_count_per_metric'] and
            gains['travel_time']['mean_pct']>=-limits['travel_time_max_degradation_pct'] and
            gains['throughput']['mean_pct']>=-limits['throughput_max_loss_pct'])


def main()->None:
    audit=json.loads((OUTPUT/'independent_audit.json').read_text())
    if not audit['passed']:raise RuntimeError('no performance promotion after failed engineering audit')
    reg=json.loads((OUTPUT/'registration.json').read_text());cfg=reg['settings']
    by_method={m:[] for m in cfg['learned_arms']+cfg['stateless_arms']};rows=[]
    for spec in reg['runs']:
        runtime=json.loads((ROOT/spec['output_dir']/'runtime.json').read_text())
        test=next(e for e in runtime['episodes'] if e['mode']=='test')
        row={'method':spec['arm'],'train_seed':spec['train_seed'],'test_seed':spec['evaluation_seed'],
             'episodes':50 if spec['arm'] in cfg['learned_arms'] else 0,'horizon_seconds':1800,
             **{m:test[m] for m in METRICS},'unfinished_vehicles':test['unfinished_vehicles'],
             'output_dir':spec['output_dir'],'safe':audit['safety_qualified'][spec['run_name']] and
                 all(e['collisions']==e['teleports']==e['route_errors']==e['type_errors']==0 for e in runtime['episodes'])}
        rows.append(row);by_method[spec['arm']].append(row)
    summary=[]
    for method,values in by_method.items():
        values.sort(key=lambda r:r['test_seed'])
        line={'method':method,'n_seeds':len(values)}
        for metric in METRICS:
            v=[r[metric] for r in values]
            line[metric+'_mean']=float(np.mean(v)) if all(x is not None for x in v) else None
            line[metric+'_std']=float(np.std(v,ddof=1)) if all(x is not None for x in v) else None
        summary.append(line)
    external=['ppo','maxpressure','neutral_nmpc']
    safe=[m for m in external if all(r['safe'] for r in by_method[m])]
    means={r['method']:r for r in summary}
    rankscore={m:0.0 for m in safe}
    for metric in ('queue','delay'):
        for method in safe:
            rank=1+sum(means[m][metric+'_mean']<means[method][metric+'_mean'] for m in safe)
            ties=sum(means[m][metric+'_mean']==means[method][metric+'_mean'] for m in safe)
            rankscore[method]+=(rank+(ties-1)/2)/2
    strongest=min(safe,key=lambda m:(rankscore[m],means[m]['travel_time_mean'] if means[m]['travel_time_mean'] is not None else float('inf'),
                                   -means[m]['throughput_mean'],external.index(m))) if safe else None
    comparisons={}
    for method in by_method:
        for baseline in by_method:
            if method!=baseline:comparisons[method+'__vs__'+baseline]=paired_gains(by_method[method],by_method[baseline])
    backbone=strongest is not None and all(r['safe'] for r in by_method['apc_ddqn']) and gate(comparisons['apc_ddqn__vs__'+strongest],cfg['gates'])
    behavior=(strongest is not None and all(r['safe'] for r in by_method['bh_apc_ddqn']+by_method['apc_ddqn']) and
              gate(comparisons['bh_apc_ddqn__vs__'+strongest],cfg['gates']) and
              gate(comparisons['bh_apc_ddqn__vs__apc_ddqn'],cfg['gates'],True))
    result={'decision':'PASS_SEPARATE_FRESH_CONFIRMATION_REGISTRATION_ONLY' if behavior else 'FAIL_BOUNDED_BEHAVIOR_INCREMENT_SCREEN',
            'backbone_diagnostic_gate_passed':bool(backbone),'behavior_candidate_gate_passed':bool(behavior),
            'strongest_safe_external_baseline':strongest,'external_rank_scores':rankscore,'comparisons':comparisons,
            'n_seeds':3,'short_horizon_seconds':1800,'final_dual10_established':False,'global_optimality_claim':False,
            'confirmation_run_authorized':False,'formal_run_authorized':False}
    for name,data in [('summary_by_seed.csv',rows),('summary_mean_std.csv',summary)]:
        with (OUTPUT/name).open('x',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    with (OUTPUT/'screen_decision.json').open('x',encoding='utf-8') as handle:json.dump(result,handle,indent=2,allow_nan=False)
    report=['# H29E Paired Bounded Screen','',result['decision'],'',
        f'All15 runs independently audited; n=3,50x1800s learned budget, fresh endpoint test only. Strongest safe external baseline: {strongest}.',
        f'Backbone diagnostic PASS: {backbone}; behavior-increment advancement PASS: {behavior}.',
        'Queue uses actual stopped speed<0.1m/s; delay is dimensionless speed loss. No reward ranking or final10% claim.',
        'Percentages use mean paired seed percentages; sample SD and all pairwise results are in screen_decision.json.',
        'Synthetic privileged style/intent input, one network and short censored horizon limit transfer. All seeds retained.',
        'PASS requires separate unchanged fresh confirmation registration; FAIL closes this bounded candidate, no heldout rescue tuning.']
    with (OUTPUT/'screen_summary_report.md').open('x',encoding='utf-8') as handle:handle.write('\n'.join(report)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='comparisons'}))


if __name__=='__main__':main()
