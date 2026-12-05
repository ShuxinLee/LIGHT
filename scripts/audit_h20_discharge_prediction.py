"""Independent arithmetic/provenance/label audit, no model refitting."""
from pathlib import Path
import json
import hashlib
from statistics import mean
from itertools import product
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/behavior_signal_summary/dbh_h20_discharge/predictive_v1'

def main() -> None:
    d=json.loads((OUT/'decision.json').read_text())
    for file in (OUT/'registration.json',OUT.parent/'predictive_v1_registration.json'):
        reg=json.loads(file.read_text())
        for p,h in reg['hashes'].items():
            assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest().lower()==h.lower(),p
    scores=d['scores']
    assert len(scores)==36
    assert {(r['variant'],r['model_seed'],r['simulation_seed']) for r in scores}==set(product(
        ('traffic','oracle','shuffled','history'),(781,782,783),(691,692,693)))
    for c in d['comparisons']:
        gains=[]
        for s in (691,692,693):
            values={v:mean(r['nll'] for r in scores if r['variant']==v and r['simulation_seed']==s)
                    for v in (c['method'],c['baseline'])}
            gains.append(100*(values[c['baseline']]-values[c['method']])/values[c['baseline']])
        assert all(abs(a-b)<1e-9 for a,b in zip(gains,c['seed_gains_percent']))
        assert abs(mean(gains)-c['mean_gain_percent'])<1e-9
        assert c['passed']==(mean(gains)>=1 and sum(x>0 for x in gains)>=2 and min(gains)>=-5)
    counts={}
    for s in (681,682,683,691,692,693):
        directory=OUT/str(s)
        assert json.loads((directory/'safety.json').read_text())['gate_pass']
        crossings={(r['vehicle'],r['incoming_lane'],r['interval_end']) for r in
                   map(json.loads,(directory/'crossings.jsonl').read_text().splitlines())}
        n=0
        for r in map(json.loads,(directory/'discharge_cohorts.jsonl').read_text().splitlines()):
            assert r['features']['feature_time']<=r['onset']
            cohort=set(r['cohort']); events=set(r['crossings']); cens=set(r['censors']); pending=set(r['unresolved'])
            assert events|cens|pending==cohort
            assert not(events&cens or events&pending or cens&pending)
            for v,interval in r['crossings'].items():
                assert (v,r['incoming_lane'],interval[1]) in crossings
                assert interval[0]>=r['onset'] and interval[1]>interval[0]
            if cens:
                assert set(r['censors'].values())=={'PHASE_CENSOR'} and not pending
            if len(cohort)>=2: n+=1
        assert n==d['samples'][str(s)]['OK']
        counts[s]=n
    result=dict(status='PASS',score_arithmetic='PASS',raw_label_linkage='PASS',hashes='PASS',
        multi_cohort_counts=counts,oracle_gate=d['oracle_gate_pass'],history_gate=d['history_gate_pass'],
        limitations=['Checkpoint predictions not independently replayed by this audit.',
                     'Phase censoring remains policy dependent; no counterfactual identification.',
                     'No control efficacy claim.'],next_step='checkpoint_score_replay_then_action_relevance_protocol')
    with (OUT/'independent_audit.json').open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
