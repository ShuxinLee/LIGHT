"""Recover current-lane membership using only pre-action training snapshots."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    root = ROOT/'outputs/behavior_signal_summary/dbh_h20_action_value'
    results = []
    contexts, maps = [], {}
    for seed in (831,832,833):
        d = root/'pilot_v2'/str(seed)
        cfg = json.loads((ROOT/f'configs/sim/changsha4x4_h20_action_value_seed{seed}.cfg').read_text())
        net = ET.parse(ROOT/cfg['dir']/cfg['roadnetFile']).getroot()
        features = json.loads((d/'capture_pre_action.json').read_text())
        for r in features.values():
            maps.setdefault(r['record']['target'], {})
        with (d/'capture.jsonl').open() as stream:
            for _ in range(600):
                state = json.loads(next(stream))['state']
                assert state['time'] <= 300
                for target in maps:
                    s = state['signals'][target]
                    if s['target'] is None:
                        old = maps[target].setdefault(str(s['green']), s['state'])
                        assert old == s['state']
        assert state['time'] == 300
        contexts.append((seed, net, features, state))
    inferred = {}
    for target, known in maps.items():
        programs = [p for p in contexts[0][1].findall('tlLogic') if p.get('id') == target]
        assert len(programs) == 1
        states = {p.get('state') for p in programs[0].findall('phase')
                  if 'y' not in p.get('state').lower() and any(c in 'Gg' for c in p.get('state'))}
        assert len(states) == 4 and set(known.values()) <= states
        missing_ids = set(map(str, range(4))) - set(known)
        missing_states = states - set(known.values())
        if len(missing_ids) == len(missing_states) == 1:
            key, value = next(iter(missing_ids)), next(iter(missing_states))
            known[key] = value
            inferred[target] = dict(phase=key,state=value,rule='unique static state remaining after three observed matches')
    for seed, net, features, state in contexts:
        for item in features.values():
            record = item['record']; target = record['target']
            samples = record['history_samples']
            joined = all(v in state['vehicles'] and 290 <= t <= 300 for t,v,a in samples)
            phases = []
            for phase in range(4):
                signal = maps[target].get(str(phase))
                if signal is None:
                    phases.append(dict(phase=phase,status='UNOBSERVED_PRE_ACTION_PHASE'))
                    continue
                lanes = {c.get('from')+'_'+c.get('fromLane') for c in net.findall('connection')
                    if c.get('tl') == target and signal[int(c.get('linkIndex'))] in 'Gg'}
                ids = {v for v,s in state['vehicles'].items() if s['lane'] in lanes}
                values = [a for t,v,a in samples if v in ids]
                count = record['phase_traffic'][phase]['count']
                phases.append(dict(phase=phase,status='MATCH' if count == len(ids) else 'COUNT_MISMATCH',
                    vehicle_count=len(ids),logged_count=count,sample_count=len(values),
                    acceleration_mean=sum(values)/len(values) if values else None))
            results.append(dict(seed=seed,target=target,all_samples_joined=joined,phases=phases))
    passed = all(r['all_samples_joined'] and all(p['status']=='MATCH' for p in r['phases']) for r in results)
    result = dict(passed=passed,scope='Current-membership history only; not historical-lane reconstruction',
                  new_fits=0,new_simulations=0,results=results,training_cross_seed_phase_maps=maps,static_unique_completion=inferred)
    (root/'phase_membership_audit_v3.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=passed,states=len(results),
        joined_states=sum(r['all_samples_joined'] for r in results),
        phase_statuses={k:sum(p['status']==k for r in results for p in r['phases'])
                        for k in ('MATCH','COUNT_MISMATCH','UNOBSERVED_PRE_ACTION_PHASE')})))


if __name__ == '__main__':
    main()
