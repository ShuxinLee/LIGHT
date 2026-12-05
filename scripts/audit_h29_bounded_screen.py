"""Independent streaming reconstruction of all H29E logged ticks and targets."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_h29_matched_harness import rebuilt_features
OUTPUT=ROOT/'outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1'


def main()->None:
    reg=json.loads((OUTPUT/'registration.json').read_text());cfg=reg['settings']
    checks={};counts={};q_initial={};complete=0
    for name,expected in {**reg['hashes'],**reg['library_hashes']}.items():
        checks['hash:'+name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
    checks['source_guard']=reg['source_guard']['passed']
    static={v.attrib['id']:(v.find('route').attrib['edges'].split(),v.attrib.get('type'))
            for v in ET.parse(ROOT/cfg['route_file']).getroot().findall('vehicle')}
    edges={l.attrib['id']:e.attrib['id'] for e in ET.parse(ROOT/cfg['network_file']).getroot().findall('edge') for l in e.findall('lane')}
    for spec in reg['runs']:
        path=ROOT/spec['output_dir'];prefix=spec['run_name']+':'
        status=json.loads((path/'status.json').read_text());checks[prefix+'completed']=status['status']=='COMPLETED'
        if not (path/'runtime.json').exists():
            checks[prefix+'runtime_available']=False;continue
        complete+=1;runtime=json.loads((path/'runtime.json').read_text())
        checks[prefix+'harmful_log_absent']=not re.search(r'Traceback \(most recent|TypeError:|\bKilled\b|CUDA.*out of memory',(path/'run.log').read_text(errors='replace'))
        checks[prefix+'signal_boundaries']=all(runtime['boundaries'].values())
        learned=spec['arm'] in cfg['learned_arms'];is_q=spec['arm'] in ('apc_ddqn','bh_apc_ddqn')
        expected_keys=[('train',i) for i in range(50)] if learned else []
        expected_keys+=[('test',0)]
        checks[prefix+'episode_count']=len(runtime['episodes'])==len(expected_keys)
        for mode,seed in [('train',spec['train_seed']),('test',spec['evaluation_seed'])]:
            xml=ET.parse(path/f'{mode}.sumocfg').getroot()
            checks[prefix+mode+'_frozen_seed']=int(xml.find('./random_number/seed').attrib['value'])==seed
            checks[prefix+mode+'_frozen_input']=(xml.find('./input/net-file').attrib['value']==str(ROOT/cfg['network_file']) and
                xml.find('./input/route-files').attrib['value']==str(ROOT/cfg['route_file']))
            command=runtime['commands'][mode]
            checks[prefix+mode+'_actual_command']=command[command.index('-c')+1]==str(path/f'{mode}.sumocfg')
        maps={}
        for mode in ('train','test') if learned else ('test',):
            nodes=json.loads((path/f'mapping_{mode}.json').read_text())
            valid=len(nodes)==16
            for node in nodes:
                rebuilt=[]
                for state in node['green_states']:
                    pairs={tuple(node['controlled_links'][i][0][:2]) for i,s in enumerate(state) if s in ('G','s') and node['controlled_links'][i]}
                    rebuilt.append([tuple(p) in pairs for p in node['movements']])
                valid &= len(rebuilt)==4 and rebuilt==node['phase_mask'] and all(any(r) for r in rebuilt)
                maps[node['intersection_id']]=node
            checks[prefix+mode+'_native_map']=valid
        sums={k:[0,0.0,0.0,{},{}] for k in expected_keys}
        intervals={};states={};yellow={};route_seen={}
        reward_error=metric_error=interval_error=stored_error=0.0
        safety=route_error=type_error=0;collisions=teleports=0
        with gzip.open(path/'ticks.jsonl.gz','rt') as handle:
            for line in handle:
                row=json.loads(line);key=(row['mode'],row['episode']);v=sums[key]
                safety+=int(abs(row['time']-(v[0]+1)*.5)>1e-8 or row['interval_tick']!=v[0]%20 or row['decision']!=v[0]//20)
                v[0]+=1
                for vehicle,guard in row['route_type_changes'].items():
                    expected=static.get(vehicle)
                    route_error+=int(expected is None or guard['edges']!=expected[0])
                    type_error+=int(expected is None or guard['type']!=expected[1])
                    route_seen[key,vehicle]=guard
                for vehicle in row['departed']:v[3][vehicle]=row['time']
                for vehicle in row['arrived']:
                    if vehicle not in v[3]:safety+=1
                    else:v[4][vehicle]=row['time']-v[3][vehicle]
                collisions+=len(row['collisions']);teleports+=len(row['teleports'])
                queues=[];delays=[]
                for node,data in row['nodes'].items():
                    q=0;road_d=[]
                    for road in data['roads']:
                        lane_d=[]
                        for lane in road:
                            raw=row['lanes'][lane];halt=sum(s<.1 for s in raw['speeds'])
                            safety+=int(halt!=raw['halting']);q+=halt
                            lane_d.append(1-sum(raw['speeds'])/len(raw['speeds'])/raw['limit'] if raw['speeds'] else 0)
                        road_d.append(sum(lane_d)/len(lane_d))
                    d=sum(road_d)/len(road_d);queues.append(q);delays.append(d)
                    metric_error=max(metric_error,abs(q-data['queue']),abs(d-data['delay']))
                    skey=(*key,node);state=row['states_before'][node];old=states.get(skey,state)
                    if 'y' in state and 'y' not in old:yellow[skey]=row['time']-.5
                    if 'y' not in state and 'y' in old:safety+=int(abs(row['time']-.5-yellow.pop(skey)-3)>1e-8)
                    if state!=old and 'y' not in state and 'y' not in old:safety+=1
                    states[skey]=state
                q,d=sum(queues)/16,sum(delays)/16
                metric_error=max(metric_error,abs(q-row['queue']),abs(d-row['delay']));v[1]+=q;v[2]+=d
                rewards=[]
                for r in row['reward_raw']:
                    means=[sum(road)/len(road) for road in r['incoming_detector_queue']]
                    denominator=len(r['incoming_counts'])+len(r['outgoing_counts'])
                    value=float(np.float32(max(-200,min(200,-sum(means)/len(means)-abs(sum(r['incoming_counts'])-sum(r['outgoing_counts']))/max(1,denominator)))))
                    reward_error=max(reward_error,abs(value-r['actual_reward']));rewards.append(value)
                if spec['arm']=='ppo':reward_error=max(reward_error,max(abs(a-b) for a,b in zip(rewards,row['native_ppo_reward'])))
                ikey=(*key,row['decision'])
                if ikey not in intervals:intervals[ikey]=np.zeros(16)
                intervals[ikey]+=np.array(rewards)/20
        eval_mass=eval_exact=eval_known=0.0;feature_error=mass_error=0.0;intent_errors=action_errors=0
        decision_counts={k:0 for k in expected_keys};last_updates={k:0 for k in expected_keys}
        with gzip.open(path/'decisions.jsonl.gz','rt') as handle:
            for line in handle:
                row=json.loads(line);key=(row['mode'],row['episode']);ikey=(*key,row['decision'])
                decision_counts[key]+=1;last_updates[key]=row['optimizer_steps']
                mean=intervals[ikey]
                interval_error=max(interval_error,float(np.max(np.abs(mean-np.array(row['mean_reward'])))))
                if row['stored_reward'] is not None:stored_error=max(stored_error,float(np.max(np.abs(mean-np.array(row['stored_reward'])))))
                action_errors+=int(len(row['actions'])!=16 or any(a not in (0,1,2,3) for a in row['actions']))
                if row['raw'] is not None:
                    for node in row['raw']:
                        e,m,ex,kn=rebuilt_features(node);feature_error=max(feature_error,e);mass_error=max(mass_error,m)
                        safety+=int(abs(node['time']-row['decision']*10)>1e-8)
                        if row['mode']=='test':
                            eval_mass+=sum(r['weight'] for movement in node['movements'] for r in movement['records'])
                            eval_exact+=ex;eval_known+=kn
                        for i,movement in enumerate(node['movements']):
                            for r in movement['records']:
                                if r['attribution']=='current_tls_intent':
                                    pair=r['observed_next_tls_pair']
                                    intent_errors+=int(r['first_tls_id']!=node['intersection_id'] or pair!=maps[node['intersection_id']]['movements'][i] or
                                                      edges[pair[0]]!=edges[r['lane']] or edges[r['lane']]!=r['incoming_edge'])
                if row['mode']=='test' and spec['arm']=='ppo':
                    action_errors+=sum(a!=int(np.argmax(p[0])) for a,p in zip(row['actions'],row['context']['probabilities']))
                if spec['arm']=='maxpressure':
                    ctx=row['context']
                    for i,node in enumerate(maps.values()):
                        count=ctx['native_lane_count']
                        pressure=[sum(count[a]-count[b] for use,(a,b) in zip(mask,node['movements']) if use) for mask in node['phase_mask']]
                        expected=ctx['phase'][i] if ctx['phase_age'][i]<10 else int(np.argmax(pressure))
                        action_errors+=int(row['actions'][i]!=expected)
                if spec['arm']=='neutral_nmpc':
                    ctx=row['context']
                    action_errors+=int(any(v!=2.6 for v in ctx['headway']) or any(v!=.9 for v in ctx['startup']) or
                                       ctx['sensing']['perfect_synthetic_style_access'] or ctx['sensing']['future_departure_or_trajectory_access'])
        for episode,key in zip(runtime['episodes'],expected_keys):
            values=sums[key]
            checks[prefix+str(key)+'_budget']=values[0]==3600 and decision_counts[key]==180 and episode['ticks']==3600
            metric_error=max(metric_error,abs(values[1]/values[0]-episode['queue']),abs(values[2]/values[0]-episode['delay']))
            arrivals=list(values[4].values())
            checks[prefix+str(key)+'_arrivals']=(len(arrivals)==episode['throughput'] and
                (episode['travel_time'] is None if not arrivals else abs(sum(arrivals)/len(arrivals)-episode['travel_time'])<1e-7))
            if key[0]=='test':checks[prefix+'eval_frozen']=episode['updates']==0 and episode['weights_start']==episode['weights_end']
        checks[prefix+'raw_phase_halting_clock']=safety==0
        checks[prefix+'route_type']=route_error==0 and type_error==0
        checks[prefix+'reward_algebra']=reward_error<1e-6
        checks[prefix+'temporal_mean_targets']=interval_error<1e-6 and stored_error<1e-6
        checks[prefix+'metrics']=metric_error<1e-7
        checks[prefix+'causal_features']=feature_error<1e-5 and mass_error<1e-7 and intent_errors==0
        checks[prefix+'actions']=action_errors==0
        checks[prefix+'intent_labels']=eval_mass>0 and eval_exact/eval_mass>=.95 and eval_known/eval_mass>=.9
        if is_q:
            checks[prefix+'real_optimization_budget']=runtime['transitions']==144000 and runtime['optimizer_steps']==8997 and runtime['replay_size']==10000
            checks[prefix+'capacity_gradient']=runtime['parameters']==2222 and runtime['behavior_columns_changed']==(spec['arm']=='bh_apc_ddqn')
            checks[prefix+'trained']=runtime['initial_weight_hash']!=runtime['episodes'][-1]['weights_start']
            q_initial[spec['train_seed'],spec['arm']]=[json.loads((path/f'initial_snapshot_{i}.json').read_text()) for i in range(2)]
        elif spec['arm']=='ppo':
            checks[prefix+'native_optimization_budget']=(runtime['decisions']==9000 and runtime['optimizer_rounds']==128 and runtime['buffer_sizes']==[808]*16 and
                runtime['update_interval']==[1024]*16 and runtime['optimizer_steps_per_actor']==[512]*16 and runtime['optimizer_steps_per_critic']==[512]*16)
        counts[spec['run_name']]={'reward_error':reward_error,'temporal_mean_error':interval_error,'stored_target_error':stored_error,
            'metric_error':metric_error,'feature_error':feature_error,'safety_errors':safety,'collisions':collisions,'teleports':teleports,
            'intent_ratio':eval_exact/eval_mass if eval_mass else None,'label_ratio':eval_known/eval_mass if eval_mass else None,
            'total_ticks':sum(v[0] for v in sums.values()),'actions_errors':action_errors}
    for seed in cfg['train_seeds']:
        checks[f'paired_initial_Q:{seed}']=(seed,'apc_ddqn') in q_initial and (seed,'bh_apc_ddqn') in q_initial and q_initial[seed,'apc_ddqn']==q_initial[seed,'bh_apc_ddqn']
    checks['all15_complete']=complete==15
    safety_qualified={name: data['collisions']==0 and data['teleports']==0 and data['safety_errors']==0
                      for name,data in counts.items()}
    result={'passed':all(checks.values()),'checks':checks,'counts':counts,'safety_qualified':safety_qualified,
            'safety_failures_are_method_failures_not_arithmetic_failures':True,
            'confirmation_authorized':False,'formal_authorized':False}
    with (OUTPUT/'independent_audit.json').open('x',encoding='utf-8') as handle:json.dump(result,handle,indent=2,allow_nan=False)
    print(json.dumps({'passed':result['passed'],'checks':len(checks),'failures':[k for k,v in checks.items() if not v]}))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
