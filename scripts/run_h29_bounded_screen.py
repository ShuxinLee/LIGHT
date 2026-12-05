"""Prospectively registered H29E paired screen with native matched budgets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h29_movement_competition_smoke import assert_hashes, digest, save, stamp, weight_hash
from scripts.run_h29_matched_harness import source_guard, tick_record

SETTINGS = ROOT/'experiments/h29-movement-competitive-ddqn/bounded_screen_settings_v1.json'
PROTOCOL = ROOT/'experiments/h29-movement-competitive-ddqn/protocol_bounded_screen_v1.md'


def prepare() -> dict[str,Any]:
    import pfrl
    import yaml
    cfg=json.loads(SETTINGS.read_text())
    output=ROOT/cfg['output_root']
    output.mkdir(parents=True,exist_ok=True)
    if (output/'registration.json').exists():
        raise RuntimeError('screen registration already exists; resume, do not overwrite')
    gate=json.loads((ROOT/'outputs/behavior_signal_summary/dbh_h29/matched_baseline_harness_v1/independent_audit.json').read_text())
    if not gate['passed']:
        raise RuntimeError('H29D preflight not passed')
    tests=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_h29*.py','-v'],
                         capture_output=True,text=True,env=dict(os.environ,SUMO_HOME='/usr/share/sumo'))
    with (output/'software_test.log').open('x',encoding='utf-8') as handle:
        handle.write(tests.stdout+tests.stderr)
    if tests.returncode:
        raise RuntimeError('screen software tests failed; no traffic authorized')
    ref=yaml.safe_load((ROOT/cfg['reference_config']).read_text())
    mp=yaml.safe_load((ROOT/cfg['mp_config']).read_text())
    planner=json.loads((ROOT/cfg['neutral_planner_settings']).read_text())['planner']
    flags=dict(ref['world'])
    flags.update(only_signal_control=True,disable_route_guidance=True,disable_reroute=True,
        disable_dynamic_assignment=True,disable_emv_injection=True,disable_emv_preemption=True,
        strict_signal_transition=True,strict_yellow_duration_seconds=cfg['yellow_seconds'],
        safety_diagnostics_enabled=True,behavior_data={'enabled':False},behavior_state={'enabled':False},
        behavior_reward={'enabled':False},emv_preemption='none')
    runs=[]
    for training_seed,test_seed in zip(cfg['train_seeds'],cfg['evaluation_seeds']):
        for arm in cfg['learned_arms']+cfg['stateless_arms']:
            name=f'h29e_{arm}_train{training_seed}_test{test_seed}'
            directory=output/name
            if directory.exists():
                raise RuntimeError(f'partial screen output requires audit: {directory}')
            directory.mkdir(parents=True)
            for mode,seed in [('train',training_seed),('test',test_seed)]:
                tree=ET.Element('configuration'); inp=ET.SubElement(tree,'input')
                ET.SubElement(inp,'net-file',value=str(ROOT/cfg['network_file']))
                ET.SubElement(inp,'route-files',value=str(ROOT/cfg['route_file']))
                ET.SubElement(ET.SubElement(tree,'time'),'step-length',value=str(cfg['step_seconds']))
                ET.SubElement(ET.SubElement(tree,'random_number'),'seed',value=str(seed))
                ET.SubElement(ET.SubElement(tree,'processing'),'scale',value='1.0')
                ET.ElementTree(tree).write(directory/f'{mode}.sumocfg',encoding='utf-8',xml_declaration=True)
            sim=json.loads((ROOT/cfg['reference_sim']).read_text())
            sim.update(name=name,seed=training_seed,interval=.5,scale=1.0,demand_scale=1.0,
                       dir=str(ROOT/'data'),combined_file=str(directory/'train.sumocfg'))
            save(directory/'sim.json',sim)
            save(directory/'world_flags.json',dict(flags,seed=training_seed))
            baseline=mp if arm=='maxpressure' else ref
            save(directory/'native_settings.json',{'model':baseline['model'],'trainer':baseline['trainer'],'planner':planner})
            runs.append({'run_name':name,'arm':arm,'train_seed':training_seed,'evaluation_seed':test_seed,
                         'output_dir':str(directory.relative_to(ROOT)),'log_path':str((directory/'run.log').relative_to(ROOT))})
            save(directory/'status.json',{'status':'PENDING','pid':None,'last_episode':0})
    for field in ('run_name','output_dir','log_path'):
        if len({r[field] for r in runs})!=15:
            raise ValueError(f'duplicate {field}')
    policies=[ROOT/p for p in ['utils/traffic/h29_baseline_adapters.py','utils/traffic/h29_screen_runtime.py',
        'utils/traffic/h29_common_interval.py','utils/traffic/movement_competition_q.py',
        'utils/traffic/movement_competition_features.py','utils/traffic/movement_competition_learner.py',
        'utils/traffic/network_predictive_control_recovery1.py','agent/ppo.py','agent/maxpressure.py']]
    guard=source_guard([Path(__file__),*policies])
    if not guard['passed']:
        raise RuntimeError('forbidden mutation call in screen policy')
    sources=[SETTINGS,PROTOCOL,Path(__file__),*policies,ROOT/'scripts/audit_h29_bounded_screen.py',
        ROOT/'scripts/analyze_h29_bounded_screen.py',ROOT/'scripts/run_h29_matched_harness.py',
        ROOT/'scripts/audit_h29_matched_harness.py',
        ROOT/'scripts/run_h29_movement_competition_smoke.py',ROOT/'utils/traffic/phase_pressure.py',
        ROOT/'world/world_sumo.py',ROOT/'generator/custom_reward.py',ROOT/'generator/lane_vehicle.py',
        ROOT/'generator/intersection_phase.py',ROOT/'agent/rl_agent.py',ROOT/'environment.py',ROOT/'trainer/tsc_trainer.py',
        ROOT/cfg['network_file'],ROOT/cfg['route_file'],ROOT/cfg['reference_config'],ROOT/cfg['reference_sim'],
        ROOT/cfg['mp_config'],ROOT/cfg['neutral_planner_settings']]
    sources+=list((ROOT/'tests').glob('test_h29*.py'))
    for run in runs:
        sources+=[ROOT/run['output_dir']/p for p in ('sim.json','world_flags.json','native_settings.json','train.sumocfg','test.sumocfg')]
    libraries=[Path(inspect.getfile(pfrl.agents.DoubleDQN)),Path(inspect.getfile(pfrl.agents.DQN))]
    reg={'registered_utc':stamp(),'settings':cfg,'runs':runs,'source_guard':guard,
         'hashes':{str(p.relative_to(ROOT)):digest(p) for p in sources},
         'library_hashes':{str(p):digest(p) for p in libraries},'confirmation_authorized':False,'formal_authorized':False}
    save(output/'registration.json',reg)
    return reg


def child(reg:dict[str,Any],name:str)->None:
    import numpy as np
    import torch
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from utils.traffic.h29_baseline_adapters import NativePPOAdapter,NativeMaxPressureAdapter,NeutralNetworkAdapter
    from utils.traffic.h29_common_interval import NativeIntervalRewards
    from utils.traffic.h29_screen_runtime import NativeRememberRecorder,frozen_commands,replay_reward_receipt
    from utils.traffic.movement_competition_features import snapshot_node,runtime_layout_audit
    from utils.traffic.movement_competition_learner import build_learner,batch_movements
    from utils.traffic.movement_competition_q import build_movement_layout
    from world.world_sumo import World
    assert_hashes(reg)
    cfg=reg['settings']; spec=next(r for r in reg['runs'] if r['run_name']==name)
    directory=ROOT/spec['output_dir']; arm=spec['arm']
    random.seed(spec['train_seed']);np.random.seed(spec['train_seed']);torch.manual_seed(spec['train_seed'])
    torch.set_num_threads(1)
    flags=json.loads((directory/'world_flags.json').read_text()); native=json.loads((directory/'native_settings.json').read_text())
    Registry.mapping['world_mapping']['yaml_setting']=SimpleNamespace(param=flags)
    Registry.mapping['logger_mapping']['path']=SimpleNamespace(path=str(directory))
    world=World(str(directory/'sim.json'),interface='libsumo')
    commands=frozen_commands(world.sumo_cmd,directory/'train.sumocfg',directory/'test.sumocfg')
    is_q=arm in ('apc_ddqn','bh_apc_ddqn'); is_ppo=arm=='ppo'; learned=is_q or is_ppo
    if is_q:
        learner=build_learner(arm=='bh_apc_ddqn',cfg['learner'])
        initial_behavior=learner.model.core.movement_encoder[0].weight[:,10:].detach().clone()
    elif is_ppo:
        adapter=NativePPOAdapter(world,native['model'],native['trainer'])
        receipts=NativeRememberRecorder(adapter.agents)
    elif arm=='maxpressure':
        adapter=NativeMaxPressureAdapter(world,native['model'],native['trainer'])
    else:
        adapter=NeutralNetworkAdapter(world,native['planner'])
    def whash()->str:
        return weight_hash(learner.model) if is_q else adapter.weight_hash() if is_ppo else 'STATELESS'
    def updates()->int:
        return learner.optim_t if is_q else adapter.update_rounds if is_ppo else 0
    result:dict[str,Any]={'run_name':name,'arm':arm,'initial_weight_hash':whash(),
        'train_seed':spec['train_seed'],'evaluation_seed':spec['evaluation_seed'],
        'parameters':sum(p.numel() for p in learner.model.parameters()) if is_q else None,
        'boundaries':{'only_signal_control':world.only_signal_control,'disable_guidance':world.disable_route_guidance,
            'no_emv':not world.ev_enable,'no_preemption':world.emv_preemption is None,
            'no_behavior_reward':not world.is_behavior_reward_enabled(),'disable_reroute':flags['disable_reroute'],
            'disable_dynamic_assignment':flags['disable_dynamic_assignment']},'episodes':[],'commands':commands}
    static={v.attrib['id']:(v.find('route').attrib['edges'].split(),v.attrib.get('type'))
            for v in ET.parse(ROOT/cfg['route_file']).getroot().findall('vehicle')}
    schedule=[('train',i,cfg['train_seconds']) for i in range(cfg['episodes'])] if learned else []
    schedule+=[('test',0,cfg['test_seconds'])]
    with gzip.open(directory/'ticks.jsonl.gz','xt',encoding='utf-8',compresslevel=1) as tick_log, \
            gzip.open(directory/'decisions.jsonl.gz','xt',encoding='utf-8',compresslevel=1) as action_log:
        try:
            for mode,episode,seconds in schedule:
                # The two immutable commands are registered before simulation, not retuned.
                world.sumo_cmd=list(commands[mode])
                world.reset();world.subscribe(['lane_count','lane_waiting_count','lane_delay','pressure']);world._update_infos()
                layouts=[build_movement_layout(i) for i in world.intersections]
                mapping=[runtime_layout_audit(i,l) for i,l in zip(world.intersections,layouts)]
                if len(mapping)!=16 or not all(m['passed'] for m in mapping):
                    raise ValueError('native phase map drift')
                if episode==0:
                    save(directory/f'mapping_{mode}.json',mapping)
                if is_q:
                    learner.training=mode=='train'
                else:
                    adapter.reset(mode=='train')
                generators=[CustomRewardGenerator(world,i,'scheme_a') for i in world.intersections]
                begin_hash=whash();begin_updates=updates();metric_sum=np.zeros(2);route_cache={}
                collisions=teleports=route_errors=type_errors=0
                steps=int(seconds/(cfg['step_seconds']*cfg['action_ticks']))
                for decision in range(steps):
                    capture=mode=='test' or decision<2
                    if is_q:
                        raw,obs=zip(*(snapshot_node(world.eng,i,l,cfg['style_types']) for i,l in zip(world.intersections,layouts)))
                        if episode==0 and mode=='train' and decision<2:
                            q=learner.model(batch_movements(obs,torch.device('cpu'),lambda v:v)).q_values.detach().numpy()
                            save(directory/f'initial_snapshot_{decision}.json',{'raw':raw,'q':q.tolist(),'weight_hash':whash()})
                        actions=[int(a) for a in learner.batch_act(obs)]
                        context={}
                    else:
                        actions,context=adapter.act()
                        raw=[snapshot_node(world.eng,i,l,cfg['style_types'])[0] for i,l in zip(world.intersections,layouts)] if capture else None
                    if len(actions)!=16 or any(a not in i.phases for a,i in zip(actions,world.intersections)):
                        raise ValueError('illegal phase action')
                    interval=NativeIntervalRewards(16,20)
                    for tick in range(20):
                        states={i.id:world.eng.trafficlight.getRedYellowGreenState(i.id) for i in world.intersections}
                        world.step(actions);row=tick_record(world,generators)
                        reward=[r['actual_reward'] for r in row['reward_raw']]
                        if is_ppo:
                            actual=[float(np.asarray(a.get_reward()).reshape(-1)[0]) for a in adapter.agents]
                            if not np.array_equal(actual,reward):
                                raise ValueError('native PPO reward diverged')
                            row['native_ppo_reward']=actual
                        interval.add(reward)
                        changes={}
                        for v in world.eng.vehicle.getIDList():
                            observed=(list(world.eng.vehicle.getRoute(v)),world.eng.vehicle.getTypeID(v))
                            expected=static.get(v)
                            route_errors+=int(expected is None or observed[0]!=expected[0])
                            type_errors+=int(expected is None or observed[1]!=expected[1])
                            if route_cache.get(v)!=observed:
                                changes[v]={'edges':observed[0],'type':observed[1]}
                                route_cache[v]=observed
                        row.update(mode=mode,episode=episode,decision=decision,interval_tick=tick,states_before=states,
                            route_type_changes=changes,collisions=list(world.eng.simulation.getCollidingVehiclesIDList()),
                            teleports=list(world.eng.simulation.getStartingTeleportIDList()))
                        collisions+=len(row['collisions']);teleports+=len(row['teleports'])
                        tick_log.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                        metric_sum+=[row['queue'],row['delay']]
                        if route_errors or type_errors:
                            raise ValueError('immutable route/type guard failed')
                    reward=interval.mean()
                    if is_q:
                        nxt=[snapshot_node(world.eng,i,l,cfg['style_types'])[1] for i,l in zip(world.intersections,layouts)]
                        learner.batch_observe(nxt,reward,[False]*16,[decision==steps-1]*16)
                        actual_stored=replay_reward_receipt(learner,16) if mode=='train' else None
                    else:
                        if is_ppo:
                            adapter.observe(reward)
                        actual_stored=receipts.values(16) if is_ppo and mode=='train' else None
                    if actual_stored is not None and not np.array_equal(actual_stored,reward):
                        raise ValueError('actual replay/rollout reward receipt mismatch')
                    losses=learner.loss_record if is_q else adapter.losses if is_ppo else []
                    if not all(math.isfinite(float(v)) for v in losses):
                        raise ValueError('nonfinite learner loss')
                    action_log.write(json.dumps({'mode':mode,'episode':episode,'decision':decision,'actions':actions,
                        'raw':raw if capture else None,'context':context if capture else {},
                        'mean_reward':reward.tolist(),'stored_reward':actual_stored,'optimizer_steps':updates()},
                        separators=(',',':'),allow_nan=False)+'\n')
                    if decision%30==0 or decision==steps-1:
                        status=json.loads((directory/'status.json').read_text())
                        status.update(last_episode=episode+1 if mode=='train' else cfg['episodes'] if learned else 0,
                                      mode=mode,current_sim_time=row['time'],last_update=stamp())
                        save(directory/'status.json',status)
                        print(f'[{stamp()}] {name} {mode} episode={episode+1} decision={decision+1}/{steps} updates={updates()}',flush=True)
                summary={'mode':mode,'episode':episode,'ticks':steps*20,'decisions':steps,
                    'updates':updates()-begin_updates,'weights_start':begin_hash,'weights_end':whash(),
                    'queue':float(metric_sum[0]/(steps*20)),'delay':float(metric_sum[1]/(steps*20)),
                    'travel_time':float(np.mean(list(world.vehicles.values()))) if world.vehicles else None,
                    'throughput':len(world.vehicles),'unfinished_vehicles':len(world.eng.vehicle.getIDList()),
                    'collisions':collisions,'teleports':teleports,'route_errors':route_errors,'type_errors':type_errors}
                result['episodes'].append(summary)
                with (directory/'episode_metrics.jsonl').open('a',encoding='utf-8') as handle:
                    handle.write(json.dumps(summary,allow_nan=False)+'\n')
                if mode=='test' and begin_hash!=whash():
                    raise ValueError('evaluation mutated weights')
            if is_q:
                result.update(transitions=learner.t,optimizer_steps=learner.optim_t,replay_size=len(learner.replay_buffer),
                    behavior_columns_changed=not torch.equal(initial_behavior,learner.model.core.movement_encoder[0].weight[:,10:]),
                    recent_loss=list(learner.loss_record))
                learner.save(str(directory/'checkpoint'))
            elif is_ppo:
                result.update(decisions=adapter.decisions,optimizer_rounds=adapter.update_rounds,
                    buffer_sizes=[len(a.buffer) for a in adapter.agents],update_interval=[a.update_interval for a in adapter.agents],
                    optimizer_steps_per_actor=[int(next(iter(a.actor_opt.state.values()))['step']) for a in adapter.agents],
                    optimizer_steps_per_critic=[int(next(iter(a.critic_opt.state.values()))['step']) for a in adapter.agents])
                for a in adapter.agents:
                    a.save_model(cfg['episodes'])
            assert_hashes(reg);save(directory/'runtime.json',result)
        finally:
            world.eng.close()


def execute(spec:dict[str,Any],reg:dict[str,Any],stop:Event)->dict[str,Any]:
    import fcntl
    if stop.is_set():
        return {'run_name':spec['run_name'],'status':'PENDING_NOT_CLAIMED_AFTER_FAILURE'}
    directory=ROOT/spec['output_dir']
    with (directory/'claim.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=json.loads((directory/'status.json').read_text())
        if status['status']=='COMPLETED':
            return json.loads((directory/'execution.json').read_text())
        if status['status']!='PENDING':
            stop.set();raise RuntimeError('failed/stale run needs evidenced local recovery')
        begin=time.monotonic()
        try:
            assert_hashes(reg)
            with (ROOT/spec['log_path']).open('x',encoding='utf-8') as log:
                process=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--child',spec['run_name']],
                    stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,SUMO_HOME='/usr/share/sumo',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                save(directory/'status.json',dict(status,status='RUNNING',pid=process.pid,start_time=stamp()))
                try:
                    code=process.wait(timeout=reg['settings']['wall_timeout_seconds'])
                except subprocess.TimeoutExpired:
                    process.kill();process.wait();raise
            text=(ROOT/spec['log_path']).read_text(errors='replace')
            bad=bool(re.search(r'Traceback \(most recent|TypeError:|\bKilled\b|CUDA.*out of memory',text))
            record={'run_name':spec['run_name'],'passed':code==0 and not bad and (directory/'runtime.json').exists(),
                    'exit_code':code,'harmful_log':bad,'wall_seconds':time.monotonic()-begin}
        except Exception as error:
            record={'run_name':spec['run_name'],'passed':False,'error':repr(error),'wall_seconds':time.monotonic()-begin}
        if not record['passed']:
            stop.set()
        save(directory/'execution.json',record)
        latest=json.loads((directory/'status.json').read_text())
        save(directory/'status.json',dict(latest,status='COMPLETED' if record['passed'] else 'FAILED',pid=None,end_time=stamp()))
        return record


def main()->None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--all',action='store_true')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--child')
    parser.add_argument('--max-parallel',type=int,default=2)
    args=parser.parse_args();os.chdir(ROOT)
    cfg=json.loads(SETTINGS.read_text());output=ROOT/cfg['output_root']
    if args.child:
        child(json.loads((output/'registration.json').read_text()),args.child);return
    if not 1<=args.max_parallel<=cfg['max_parallel']:
        parser.error('frozen maximum2workers')
    import fcntl
    output.mkdir(parents=True,exist_ok=True)
    with (output.parent/'h29_screen_controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg=json.loads((output/'registration.json').read_text()) if args.resume else prepare()
        assert_hashes(reg)
        if args.prepare:
            print(json.dumps({'prepared':len(reg['runs']),'registered_utc':reg['registered_utc']}));return
        if not args.all:
            parser.error('choose --prepare or --all')
        save(output/'controller.json',{'status':'RUNNING','pid':os.getpid(),'start_time':stamp(),'max_parallel':args.max_parallel})
        stop=Event()
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            futures=[pool.submit(execute,spec,reg,stop) for spec in reg['runs']]
            for future in futures:
                print(json.dumps(future.result()),flush=True)
        save(output/'controller.json',{'status':'STOPPED_AFTER_FAILURE' if stop.is_set() else 'RAW_COMPLETED_AUDIT_PENDING',
                                      'pid':None,'end_time':stamp(),'max_parallel':args.max_parallel})
        if stop.is_set():
            raise SystemExit(1)
        for script,artifact in [('audit_h29_bounded_screen.py','independent_audit.json'),
                                ('analyze_h29_bounded_screen.py','screen_decision.json')]:
            if (output/artifact).exists():
                print(f'Existing {artifact} retained, no overwrite',flush=True)
            else:
                subprocess.run([sys.executable,'scripts/'+script],check=True)


if __name__=='__main__':
    main()
