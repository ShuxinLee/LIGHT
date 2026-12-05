"""Frozen 18-run multi-location action relevance batch (not policy training)."""
from __future__ import annotations
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h20_measurement_pilot import digest
from utils.behavior.replay_state import snapshot, first_mismatch
from utils.behavior.action_collection_plan import decode_mode
OUT = ROOT/'outputs/behavior_signal_summary/dbh_h20_multi_actions/v1'
SEEDS = (821,822,823)
MODES = ('capture','control','rank0','rank5','rank10','rank15')

def save(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    temp.replace(path)

def name(seed: int) -> str:
    return f'changsha4x4_h20_multi_seed{seed}'

def target(seed: int, mode: str) -> Path:
    return ROOT/'data/output_data/tsc/sumo_safety_s4_shared_ppo_lc'/name(seed)/f'h20_multi_{mode}_v1'

def expected_action(action: list[int], index: int, phases: int, step: int,
                    baseline_at_300: int, offset: int = 1) -> list[int]:
    result = list(action)
    if 600 <= step < 620:
        if phases < 2:
            raise ValueError('At least two phases required')
        result[index] = (baseline_at_300+offset) % phases
    return result

class HorizonReached(Exception):
    pass

def child(seed: int, mode: str, feedback: bool = False) -> None:
    import utils.logger as logger
    original_config = logger.modify_config_file
    def configure(path, config):
        config['world'].update(seed=seed, freeze_sim_config=True)
        return original_config(path,config)
    logger.modify_config_file = configure
    from world.world_sumo import World
    from common.registry import Registry
    directory = OUT/str(seed)
    tape = None if mode=='capture' or feedback else [json.loads(s)['action'] for s in (directory/'capture.jsonl').open()]
    if feedback:
        from agent.shared_ppo import SharedPPOAgent
        original_action = SharedPPOAgent.get_action
        def checked_action(self, ob, phase, test=False):
            assert test, 'Feedback probe requires deterministic test action'
            return original_action(self, ob, phase, test=test)
        SharedPPOAgent.get_action = checked_action
    if tape is not None:
        from agent.shared_ppo import SharedPPOAgent
        SharedPPOAgent.get_action = lambda self,*a,**k: 0
    original = World.step
    current, count = [], 0
    intervention_phase = None
    with (directory/f'{mode}.jsonl').open('x') as stream:
        def step(world, action=None):
            nonlocal count, intervention_phase
            current[:] = [world]
            assert world.eng.simulation.getTime()==count*.5
            ids = [i.id for i in world.intersections]
            rank, offset = decode_mode(mode)
            idx = ids.index(sorted(ids)[rank])
            n = len(world.intersections[idx].phases)
            if count==0:
                settings = Registry.mapping['world_mapping']['setting'].param
                assert settings['seed']==seed and settings['strict_signal_transition']
                assert settings['strict_yellow_duration_seconds']==3
                assert Registry.mapping['trainer_mapping']['setting'].param['action_interval']==20
                save(directory/f'{mode}_runtime.json',dict(seed=seed,target=ids[idx],index=idx,phases=n,version=world.eng.getVersion()))
            actual = list(tape[count]) if tape is not None else [int(a) for a in action]
            requested = list(actual)
            if mode.startswith('rank'):
                if count==600:
                    intervention_phase = actual[idx]
                actual = expected_action(actual,idx,n,count,intervention_phase if feedback else tape[600][idx],offset)
            original(world,actual)
            state = snapshot(world)
            delay = world.get_lane_delay()
            row=dict(action=actual,state=state,queue=sum(v['speed']<.1 for v in state['vehicles'].values()),lane_delay_mean=sum(delay.values())/len(delay))
            if feedback:
                row['requested']=requested
            stream.write(json.dumps(row,allow_nan=False)+'\n')
            count += 1
            if count==1200:
                raise HorizonReached()
        World.step = step
        sys.argv=['run.py','-t','tsc','-a','safety_s4_shared_ppo_lc','-w','sumo','-n',name(seed),'-d','onfly','--interface','libsumo','--seed',str(seed),'--prefix',f'h20_multi_{mode}_v1','--ngpu','0','--debug','false']
        try:
            runpy.run_path(str(ROOT/'run.py'),run_name='__main__')
        except HorizonReached:
            pass
        finally:
            if current:
                current[0].eng.close()
        assert count==1200

def yellow_check(rows: list[dict]) -> bool:
    for key in rows[0]['state']['signals']:
        count=0
        for r in rows:
            if 'y' in r['state']['signals'][key]['state'].lower():
                count+=1
            elif count:
                if count!=6:
                    return False
                count=0
        if count>6:
            return False
    return True

def seed_batch(seed: int, hashes: dict, manifest: dict) -> dict:
    directory=OUT/str(seed)
    try:
        for mode in MODES:
            assert all(digest(ROOT/p)==h for p,h in hashes.items()), 'Pre-run hash drift'
            assert all(digest(target(seed,mode)/'model'/p).lower()==h.lower() for p,h in manifest.items())
            started=time.monotonic()
            with (directory/f'{mode}.log').open('x') as log:
                p=subprocess.Popen([sys.executable,'-u',__file__,'--child',str(seed),mode],env=dict(os.environ,SUMO_HOME='/usr/share/sumo'),stdout=log,stderr=subprocess.STDOUT)
                save(directory/'status.json',dict(status='RUNNING',mode=mode,pid=p.pid))
                try:
                    code=p.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    p.kill();p.wait();raise
                if code:
                    raise RuntimeError(f'{mode} exit{code}')
            save(directory/f'{mode}_completed.json',dict(seconds=time.monotonic()-started))
        base=[json.loads(s) for s in (directory/'capture.jsonl').open()]
        checks, costs = {}, {}
        for mode in MODES:
            rows=base if mode=='capture' else [json.loads(s) for s in (directory/f'{mode}.jsonl').open()]
            assert len(rows)==1200
            clean=all(not r['state']['collision'] and not r['state']['teleport'] for r in rows)
            check=dict(clean=clean,yellow=yellow_check(rows))
            if mode=='control':
                check['replay']=first_mismatch(base,rows) is None
            elif mode.startswith('rank'):
                meta=json.loads((directory/f'{mode}_runtime.json').read_text())
                check['prefix']=first_mismatch(base[:600],rows[:600]) is None
                check['requests']=all(r['action']==expected_action(base[i]['action'],meta['index'],meta['phases'],i,base[600]['action'][meta['index']]) for i,r in enumerate(rows))
                check['effective']=any(base[i]['state']['signals'][meta['target']]!=rows[i]['state']['signals'][meta['target']] for i in range(600,720))
            checks[mode]=check
            costs[mode]=dict(queue_vehicle_seconds=sum(r['queue']*.5 for r in rows[600:720]),lane_speed_loss=sum(r['lane_delay_mean'] for r in rows[600:720])/120)
        unchanged=all(digest(ROOT/p)==h for p,h in hashes.items())
        result=dict(seed=seed,checks=checks,costs=costs,hashes_unchanged=unchanged,passed=unchanged and all(all(c.values()) for c in checks.values()))
        save(directory/'decision.json',result)
        save(directory/'status.json',dict(status='COMPLETED',passed=result['passed']))
        return result
    except Exception as e:
        save(directory/'status.json',dict(status='FAILED',error=repr(e)))
        return dict(seed=seed,passed=False,error=repr(e))

def main() -> None:
    os.chdir(ROOT)
    if len(sys.argv)>1:
        child(int(sys.argv[2]),sys.argv[3]);return
    import fcntl
    OUT.parent.mkdir(parents=True,exist_ok=True)
    lock=(OUT.parent/'controller.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not OUT.exists(), 'Existing batch preserved'
    from scripts import run_dbh_safety_s4 as safety
    ref=json.loads((ROOT/'configs/sim/changsha4x4_safety_s4_seed321.cfg').read_text())
    inputs=[ROOT/ref['dir']/ref[k] for k in ('roadnetFile','flowFile')]
    assert ET.parse(inputs[1]).getroot().find('vType') is not None
    manifest=safety.checkpoint_manifest(321)
    paths=[Path(__file__),ROOT/'run.py',*inputs,ROOT/'experiments/h20-service-dynamics/protocol_multi_intersection_actions_v1.md']
    for seed in SEEDS:
        assert not (ROOT/f'configs/sim/{name(seed)}.cfg').exists()
        assert all(not target(seed,m).exists() for m in MODES)
    OUT.mkdir()
    for seed in SEEDS:
        d=OUT/str(seed);d.mkdir()
        xml=ET.Element('configuration');inp=ET.SubElement(xml,'input')
        for p,tag in zip(inputs,('net-file','route-files')):
            ET.SubElement(inp,tag,value=str(p.resolve()))
        for parent,tag,value in (('random_number','seed',str(seed)),('time','step-length','0.5'),('processing','scale','1')):
            ET.SubElement(ET.SubElement(xml,parent),tag,value=value)
        runtime=d/'runtime.sumocfg';ET.ElementTree(xml).write(runtime)
        cfg=ROOT/f'configs/sim/{name(seed)}.cfg'
        cfg.write_text(json.dumps({**ref,'seed':seed,'name':name(seed),'combined_file':str(runtime.resolve())},indent=2))
        paths.extend((runtime,cfg))
        for mode in MODES:
            model=target(seed,mode)/'model';model.mkdir(parents=True)
            for p in manifest:
                shutil.copy2(safety.source_model_dir(321)/p,model/p)
    for folder in ('agent','trainer','world','utils','common','configs'):
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.suffix in ('.py','.yml','.yaml','.cfg'))
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    save(OUT/'registration.json',dict(hashes=hashes,checkpoints=manifest,seeds=SEEDS,max_parallel=2,policy_updates=0))
    save(OUT/'status.json',dict(status='RUNNING',pid=os.getpid(),total=len(SEEDS)*len(MODES)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda s:seed_batch(s,hashes,manifest),SEEDS))
    passed=all(r['passed'] for r in results)
    save(OUT/'decision.json',dict(passed=passed,seeds=results,control_effectiveness='UNTESTED'))
    save(OUT/'status.json',dict(status='COMPLETED' if all('error' not in r for r in results) else 'FAILED',passed=passed))
    print(json.dumps(dict(passed=passed,seed_results=results)))

if __name__=='__main__':
    main()
