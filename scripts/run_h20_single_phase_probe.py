"""Registered three-run engineering probe; no policy optimization."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_measurement_pilot as pilot
from utils.behavior.replay_state import snapshot, first_mismatch
OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_single_phase_probe/v1'
NAME = 'changsha4x4_h20_phase_seed811'
BASE = ROOT / 'data/output_data/tsc/sumo_safety_s4_shared_ppo_lc' / NAME
MODES = ('capture', 'control', 'intervention')

class HorizonReached(Exception):
    pass

def child(mode: str) -> None:
    from world.world_sumo import World
    from common.registry import Registry
    tape = None if mode == 'capture' else [json.loads(s) for s in (OUT/'capture.jsonl').read_text().splitlines()]
    if tape is not None:
        from agent.shared_ppo import SharedPPOAgent
        SharedPPOAgent.get_action = lambda self, *a, **k: 0
    original = World.step
    count = 0
    current = []
    with (OUT/f'{mode}.jsonl').open('x') as stream:
        def step(world, action=None):
            nonlocal count
            current[:] = [world]
            t = float(world.eng.simulation.getTime())
            assert t == count * .5
            ids = [i.id for i in world.intersections]
            target = ids.index(min(ids))
            actual = list(tape[count]['action']) if tape else [int(a) for a in action]
            if count == 0:
                assert Registry.mapping['trainer_mapping']['setting'].param['action_interval'] == 20
                settings = Registry.mapping['world_mapping']['setting'].param
                assert settings['strict_signal_transition'] and settings['strict_yellow_duration_seconds'] == 3
                pilot.save(f'{mode}_runtime.json', {'sumo_version': world.eng.getVersion(), 'target': ids[target], 'target_index': target, 'phase_count': len(world.intersections[target].phases), 'seed': 811, 'strict_yellow_seconds': 3})
            if mode == 'intervention' and 300 <= t < 310:
                n = len(world.intersections[target].phases)
                assert n >= 2
                actual[target] = (tape[600]['action'][target] + 1) % n
            original(world, actual)
            state = snapshot(world)
            delays = world.get_lane_delay()
            row = dict(action=actual, state=state, queue=sum(v['speed'] < .1 for v in state['vehicles'].values()), lane_delay_mean=sum(delays.values())/len(delays))
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            count += 1
            if count == 1200:
                raise HorizonReached()
        World.step = step
        sys.argv = ['run.py','-t','tsc','-a','safety_s4_shared_ppo_lc','-w','sumo','-n',NAME,'-d','onfly','--interface','libsumo','--seed','811','--prefix',f'h20_phase_{mode}_v1','--ngpu','0','--debug','false']
        try:
            runpy.run_path(str(ROOT/'run.py'), run_name='__main__')
        except HorizonReached:
            pass
        finally:
            if current:
                current[0].eng.close()
        assert count == 1200

def main() -> None:
    os.chdir(ROOT)
    pilot.OUT = OUT
    if len(sys.argv) == 2:
        child(sys.argv[1])
        return
    from scripts import run_dbh_safety_s4 as safety
    cfg = ROOT/f'configs/sim/{NAME}.cfg'
    assert not OUT.exists() and not BASE.exists() and not cfg.exists(), 'Existing batch preserved'
    OUT.mkdir(parents=True)
    ref = json.loads((ROOT/'configs/sim/changsha4x4_safety_s4_seed321.cfg').read_text())
    xml = ET.Element('configuration')
    inp = ET.SubElement(xml,'input')
    inputs = [ROOT/ref['dir']/ref[k] for k in ('roadnetFile','flowFile')]
    for p, tag in zip(inputs, ('net-file','route-files')):
        assert p.is_file()
        ET.SubElement(inp,tag,value=str(p.resolve()))
    # The route contains inline vehicle-type definitions; no additional vType file.
    assert ET.parse(inputs[1]).getroot().find('vType') is not None
    ET.SubElement(ET.SubElement(xml,'random_number'),'seed',value='811')
    ET.SubElement(ET.SubElement(xml,'time'),'step-length',value='0.5')
    ET.SubElement(ET.SubElement(xml,'processing'),'scale',value='1')
    runtime = OUT/'runtime.sumocfg'
    ET.ElementTree(xml).write(runtime)
    cfg.write_text(json.dumps({**ref,'seed':811,'name':NAME,'combined_file':str(runtime.resolve())},indent=2))
    paths = [Path(__file__), ROOT/'run.py', runtime, cfg, *inputs, ROOT/'experiments/h20-service-dynamics/protocol_single_phase_probe_v1.md']
    for folder in ('agent','trainer','world','utils','common','configs'):
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.suffix in ('.py','.yml','.yaml','.cfg'))
    hashes = {str(p.relative_to(ROOT)):pilot.digest(p) for p in paths}
    manifest = safety.checkpoint_manifest(321)
    pilot.save('registration.json',dict(hashes=hashes,checkpoints=manifest,seed=811,modes=MODES,policy_training=False))
    try:
        for mode in MODES:
            model = BASE/f'h20_phase_{mode}_v1/model'
            model.mkdir(parents=True)
            for name,h in manifest.items():
                shutil.copy2(safety.source_model_dir(321)/name,model/name)
                assert pilot.digest(model/name).lower() == h.lower()
            start = time.monotonic()
            with (OUT/f'{mode}.log').open('x') as log:
                proc = subprocess.Popen([sys.executable,'-u',str(Path(__file__)),mode],env=dict(os.environ,SUMO_HOME='/usr/share/sumo'),stdout=log,stderr=subprocess.STDOUT)
                pilot.save('status.json',dict(status='RUNNING',mode=mode,controller_pid=os.getpid(),pid=proc.pid))
                try:
                    code = proc.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait(); raise
                assert code == 0, f'{mode} exit {code}'
            pilot.save(f'{mode}_elapsed.json',dict(seconds=time.monotonic()-start))
        data = {m:[json.loads(s) for s in (OUT/f'{m}.jsonl').read_text().splitlines()] for m in MODES}
        a,b,c = (data[m] for m in MODES)
        assert all(len(v)==1200 for v in data.values())
        target_id = json.loads((OUT/'capture_runtime.json').read_text())['target']
        idx = json.loads((OUT/'capture_runtime.json').read_text())['target_index']
        changes = [(i,[j for j,(x,y) in enumerate(zip(a[i]['action'],c[i]['action'])) if x!=y]) for i in range(1200)]
        altered = [(i,js) for i,js in changes if js]
        action_ok = len(altered)==20 and [i for i,_ in altered]==list(range(600,620)) and all(js == [idx] for _,js in altered)
        clean = all(not r['state']['collision'] and not r['state']['teleport'] for rows in data.values() for r in rows)
        actual_effect = any(a[i]['state']['signals'][target_id]!=c[i]['state']['signals'][target_id] for i in range(600,720))
        costs = {m:dict(queued_vehicle_seconds=sum(r['queue']*.5 for r in rows[600:720]), mean_lane_speed_loss=sum(r['lane_delay_mean'] for r in rows[600:720])/120) for m,rows in data.items()}
        unchanged = all(pilot.digest(ROOT/p)==h for p,h in hashes.items())
        result = dict(exact_replay=first_mismatch(a,b),prefix=first_mismatch(a[:600],c[:600]),action_ok=action_ok,physical_events_clean=clean,actual_effect=actual_effect,hashes_unchanged=unchanged,costs=costs,control_effectiveness='UNTESTED')
        result['passed'] = result['exact_replay'] is None and result['prefix'] is None and action_ok and clean and actual_effect and unchanged
        pilot.save('decision.json',result)
        pilot.save('status.json',dict(status='COMPLETED',**result))
        print(json.dumps(result))
    except Exception as e:
        pilot.save('status.json',dict(status='FAILED',error=repr(e)))
        raise

if __name__ == '__main__':
    main()
