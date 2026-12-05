"""Fresh-process identical action replay engineering gate, 600 seconds."""
from pathlib import Path
import sys, os, json, runpy, subprocess, shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_h20_measurement_pilot as pilot
OUT=ROOT/'outputs/behavior_signal_summary/dbh_h20_action_replay/v1'
BASE=ROOT/'data/output_data/tsc/sumo_safety_s4_shared_ppo_lc/changsha4x4_safety_s4_seed321'

class HorizonReached(Exception): pass

def child(mode: str) -> None:
    from world.world_sumo import World
    from utils.behavior.replay_state import snapshot
    tape=list(map(json.loads,(OUT/'capture.jsonl').read_text().splitlines())) if mode=='replay' else None
    if tape is not None:
        from agent.shared_ppo import SharedPPOAgent
        # The tape supplies actual actions; do not sample the policy on replay.
        SharedPPOAgent.get_action=lambda self,*a,**k: 0
    original=World.step; count=0; current=[]
    with (OUT/f'{mode}.jsonl').open('x') as stream:
        def measured(world, action=None):
            nonlocal count
            current[:]=[world]
            actual=tape[count]['action'] if tape is not None else [int(x) for x in action]
            original(world,actual)
            state=snapshot(world)
            stream.write(json.dumps(dict(action=actual,state=state),allow_nan=False)+'\n')
            count+=1
            if count==1200:
                assert state['time']==600.
                raise HorizonReached()
        World.step=measured
        sys.argv=['run.py','-t','tsc','-a','safety_s4_shared_ppo_lc','-w','sumo','-n','changsha4x4_safety_s4_seed321',
                  '-d','onfly','--interface','libsumo','--seed','321','--prefix',f'h20_action_{mode}_v1',
                  '--ngpu','0','--debug','false']
        try: runpy.run_path(str(ROOT/'run.py'),run_name='__main__')
        except HorizonReached: pass
        finally:
            if current: current[0].eng.close()
        assert count==1200

def main() -> None:
    os.chdir(ROOT)
    if len(sys.argv)>1: child(sys.argv[1]); return
    from scripts import run_dbh_safety_s4 as safety
    from utils.behavior.replay_state import first_mismatch
    for mode in ('capture','replay'):
        if (BASE/f'h20_action_{mode}_v1').exists(): raise FileExistsError('existing target')
    OUT.mkdir(parents=True,exist_ok=False)
    pilot.OUT=OUT
    paths=[Path(__file__),ROOT/'utils/behavior/replay_state.py',ROOT/'world/world_sumo.py',
           ROOT/'experiments/h20-service-dynamics/protocol_action_replay_feasibility_v1.md',
           ROOT/'configs/sim/changsha4x4_safety_s4_seed321.cfg',
           ROOT/'data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml']
    hashes={str(p.relative_to(ROOT)):pilot.digest(p) for p in paths}
    manifest=safety.checkpoint_manifest(321)
    pilot.save('registration.json',dict(hashes=hashes,checkpoints=manifest,steps=1200,seed=321))
    try:
        for mode in ('capture','replay'):
            target=BASE/f'h20_action_{mode}_v1'/'model'; target.mkdir(parents=True)
            for name in manifest: shutil.copy2(safety.source_model_dir(321)/name,target/name)
            pilot.save('status.json',dict(status='RUNNING',mode=mode,pid=os.getpid()))
            with (OUT/f'{mode}.log').open('x') as log:
                subprocess.run([sys.executable,'-u',str(Path(__file__)),mode],env=dict(os.environ,SUMO_HOME='/usr/share/sumo'),
                               stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        a=list(map(json.loads,(OUT/'capture.jsonl').read_text().splitlines()))
        b=list(map(json.loads,(OUT/'replay.jsonl').read_text().splitlines()))
        error=first_mismatch(a,b)
        unchanged=all(pilot.digest(ROOT/p)==h for p,h in hashes.items())
        result=dict(passed=error is None and unchanged and len(a)==1200 and len(b)==1200,
                    mismatch=error,hashes_unchanged=unchanged,steps=len(a),control_effect='UNTESTED')
        pilot.save('decision.json',result); pilot.save('status.json',dict(status='COMPLETED',**result))
        print(json.dumps(result))
    except Exception as e:
        pilot.save('status.json',dict(status='FAILED',error=repr(e))); raise

if __name__=='__main__': main()
