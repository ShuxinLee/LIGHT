"""Bounded native-baseline smoke suite; never ranks untrained policies."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT/'outputs/behavior_signal_summary/b22_baselines/smoke_v1'
METHODS = {
    'fixedtime': ('configs/tsc/fixedtime.yml', 'fixedtime', False),
    'maxpressure': ('configs/tsc/maxpressure.yml', 'maxpressure', False),
    'sotl': ('configs/tsc/sotl.yml', 'sotl', False),
    'dqn': ('configs/tsc/dqn.yml', 'dqn', True),
    'presslight': ('configs/tsc/presslight.yml', 'presslight', True),
    'ppo': ('configs/tsc/ppo.yml', 'ppo', True),
    'ppo_lc': ('configs/experiments_dbh_redesign_h4/exp_redesign_h4_ppo_lc.yml', 'exp_redesign_h4_ppo_lc', True),
    'shared_ppo_lc': ('configs/experiments_dbh_redesign_h4/exp_redesign_h4_shared_ppo_lc.yml', 'exp_redesign_h4_shared_ppo_lc', True),
}


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alias(method: str) -> str:
    return f'b22_{method}_smoke'


def child(method: str) -> None:
    import agent
    import torch
    from common.registry import Registry
    from world.world_sumo import World
    Registry.mapping['model_mapping'][alias(method)] = Registry.mapping['model_mapping'][METHODS[method][1]]
    directory = OUT/method
    state = dict(optimizer_steps=0, parameter_changed=False, world_steps=0,
                 collisions=0, teleports=0, intersections=0, action_counts=[])
    for optimizer_class in (torch.optim.Adam, torch.optim.RMSprop):
        original = optimizer_class.step
        def tracked(self, *args, _original=original, **kwargs):
            parameters = [p for group in self.param_groups for p in group['params']]
            before = [p.detach().clone() for p in parameters]
            result = _original(self, *args, **kwargs)
            state['optimizer_steps'] += 1
            state['parameter_changed'] |= any(not torch.equal(p.detach(), b) for p, b in zip(parameters, before))
            return result
        optimizer_class.step = tracked
    original_step = World.step
    worlds = []
    def observe(world, action=None):
        if not worlds:
            worlds.append(world)
            state['intersections'] = len(world.intersections)
            state['action_counts'] = [len(i.phases) for i in world.intersections]
        result = original_step(world, action)
        state['world_steps'] += 1
        state['collisions'] += len(world.eng.simulation.getCollidingVehiclesIDList())
        state['teleports'] += len(world.eng.simulation.getStartingTeleportIDList())
        return result
    World.step = observe
    sys.argv = ['run.py', '-t', 'tsc', '-a', alias(method), '-w', 'sumo', '-n', alias(method),
                '-d', 'onfly', '--interface', 'libsumo', '--seed', '1101', '--prefix', 'v1',
                '--ngpu', '0', '--debug', 'false']
    try:
        runpy.run_path(str(ROOT/'run.py'), run_name='__main__')
    finally:
        save(directory/'runtime.json', state)
        if worlds:
            try:
                worlds[0].eng.close()
            except Exception:
                pass


def prepare() -> dict:
    import yaml
    from utils.logger import load_config
    OUT.mkdir(parents=True, exist_ok=False)
    reference = json.loads((ROOT/'configs/sim/changsha4x4_safety_s4_seed321.cfg').read_text())
    inputs = [ROOT/reference['dir']/reference[k] for k in ('roadnetFile', 'flowFile')]
    frozen = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    for method, (config_path, _, learned) in METHODS.items():
        directory = OUT/method
        directory.mkdir()
        cfgpath = ROOT/f'configs/tsc/{alias(method)}.yml'
        simpath = ROOT/f'configs/sim/{alias(method)}.cfg'
        assert not cfgpath.exists() and not simpath.exists(), 'Existing configuration preserved'
        config, _ = load_config(config_path)
        config['world'].update(interval=.5, seed=1101, freeze_sim_config=True,
            only_signal_control=True, disable_route_guidance=True, disable_reroute=True,
            disable_dynamic_assignment=True, disable_emv_injection=True, disable_emv_preemption=True,
            emv_preemption='none', strict_signal_transition=True, strict_yellow_duration_seconds=3.,
            safety_diagnostics_enabled=True, behavior_state={'enabled': False},
            behavior_data={'enabled': False}, behavior_reward={'enabled': False})
        config['model'].update(name=alias(method), device='cuda', train_model=learned,
            test_model=True, load_model=False, batch_size=32, update_interval=32,
            behavior_gate=False, behavior_graph=False, behavior_confidence=False,
            use_behavior_gate=False, use_behavior_graph=False, use_behavior_confidence=False)
        config['trainer'].update(episodes=1, steps=1200, test_steps=1200, action_interval=20,
            test_when_train=False, learning_start=32, buffer_size=256,
            update_model_rate=1, update_target_rate=10)
        config['logger']['save_rate'] = 1
        cfgpath.write_text(yaml.safe_dump(config, sort_keys=False))
        xml = ET.Element('configuration')
        inp = ET.SubElement(xml, 'input')
        for tag, path in zip(('net-file','route-files'), inputs):
            ET.SubElement(inp, tag, value=str(path.resolve()))
        for parent, tag, value in (('random_number','seed','1101'), ('time','step-length','.5'), ('processing','scale','1')):
            ET.SubElement(ET.SubElement(xml, parent), tag, value=value)
        runtime = directory/'runtime.sumocfg'
        ET.ElementTree(xml).write(runtime)
        simpath.write_text(json.dumps({**reference, 'name': alias(method), 'seed': 1101,
                                     'combined_file': str(runtime.resolve())}, indent=2))
        for path in (cfgpath, simpath, runtime):
            frozen[str(path.relative_to(ROOT))] = digest(path)
        save(directory/'status.json', dict(status='PENDING'))
    for path in [Path(__file__), ROOT/'experiments/b22-baseline-selection/protocol_v1.md',
                 *[p for folder in ('agent','trainer','world','generator') for p in (ROOT/folder).glob('*.py')]]:
        frozen[str(path.relative_to(ROOT))] = digest(path)
    save(OUT/'registration.json', dict(hashes=frozen, methods=list(METHODS), seed=1101, max_parallel=2,
                                     rank_authorized=False, scenario='S4 synthetic spatial heterogeneity'))
    return frozen


def execute(method: str, hashes: dict) -> dict:
    directory = OUT/method
    if json.loads((directory/'status.json').read_text())['status'] == 'COMPLETED':
        return json.loads((directory/'decision.json').read_text())
    started = time.monotonic()
    try:
        assert all(digest(ROOT/p) == h for p, h in hashes.items()), 'Input/code drift'
        with (directory/'run.log').open('x') as log:
            p = subprocess.Popen([sys.executable, '-u', __file__, '--child', method],
                stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, SUMO_HOME='/usr/share/sumo'))
            save(directory/'status.json', dict(status='RUNNING', pid=p.pid))
            try:
                code = p.wait(timeout=900)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
                raise
        r = json.loads((directory/'runtime.json').read_text()) if (directory/'runtime.json').exists() else {}
        checks = dict(exit_ok=code == 0, phase_shape=r.get('action_counts') == [4]*16,
            duration=r.get('world_steps') == (2400 if METHODS[method][2] else 1200),
            safety=r.get('collisions', -1) == 0 and r.get('teleports', -1) == 0,
            updates=(r.get('optimizer_steps',0) > 0 and r.get('parameter_changed',False)) if METHODS[method][2] else True,
            unchanged=all(digest(ROOT/p) == h for p, h in hashes.items()),
            final_metric='Final Travel Time is' in (directory/'run.log').read_text())
        result = dict(method=method, checks=checks, passed=all(checks.values()), seconds=time.monotonic()-started)
        save(directory/'decision.json', result)
        save(directory/'status.json', dict(status='COMPLETED' if code == 0 else 'FAILED', passed=result['passed']))
        return result
    except Exception as error:
        save(directory/'status.json', dict(status='FAILED', error=repr(error)))
        return dict(method=method, passed=False, error=repr(error))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--child', choices=METHODS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return
    import fcntl
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with (OUT.parent/'smoke_controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes = json.loads((OUT/'registration.json').read_text())['hashes'] if args.resume else prepare()
        if args.resume:
            assert all(json.loads((OUT/m/'status.json').read_text())['status'] in ('PENDING','COMPLETED') for m in METHODS), 'Audit failed/stale runs before recovery'
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda m: execute(m, hashes), METHODS))
        save(OUT/'decision.json', dict(passed=all(r['passed'] for r in results), methods=results, ranking_authorized=False))
        print(json.dumps(results))


if __name__ == '__main__':
    main()
