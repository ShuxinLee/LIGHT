"""Fresh continuous H31B3 references, exclusive WSL status and no learned control."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp
from scripts.run_h31_current_feature_probe import atomic_status

SETTINGS = ROOT / 'experiments/h31-reference-constrained-variational/settings_teacher_collection_v1.json'


def route_digest(edges: list[str]) -> str:
    return hashlib.sha256('\x1f'.join(edges).encode('utf-8')).hexdigest()


def verify(reg: dict) -> None:
    for p, h in reg['hashes'].items():
        if digest(ROOT / p) != h: raise RuntimeError('frozen source/input changed: ' + p)
    for p, h in {**reg['runtime_hashes'], **reg['library_hashes']}.items():
        if digest(Path(p)) != h: raise RuntimeError('frozen runtime/library changed: ' + p)


def prepare() -> dict:
    import yaml
    cfg = json.loads(SETTINGS.read_text())
    if cfg['seeds'] != [31101, 31102] or cfg['seconds'] != 1800 or cfg['max_parallel'] != 2:
        raise ValueError('frozen reference collection budget/seeds changed')
    out, runtime = ROOT / cfg['output_root'], Path(cfg['runtime_root'])
    out.mkdir(parents=True, exist_ok=False); runtime.mkdir(parents=True, exist_ok=False)
    prereq = {
      'reference_probe': json.loads((ROOT / cfg['prerequisite_probe']).read_text())['status'] == 'REFERENCE_ENGINEERING_PASS',
      'signed_interface': json.loads((ROOT / cfg['prerequisite_signed']).read_text())['status'] == 'SIGNED_INTERFACE_SOFTWARE_PASS'}
    reference = yaml.safe_load((ROOT / cfg['reference_config']).read_text())
    planner = json.loads((ROOT / cfg['neutral_planner_settings']).read_text())['planner']
    for seed in cfg['seeds']:
        folder = runtime / f's{seed}'; folder.mkdir(); inputs = folder / 'inputs'; inputs.mkdir()
        for field, name in (('network_file', 'network.net.xml'), ('route_file', 'traffic.rou.xml')):
            shutil.copy2(ROOT / cfg[field], inputs / name)
            if digest(inputs / name) != digest(ROOT / cfg[field]): raise RuntimeError('input sync changed')
        flags = dict(reference['world'])
        flags.update(seed=seed, only_signal_control=True, disable_route_guidance=True,
            disable_reroute=True, disable_dynamic_assignment=True, disable_emv_injection=True,
            disable_emv_preemption=True, strict_signal_transition=True,
            strict_yellow_duration_seconds=cfg['yellow_seconds'], safety_diagnostics_enabled=True,
            behavior_data={'enabled': False}, behavior_state={'enabled': False},
            behavior_reward={'enabled': False}, emv_preemption='none')
        xml = ET.Element('configuration'); input_xml = ET.SubElement(xml, 'input')
        ET.SubElement(input_xml, 'net-file', value=str(inputs / 'network.net.xml'))
        ET.SubElement(input_xml, 'route-files', value=str(inputs / 'traffic.rou.xml'))
        ET.SubElement(ET.SubElement(xml, 'time'), 'step-length', value=str(cfg['step_seconds']))
        ET.SubElement(ET.SubElement(xml, 'random_number'), 'seed', value=str(seed))
        ET.SubElement(ET.SubElement(xml, 'processing'), 'scale', value='1.0')
        ET.ElementTree(xml).write(folder / 'runtime.sumocfg', encoding='utf-8', xml_declaration=True)
        sim = json.loads((ROOT / cfg['reference_sim']).read_text())
        sim.update(seed=seed, name=f'h31b3_teacher_s{seed}', interval=cfg['step_seconds'],
                   combined_file=str(folder / 'runtime.sumocfg'), dir=str(ROOT / 'data'), scale=1., demand_scale=1.)
        save_new(folder / 'sim.json', sim); save_new(folder / 'world_flags.json', flags)
        save_new(folder / 'native_settings.json', {'planner': planner})
    protected = {}
    for ref in cfg['protected_registrations']:
        old = json.loads((ROOT / ref).read_text())
        for p, h in {**old['hashes'], **old.get('library_hashes', {})}.items():
            protected[ref + ':' + p] = digest(Path(p) if Path(p).is_absolute() else ROOT / p) == h
    sources = [SETTINGS, Path(__file__), ROOT / cfg['protocol'], ROOT / cfg['auditor'], ROOT / cfg['fit_script'], ROOT / cfg['fit_auditor'],
               ROOT / 'scripts/run_h31_current_feature_probe.py', ROOT / 'scripts/audit_h31_current_feature_probe.py',
               ROOT / 'scripts/run_h29_matched_harness.py', ROOT / 'scripts/check_h30_architecture.py',
               ROOT / cfg['network_file'], ROOT / cfg['route_file'], ROOT / cfg['reference_config'],
               ROOT / cfg['reference_sim'], ROOT / cfg['neutral_planner_settings'],
               ROOT / cfg['prerequisite_probe'], ROOT / cfg['prerequisite_signed']]
    sources.extend(ROOT / ref for ref in cfg['protected_registrations'])
    for folder in ('utils/traffic', 'world', 'agent', 'generator', 'trainer', 'common'):
        sources.extend((ROOT / folder).rglob('*.py'))
    sources.extend((ROOT / 'tests').glob('test_h31*.py'))
    sources.extend((SETTINGS.parent).glob('*.md'))
    libraries = {m.__file__: digest(Path(m.__file__)) for m in
                 [importlib.import_module(n) for n in ('numpy', 'torch', 'scipy', 'libsumo', 'libsumo._libsumo', 'traci')]}
    banned = {'setRoute', 'setRouteID', 'rerouteTraveltime', 'rerouteEffort', 'changeTarget', 'setSpeed',
              'setAcceleration', 'slowDown', 'changeLane', 'saveState', 'loadState'}
    violations = []
    for source in [Path(__file__), ROOT / cfg['fit_script'], ROOT / cfg['auditor'], ROOT / cfg['fit_auditor'], ROOT / 'utils/traffic/h31_teacher_learning.py']:
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                violations.append([str(source.relative_to(ROOT)), node.lineno, node.func.attr])
    reg = {'registered_utc': stamp(), 'settings': cfg,
           'hashes': {str(p.relative_to(ROOT)): digest(p) for p in set(sources)},
           'runtime_hashes': {str(p): digest(p) for p in runtime.rglob('*') if p.is_file()},
           'library_hashes': libraries, 'protected_checks': protected, 'prerequisites': prereq,
           'source_guard_violations': violations, 'learned_control_authorized': False}
    save_new(out / 'registration.json', reg)
    if not all(protected.values()) or not all(prereq.values()) or violations:
        save_new(out / 'precondition_failure.json', {'status': 'FAIL_PRECONDITION', 'finished_utc': stamp()})
        raise RuntimeError('precondition failed; no traffic authorized')
    test = subprocess.run([sys.executable, '-m', 'unittest', *cfg['fixture_modules'], '-v'],
                         cwd=ROOT, text=True, capture_output=True, timeout=cfg['fixture_timeout_seconds'])
    with (out / 'software_tests.log').open('x', encoding='utf-8') as stream: stream.write(test.stdout + test.stderr)
    count = re.search(r'Ran (\d+) tests', test.stdout + test.stderr)
    verify(reg)
    ready = test.returncode == 0 and count and int(count[1]) == cfg['fixture_count']
    for seed in cfg['seeds']:
        atomic_status(runtime / f's{seed}' / 'status.json', {'status': 'PENDING' if ready else 'FAILED_SOFTWARE', 'pid': None})
    atomic_status(runtime / 'status.json', {'status': 'READY' if ready else 'FAILED_SOFTWARE', 'max_parallel': cfg['max_parallel']})
    save_new(out / 'preparation.json', {'status': 'READY' if ready else 'FAILED_SOFTWARE', 'returncode': test.returncode,
        'fixture_count': int(count[1]) if count else None, 'source_count': len(reg['hashes']),
        'protected_checks': len(protected), 'finished_utc': stamp(), 'simulation_started': False})
    if not ready: raise RuntimeError('fixtures failed; original logs retained')
    return reg


def collect(seed: int, reg: dict) -> None:
    import numpy as np
    import torch
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from scripts.run_h29_matched_harness import tick_record
    from utils.traffic.h29_baseline_adapters import NeutralNetworkAdapter
    from utils.traffic.h29_common_interval import NativeIntervalRewards
    from utils.traffic.h31_current_features import collect_node
    from world.world_sumo import World
    verify(reg); cfg = reg['settings']; folder = Path(cfg['runtime_root']) / f's{seed}'
    if seed not in cfg['seeds'] or json.loads((folder / 'status.json').read_text())['status'] != 'CLAIMED':
        raise RuntimeError('unregistered or unclaimed child')
    random.seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    flags = json.loads((folder / 'world_flags.json').read_text())
    Registry.mapping['world_mapping']['yaml_setting'] = SimpleNamespace(param=flags)
    Registry.mapping['logger_mapping']['path'] = SimpleNamespace(path=str(folder))
    world = World(str(folder / 'sim.json'), interface='libsumo')
    result = {'status': 'RUNNING', 'seed': seed, 'actual_ticks': 0, 'complete_intervals': 0,
              'colliding_vehicle_ids': 0, 'teleport_start_ids': 0, 'route_type_errors': 0,
              'learning_updates': 0, 'scope': 'REFERENCE_TEACHER_NOT_STUDENT_OR_CONTROL_EFFICACY'}
    static = {v.attrib['id']: (v.find('route').attrib['edges'].split(), v.attrib.get('type'))
              for v in ET.parse(folder / 'inputs/traffic.rou.xml').getroot().findall('vehicle')}
    static_hash = {v: (route_digest(edges), t) for v, (edges, t) in static.items()}
    seen = set(); start = time.monotonic()
    try:
        world.reset(); world.subscribe(['lane_count', 'lane_waiting_count', 'lane_delay', 'pressure']); world._update_infos()
        if len(world.intersections) != 16 or any(len(i.phases) != 4 for i in world.intersections): raise ValueError('native topology changed')
        if not (world.only_signal_control and world.disable_route_guidance and not world.ev_enable
                and world.emv_preemption is None and not world.is_behavior_reward_enabled()): raise ValueError('control boundary changed')
        result['node_ids'] = [i.id for i in world.intersections]
        result['boundaries'] = {'only_signal_control': world.only_signal_control, 'disable_guidance': world.disable_route_guidance,
            'disable_reroute': flags['disable_reroute'], 'disable_dynamic_assignment': flags['disable_dynamic_assignment'],
            'behavior_reward_disabled': not world.is_behavior_reward_enabled()}
        adapter = NeutralNetworkAdapter(world, json.loads((folder / 'native_settings.json').read_text())['planner']); adapter.reset(False)
        generators = [CustomRewardGenerator(world, i, 'scheme_a') for i in world.intersections]
        with (folder / 'observations.jsonl').open('x', encoding='utf-8') as observations, \
             (folder / 'ticks.jsonl').open('x', encoding='utf-8') as ticks, \
             (folder / 'route_initial_receipts.jsonl').open('x', encoding='utf-8') as routes:
            decisions = int(cfg['seconds'] / cfg['step_seconds'] / cfg['action_ticks'])
            for decision in range(decisions):
                raw = [collect_node(world.eng, i, cfg['style_types'], cfg['storage_vehicle_metres']) for i in world.intersections]
                actions, context = adapter.act()
                if len(actions) != 16 or any(a not in i.phases for a, i in zip(actions, world.intersections)): raise ValueError('illegal native action')
                accumulator = NativeIntervalRewards(16, cfg['action_ticks']); qs, ds = [], []
                for tick in range(cfg['action_ticks']):
                    world.step(actions); row = tick_record(world, generators)
                    row.update(decision=decision, interval_tick=tick, phases_after={i.id: {
                        'state': world.eng.trafficlight.getRedYellowGreenState(i.id), 'target': i._strict_transition_target,
                        'green': i._strict_green_action, 'age': i.current_phase_time} for i in world.intersections})
                    row['collisions'] = list(world.eng.simulation.getCollidingVehiclesIDList())
                    row['teleports'] = list(world.eng.simulation.getStartingTeleportIDList())
                    guards = {}
                    for v in world.eng.vehicle.getIDList():
                        edges, t = list(world.eng.vehicle.getRoute(v)), world.eng.vehicle.getTypeID(v)
                        h = route_digest(edges); guards[v] = {'route_sha256': h, 'type': t}
                        if v not in seen:
                            routes.write(json.dumps({'vehicle': v, 'edges': edges, 'type': t, 'first_observed_tick': result['actual_ticks']}, allow_nan=False) + '\n')
                            seen.add(v)
                        result['route_type_errors'] += int(v not in static_hash or (h, t) != static_hash[v])
                    row['route_type_guards'] = guards
                    result['colliding_vehicle_ids'] += len(row['collisions']); result['teleport_start_ids'] += len(row['teleports'])
                    accumulator.add([r['actual_reward'] for r in row['reward_raw']])
                    qs.append([row['nodes'][i]['queue'] for i in result['node_ids']]); ds.append([row['nodes'][i]['delay'] for i in result['node_ids']])
                    ticks.write(json.dumps(row, allow_nan=False) + '\n'); ticks.flush(); result['actual_ticks'] += 1
                    if result['route_type_errors'] or row['collisions'] or row['teleports']:
                        raise RuntimeError('necessary reference safety/route/type gate failed; no retry')
                next_raw = [collect_node(world.eng, i, cfg['style_types'], cfg['storage_vehicle_metres']) for i in world.intersections]
                signals = np.column_stack((accumulator.mean(), np.mean(qs, 0), np.mean(ds, 0))).tolist()
                observations.write(json.dumps({'decision': decision, 'raw': raw, 'next_raw': next_raw,
                    'actions': actions, 'reference_context': context, 'interval_signals': signals,
                    'terminal': decision == decisions - 1, 'learning_updates': 0}, allow_nan=False) + '\n'); observations.flush(); routes.flush()
                result['complete_intervals'] += 1
                atomic_status(folder / 'status.json', {'status': 'RUNNING', 'pid': os.getpid(), 'last_decision': decision + 1,
                              'simulator_time': float(world.eng.simulation.getTime()), 'updated_utc': stamp()})
                if (decision + 1) % 10 == 0: print(f'[{stamp()}] teacher seed={seed} decision={decision+1}/{decisions} updates=0', flush=True)
        result.update(status='RAW_COMPLETED_AUDIT_PENDING', finished_utc=stamp(),
            native_phase_states={i.id: [p.state for p in i.green_phases] for i in world.intersections},
            completed_trips=len(world.vehicles), unfinished_vehicle_ids=list(world.eng.vehicle.getIDList()),
            completed_travel_times=dict(world.vehicles), travel_time_completed_only=float(np.mean(list(world.vehicles.values()))) if world.vehicles else None,
            wall_seconds=time.monotonic() - start)
        save_new(folder / 'result.json', result)
    except BaseException as exc:
        result.update(status='FAILED_ENGINEERING', exception_type=type(exc).__name__, exception=str(exc),
                      finished_utc=stamp(), wall_seconds=time.monotonic() - start)
        save_new(folder / 'partial_result.json', result)
        raise
    finally: world.eng.close()


def synchronize(seed: int, reg: dict) -> Path:
    cfg = reg['settings']; folder = Path(cfg['runtime_root']) / f's{seed}'
    out = ROOT / cfg['output_root'] / f's{seed}'; out.mkdir(exist_ok=False)
    hashes = {}
    for source in folder.rglob('*'):
        if not source.is_file(): continue
        destination = out / 'runtime_receipts' / source.relative_to(folder); destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if digest(destination) != digest(source): raise RuntimeError('output receipt mismatch')
        hashes[str(destination.relative_to(ROOT))] = digest(destination)
    save_new(out / 'sync_manifest.json', {'hashes': hashes, 'finished_utc': stamp()})
    return out


def controller(reg: dict, workers: int) -> dict:
    import fcntl
    cfg = reg['settings']; runtime = Path(cfg['runtime_root']); output = ROOT / cfg['output_root']
    if workers < 1 or workers > cfg['max_parallel']: raise ValueError('worker budget exceeds registration')
    with (runtime / '.controller.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); verify(reg)
        states = {s: json.loads((runtime / f's{s}' / 'status.json').read_text())['status'] for s in cfg['seeds']}
        if any(v not in ('PENDING', 'COMPLETED') for v in states.values()): raise RuntimeError('stale/failed/active state needs evidence review, no retry')
        pending = [s for s, v in states.items() if v == 'PENDING']; running = {}; failed = False
        while pending or running:
            while pending and len(running) < workers and not failed:
                seed = pending.pop(0); folder = runtime / f's{seed}'
                atomic_status(folder / 'status.json', {'status': 'CLAIMED', 'controller_pid': os.getpid(), 'start_utc': stamp()})
                log = (folder / 'run.log').open('x', encoding='utf-8')
                p = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), '--child', '--seed', str(seed)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, SUMO_HOME='/usr/share/sumo'))
                running[seed] = p, log, time.monotonic()
            if not running: break
            for seed, (p, log, started) in list(running.items()):
                if p.poll() is None and time.monotonic() - started > cfg['wall_timeout_seconds']:
                    p.terminate(); p.wait(timeout=30); failed = True
                if p.poll() is None: continue
                log.close(); del running[seed]; out = synchronize(seed, reg)
                audit = subprocess.run([sys.executable, '-u', str(ROOT / cfg['auditor']), '--seed', str(seed)],
                    cwd=ROOT, text=True, capture_output=True, timeout=cfg['audit_timeout_seconds'])
                with (out / 'audit.log').open('x', encoding='utf-8') as stream: stream.write(audit.stdout + audit.stderr)
                success = p.returncode == 0 and audit.returncode == 0
                atomic_status(runtime / f's{seed}' / 'status.json', {'status': 'COMPLETED' if success else 'FAILED',
                              'pid': None, 'child_returncode': p.returncode, 'audit_returncode': audit.returncode, 'finished_utc': stamp()})
                failed = failed or not success
            atomic_status(runtime / 'status.json', {'status': 'RUNNING' if running else 'FINALIZING',
                'controller_pid': os.getpid(), 'running': list(running), 'pending': pending, 'failed': failed, 'updated_utc': stamp()})
            if running: time.sleep(1)
        verify(reg)
        states = {s: json.loads((runtime / f's{s}' / 'status.json').read_text())['status'] for s in cfg['seeds']}
        result = {'status': 'TEACHER_COLLECTION_PASS' if all(v == 'COMPLETED' for v in states.values()) else 'STOPPED_AFTER_FAILURE',
                  'states': states, 'finished_utc': stamp(), 'learned_control_authorized': False, 'max_parallel': workers}
        atomic_status(runtime / 'status.json', result); save_new(output / 'controller_result.json', result)
        print(json.dumps(result, sort_keys=True))
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true'); mode.add_argument('--run', action='store_true'); mode.add_argument('--child', action='store_true')
    parser.add_argument('--seed', type=int); parser.add_argument('--all', action='store_true'); parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-parallel', type=int, default=2); args = parser.parse_args()
    if args.prepare: reg = prepare(); print(json.dumps({'registered_utc': reg['registered_utc'], 'source_count': len(reg['hashes'])}))
    else:
        cfg = json.loads(SETTINGS.read_text()); reg = json.loads((ROOT / cfg['output_root'] / 'registration.json').read_text())
        if args.child: collect(args.seed, reg)
        else:
            if not args.all: raise ValueError('registered two-reference batch requires --all')
            result = controller(reg, args.max_parallel)
            if result['status'] != 'TEACHER_COLLECTION_PASS': raise SystemExit(1)


if __name__ == '__main__': main()
