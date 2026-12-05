"""Register and execute one H30B fresh identity-replay engineering batch."""

from __future__ import annotations

import argparse
import gzip
import inspect
import json
import os
from pathlib import Path
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, stamp, save_new, source_guard, workspace_path

SETTINGS = ROOT / 'experiments/h30-reference-pareto-dynamics/identity_replay_settings_v1.json'


def verify(reg: dict[str, Any]) -> None:
    for path, expected in reg['hashes'].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f'changed source/input: {path}')
    for section in ('library_hashes', 'runtime_hashes'):
        for path, expected in reg[section].items():
            if digest(Path(path)) != expected:
                raise ValueError(f'changed registered {section}: {path}')


def prepare() -> dict[str, Any]:
    import libsumo
    import yaml
    cfg = json.loads(SETTINGS.read_text())
    output, runtime = workspace_path(cfg['output_root']), Path(cfg['runtime_root'])
    if not runtime.is_absolute() or runtime.as_posix().startswith('/mnt/'):
        raise ValueError('runtime must be explicitly registered WSL-local')
    if output.exists() or runtime.exists():
        raise FileExistsError('old output/runtime requires evidence audit, not overwrite or retry')
    output.mkdir(parents=True)
    software = subprocess.run([sys.executable, '-m', 'unittest', *cfg['software_test_modules'], '-v'],
                              cwd=ROOT, capture_output=True, text=True, timeout=180)
    (output / 'software_tests.log').write_text(software.stdout + software.stderr)
    if software.returncode:
        raise RuntimeError('source fixtures failed; preserve their log')
    protected_checks = []
    for key in ('protected_registration', 'h30a_registration'):
        prior = json.loads(workspace_path(cfg[key]).read_text())
        for path, expected in prior['hashes'].items():
            protected_checks.append({'path': path, 'passed': digest(ROOT / path) == expected})
        for path, expected in prior.get('library_hashes', {}).items():
            protected_checks.append({'path': path, 'passed': digest(Path(path)) == expected})
    if not all(r['passed'] for r in protected_checks):
        save_new(output / 'preflight_failure.json', {'checks': protected_checks})
        raise ValueError('protected hash drift')
    new_sources = [ROOT / path for path in ('utils/traffic/h30_causal_features.py',
        'utils/traffic/h30_identity_replay.py', 'scripts/run_h30_identity_replay.py',
        'scripts/audit_h30_identity_replay.py')]
    guards = {str(p.relative_to(ROOT)): source_guard(p) for p in new_sources}
    if not all(g['passed'] for g in guards.values()):
        save_new(output / 'source_guard_failure.json', guards)
        raise ValueError('forbidden vehicle setter')
    runtime.mkdir(parents=True)
    inputs = runtime / 'inputs'
    inputs.mkdir()
    copy_checks = []
    for key in ('network_file', 'route_file'):
        source = workspace_path(cfg[key])
        target = inputs / source.name
        shutil.copy2(source, target)
        copy_checks.append({'source': str(source.relative_to(ROOT)), 'target': str(target),
                            'sha256': digest(target), 'passed': digest(source) == digest(target)})
    if not all(r['passed'] for r in copy_checks):
        raise ValueError('immutable input copy mismatch')
    xml = ET.Element('configuration')
    inp = ET.SubElement(xml, 'input')
    ET.SubElement(inp, 'net-file', value=str(inputs / Path(cfg['network_file']).name))
    ET.SubElement(inp, 'route-files', value=str(inputs / Path(cfg['route_file']).name))
    ET.SubElement(ET.SubElement(xml, 'time'), 'step-length', value=str(cfg['step_seconds']))
    ET.SubElement(ET.SubElement(xml, 'random_number'), 'seed', value=str(cfg['seed']))
    ET.SubElement(ET.SubElement(xml, 'processing'), 'scale', value='1.0')
    serialization = ET.SubElement(xml, 'output')
    ET.SubElement(serialization, 'save-state.rng', value='true')
    ET.SubElement(serialization, 'save-state.precision', value=str(cfg['save_state_precision']))
    ET.ElementTree(xml).write(runtime / 'runtime.sumocfg', encoding='utf-8', xml_declaration=True)
    sim = json.loads(workspace_path(cfg['reference_sim']).read_text())
    sim.update(name='h30b_identity_s30100', seed=cfg['seed'], interval=cfg['step_seconds'],
               dir=str(inputs), roadnetFile=Path(cfg['network_file']).name,
               flowFile=Path(cfg['route_file']).name, combined_file=str(runtime / 'runtime.sumocfg'),
               scale=1., demand_scale=1.)
    reference = yaml.safe_load(workspace_path(cfg['reference_config']).read_text())
    flags = dict(reference['world'])
    flags.update(seed=cfg['seed'], only_signal_control=True, disable_route_guidance=True,
        disable_reroute=True, disable_dynamic_assignment=True, disable_emv_injection=True,
        disable_emv_preemption=True, strict_signal_transition=True,
        strict_yellow_duration_seconds=cfg['yellow_seconds'], safety_diagnostics_enabled=True,
        behavior_data={'enabled': False}, behavior_state={'enabled': False},
        behavior_reward={'enabled': False}, emv_preemption='none')
    planner = json.loads(workspace_path(cfg['neutral_planner_settings']).read_text())['planner']
    save_new(runtime / 'sim.json', sim)
    save_new(runtime / 'world_flags.json', flags)
    save_new(runtime / 'planner.json', planner)
    paths = [SETTINGS, *new_sources, ROOT / 'tests/test_h30_identity_replay.py',
        ROOT / 'tests/test_h30_reference_pareto_dynamics.py', ROOT / 'scripts/check_h30_architecture.py',
        ROOT / 'scripts/run_h29_matched_harness.py', ROOT / 'utils/traffic/h29_baseline_adapters.py',
        ROOT / 'utils/traffic/network_predictive_control_recovery1.py', ROOT / 'utils/traffic/phase_pressure.py',
        ROOT / 'utils/traffic/movement_competition_features.py', ROOT / 'world/world_sumo.py',
        ROOT / 'generator/custom_reward.py', ROOT / 'generator/lane_vehicle.py',
        ROOT / 'utils/traffic/h29_common_interval.py',
        ROOT / 'outputs/behavior_signal_summary/dbh_h30/h30a_architecture_report.md']
    paths += list(SETTINGS.parent.glob('*.md'))
    paths += [workspace_path(cfg[key]) for key in ('network_file', 'route_file', 'reference_config',
        'reference_sim', 'neutral_planner_settings', 'protected_registration', 'h30a_registration')]
    libraries = [Path(libsumo.__file__), Path(inspect.getfile(libsumo.simulation.saveState))]
    libraries += list(Path(libsumo.__file__).parent.glob('*.so'))
    text = software.stdout + software.stderr
    reg = {'registered_utc': stamp(), 'stage': cfg['stage'], 'settings': cfg,
        'source_fixture_count': int(re.search(r'Ran (\d+) tests', text).group(1)),
        'protected_checks': protected_checks, 'source_guards': guards, 'input_copy_checks': copy_checks,
        'hashes': {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))},
        'runtime_hashes': {str(p): digest(p) for p in runtime.rglob('*') if p.is_file()},
        'library_hashes': {str(p): digest(p) for p in sorted(set(libraries))},
        'command': [sys.executable, '-u', str(Path(__file__).resolve()), '--child'],
        'maximum_simulation_ticks': 1800, 'reference_actions_only': True,
        'no_policy_training': True, 'formal_authorized': False}
    save_new(output / 'registration.json', reg)
    save_new(runtime / 'registration.json', reg)
    verify(reg)
    print(json.dumps({'prepared': True, 'registered_utc': reg['registered_utc'],
                      'source_tests': reg['source_fixture_count'], 'hashes': len(reg['hashes']),
                      'runtime': str(runtime)}))
    return reg


def child(reg: dict[str, Any]) -> None:
    import numpy as np
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from scripts.run_h29_matched_harness import tick_record
    from utils.traffic.h29_baseline_adapters import NeutralNetworkAdapter
    from utils.traffic.h29_common_interval import NativeIntervalRewards
    from utils.traffic.h30_causal_features import collect_current, features, proposal
    from utils.traffic.h30_identity_replay import capture, restore, cache_state, cache_hash, canonical, current_engine_state
    from world.world_sumo import World
    verify(reg)
    cfg = reg['settings']
    runtime = Path(cfg['runtime_root'])
    random.seed(cfg['seed']); np.random.seed(cfg['seed'])
    flags = json.loads((runtime / 'world_flags.json').read_text())
    Registry.mapping['world_mapping']['yaml_setting'] = SimpleNamespace(param=flags)
    Registry.mapping['logger_mapping']['path'] = SimpleNamespace(path=str(runtime))
    world = World(str(runtime / 'sim.json'), interface='libsumo')
    snapshots: list[dict[str, Any]] = []
    actions_list: list[list[int]] = []
    (runtime / 'snapshots').mkdir()
    started = time.monotonic()
    total_ticks = 0
    try:
        world.reset()
        world.subscribe(['lane_count', 'lane_waiting_count', 'lane_delay', 'pressure'])
        world._update_infos()
        if len(world.intersections) != 16 or any(n.phases != [0, 1, 2, 3] for n in world.intersections):
            raise ValueError('native topology/action mapping drift')
        if not (world.only_signal_control and world.disable_route_guidance and not world.ev_enable and
                world.emv_preemption is None and not world.is_behavior_reward_enabled()):
            raise ValueError('signal-only boundary failed')
        adapter = NeutralNetworkAdapter(world, json.loads((runtime / 'planner.json').read_text()))
        adapter.reset(False)
        generators = [CustomRewardGenerator(world, inter, 'scheme_a') for inter in world.intersections]
        save_new(runtime / 'environment.json', {'engine_version': list(world.eng.simulation.getVersion()),
            'sumo_cmd': world.sumo_cmd, 'node_ids': [str(n.id) for n in world.intersections],
            'green_states': {str(n.id): [p.state for p in n.green_phases] for n in world.intersections},
            'initial_boundaries': flags, 'interface': 'libsumo', 'no_training': True})
        static = {v.attrib['id']: (v.find('route').attrib['edges'].split(), v.attrib.get('type'))
                  for v in ET.parse(runtime / 'inputs' / Path(cfg['route_file']).name).getroot().findall('vehicle')}
        with gzip.open(runtime / 'ticks.jsonl.gz', 'xt', encoding='utf-8') as ticks, \
                gzip.open(runtime / 'features.jsonl.gz', 'xt', encoding='utf-8') as queries, \
                (runtime / 'intervals.jsonl').open('x') as receipts:
            def query(window: int, branch: str, acts: list[int]) -> None:
                raw = collect_current(world, cfg['style_types'], [float(g.generate()[0]) for g in generators],
                                      cfg['vehicle_storage_meters'])
                alternatives = [{'cardinality': c, 'candidate': proposal(acts, window, c),
                                 'features': features(raw, acts, proposal(acts, window, c))}
                                for c in cfg['cardinalities']]
                queried, context = adapter.act()
                queries.write(json.dumps({'window': window, 'branch': branch, 'raw': raw,
                    'reference': acts, 'recomputed_reference': queried, 'reference_context': context,
                    'alternatives_features_only': alternatives, 'cache_hash': cache_hash(world)}, allow_nan=False) + '\n')

            def interval(window: int, branch: str, acts: list[int]) -> None:
                nonlocal total_ticks
                accumulator = NativeIntervalRewards(16, cfg['action_ticks'])
                metrics = []
                for tick in range(cfg['action_ticks']):
                    before = current_engine_state(world)['signals']
                    world.step(acts)
                    row = tick_record(world, generators)
                    accumulator.add([r['actual_reward'] for r in row['reward_raw']])
                    metrics.append((row['queue'], row['delay']))
                    engine = current_engine_state(world)
                    guard_errors = [v for v, record in engine['vehicles'].items()
                                    if v not in static or (record['route'], record['type']) != static[v]]
                    row.update(window=window, branch=branch, interval_tick=tick, actions=acts,
                        signals_before=before, engine=engine, caches=canonical(cache_state(world)),
                        cache_hash=cache_hash(world), route_type_errors=guard_errors,
                        python_rng_hash=__import__('hashlib').sha256(pickle.dumps(random.getstate())).hexdigest(),
                        numpy_rng_hash=__import__('hashlib').sha256(pickle.dumps(np.random.get_state())).hexdigest())
                    ticks.write(json.dumps(row, allow_nan=False) + '\n')
                    total_ticks += 1
                    if engine['collision'] or engine['teleport'] or guard_errors:
                        raise RuntimeError('registered necessary safety or route/type condition failed')
                receipts.write(json.dumps({'window': window, 'branch': branch,
                    'node_reward_20tick_mean': accumulator.mean().tolist(),
                    'queue_20tick_mean': float(np.mean([r[0] for r in metrics])),
                    'delay_20tick_mean': float(np.mean([r[1] for r in metrics]))}, allow_nan=False) + '\n')

            windows = int(cfg['source_seconds'] / (cfg['step_seconds'] * cfg['action_ticks']))
            for window in range(windows):
                actions, _ = adapter.act()
                saved = capture(world, runtime / 'snapshots' / f'source_{window:02}.xml')
                with (runtime / 'snapshots' / f'python_{window:02}.pickle').open('xb') as handle:
                    pickle.dump(saved, handle)
                snapshots.append(saved); actions_list.append(actions)
                query(window, 'source', actions)
                interval(window, 'source', actions)
            final_state = capture(world, runtime / 'snapshots/final_source.xml')
            for window, (saved, actions) in enumerate(zip(snapshots, actions_list)):
                for branch in ('replay_a', 'replay_b'):
                    restore(world, saved)
                    query(window, branch, actions)
                    interval(window, branch, actions)
                restore(world, final_state)
                print(f'H30B window={window + 1}/{windows} ticks={total_ticks} source_clock={world.eng.simulation.getTime()}', flush=True)
        save_new(runtime / 'raw_result.json', {'raw_execution_complete': total_ticks == 1800,
            'simulation_ticks': total_ticks, 'source_windows': windows, 'finished_utc': stamp(),
            'wall_seconds': time.monotonic() - started, 'control_gain_verified': False,
            'prediction_collection_authorized': False, 'no_intervention_executed': True})
    finally:
        world.eng.close()


def sync(runtime: Path, output: Path) -> None:
    manifest = []
    for path in sorted(runtime.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(runtime)
        dest = output / 'runtime_copy' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(f'output copy exists: {rel}')
        shutil.copy2(path, dest)
        expected = digest(path)
        if digest(dest) != expected:
            raise ValueError('output synchronization hash mismatch')
        manifest.append({'path': str(rel), 'runtime_sha256': expected, 'copy_sha256': digest(dest),
                         'bytes': path.stat().st_size})
    save_new(output / 'output_sync_manifest.json', {'copied_utc': stamp(), 'files': manifest,
                                                  'passed': True})


def run(reg: dict[str, Any]) -> None:
    import fcntl
    cfg = reg['settings']
    runtime, output = Path(cfg['runtime_root']), workspace_path(cfg['output_root'])
    verify(reg)
    with (runtime.parent / 'identity_replay_controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_new(runtime / 'claim.json', {'pid': os.getpid(), 'claimed_utc': stamp(), 'status': 'CLAIMED_ONCE'})
        started = time.monotonic()
        error = None
        try:
            with (runtime / 'run.log').open('x') as log:
                completed = subprocess.run(reg['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    timeout=cfg['wall_timeout_seconds'], env=dict(os.environ, SUMO_HOME='/usr/share/sumo'))
            if completed.returncode:
                error = f'child exited {completed.returncode}; raw incomplete and retained'
        except Exception as exc:
            error = repr(exc)
        save_new(runtime / 'controller_result.json', {'error': error, 'finished_utc': stamp(),
            'wall_seconds': time.monotonic() - started, 'claim_pid': os.getpid(), 'raw_complete': error is None})
        sync(runtime, output)
        audit = subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/audit_h30_identity_replay.py'),
            '--output', cfg['output_root']], cwd=ROOT, capture_output=True, text=True, timeout=180)
        (output / 'audit.log').write_text(audit.stdout + audit.stderr)
        print(audit.stdout, end='')
        if audit.returncode:
            print('H30B engineering gate FAILED; no predictive collection or rerun authorized')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--run', action='store_true')
    group.add_argument('--child', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.prepare:
        prepare()
    else:
        cfg = json.loads(SETTINGS.read_text())
        reg = json.loads(workspace_path(cfg['output_root']).joinpath('registration.json').read_text())
        (child if args.child else run)(reg)


if __name__ == '__main__':
    main()
