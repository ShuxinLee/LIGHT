"""Frozen H29D five-arm engineering preflight, never performance selection."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h29_movement_competition_smoke import assert_hashes, digest, save, stamp, weight_hash

SETTINGS = ROOT / 'experiments/h29-movement-competitive-ddqn/matched_baseline_harness_settings_v1.json'
PROTOCOL = ROOT / 'experiments/h29-movement-competitive-ddqn/protocol_matched_baseline_harness_v1.md'


def source_guard(paths: list[Path]) -> dict[str, Any]:
    forbidden = {'setRoute', 'setRouteID', 'rerouteTraveltime', 'rerouteEffort',
                 'setSpeed', 'slowDown', 'setAcceleration', 'changeLane', 'changeTarget'}
    failures = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in forbidden:
                failures.append({'file': str(path.relative_to(ROOT)), 'line': node.lineno, 'call': node.func.attr})
    return {'passed': not failures, 'failures': failures,
            'guard_scope': 'new_harness_and_policy_adapters_not_disabled_legacy_world_branches'}


def prepare() -> dict[str, Any]:
    import pfrl
    import yaml
    cfg = json.loads(SETTINGS.read_text(encoding='utf-8'))
    output = ROOT / cfg['output_root']
    if (output / 'registration.json').exists():
        raise RuntimeError('registration exists; resume rather than overwrite')
    tests = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests',
                            '-p', 'test_h29*.py', '-v'], capture_output=True, text=True,
                           env=dict(os.environ, SUMO_HOME='/usr/share/sumo'))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'software_test.log').open('x', encoding='utf-8') as handle:
        handle.write(tests.stdout + tests.stderr)
    if tests.returncode:
        raise RuntimeError('software preflight failed; preserve its log')
    reference = yaml.safe_load((ROOT / cfg['reference_config']).read_text(encoding='utf-8'))
    mp = yaml.safe_load((ROOT / cfg['mp_config']).read_text(encoding='utf-8'))
    planner = json.loads((ROOT / cfg['neutral_planner_settings']).read_text())['planner']
    if reference['model']['update_interval'] != 1024 or mp['model']['t_min'] != 10:
        raise ValueError('native comparator configuration drift')
    q_reference = json.loads((ROOT / 'experiments/h29-movement-competitive-ddqn/intended_movement_smoke_settings_v1.json').read_text())
    if cfg['learner'] != q_reference['learner']:
        raise ValueError('Q smoke optimizer settings changed')
    flags = dict(reference['world'])
    flags.update(seed=cfg['seed'], only_signal_control=True, disable_route_guidance=True,
                 disable_reroute=True, disable_dynamic_assignment=True, disable_emv_injection=True,
                 disable_emv_preemption=True, strict_signal_transition=True,
                 strict_yellow_duration_seconds=cfg['yellow_seconds'], safety_diagnostics_enabled=True,
                 behavior_data={'enabled': False}, behavior_state={'enabled': False},
                 behavior_reward={'enabled': False}, emv_preemption='none')
    runs = []
    for arm in cfg['arms']:
        name = f"h29d_{arm}_s{cfg['seed']}"
        directory = output / name
        if directory.exists():
            raise RuntimeError(f'partial output needs local audit: {directory}')
        directory.mkdir(parents=True)
        xml = ET.Element('configuration')
        inputs = ET.SubElement(xml, 'input')
        ET.SubElement(inputs, 'net-file', value=str(ROOT / cfg['network_file']))
        ET.SubElement(inputs, 'route-files', value=str(ROOT / cfg['route_file']))
        ET.SubElement(ET.SubElement(xml, 'time'), 'step-length', value=str(cfg['step_seconds']))
        ET.SubElement(ET.SubElement(xml, 'random_number'), 'seed', value=str(cfg['seed']))
        ET.SubElement(ET.SubElement(xml, 'processing'), 'scale', value='1.0')
        ET.ElementTree(xml).write(directory / 'runtime.sumocfg', encoding='utf-8', xml_declaration=True)
        sim = json.loads((ROOT / cfg['reference_sim']).read_text())
        sim.update(name=name, seed=cfg['seed'], interval=cfg['step_seconds'], scale=1.0,
                   demand_scale=1.0, dir=str(ROOT / 'data'), combined_file=str(directory / 'runtime.sumocfg'))
        save(directory / 'sim.json', sim)
        save(directory / 'world_flags.json', flags)
        native = mp if arm == 'maxpressure' else reference
        save(directory / 'native_settings.json', {'model': native['model'], 'trainer': native['trainer'],
                                                  'planner': planner})
        runs.append({'run_name': name, 'arm': arm, 'seed': cfg['seed'],
                     'output_dir': str(directory.relative_to(ROOT)),
                     'log_path': str((directory / 'run.log').relative_to(ROOT))})
        save(directory / 'status.json', {'status': 'PENDING', 'pid': None})
    for field in ('run_name', 'output_dir', 'log_path'):
        if len({r[field] for r in runs}) != 5:
            raise ValueError(f'duplicate {field}')
    policies = [ROOT / p for p in ['utils/traffic/h29_baseline_adapters.py',
        'utils/traffic/h29_common_interval.py', 'utils/traffic/movement_competition_features.py',
        'utils/traffic/movement_competition_learner.py', 'utils/traffic/movement_competition_q.py',
        'utils/traffic/network_predictive_control_recovery1.py', 'agent/ppo.py', 'agent/maxpressure.py']]
    guard = source_guard([Path(__file__), *policies])
    if not guard['passed']:
        raise RuntimeError(f'forbidden policy mutation: {guard}')
    sources = [SETTINGS, PROTOCOL, Path(__file__), *policies,
        ROOT / 'scripts/run_h29_movement_competition_smoke.py',
        ROOT / 'scripts/audit_h29_matched_harness.py', ROOT / 'utils/traffic/phase_pressure.py',
        ROOT / 'world/world_sumo.py', ROOT / 'generator/custom_reward.py',
        ROOT / 'generator/lane_vehicle.py', ROOT / 'generator/intersection_phase.py',
        ROOT / 'agent/rl_agent.py', ROOT / 'trainer/tsc_trainer.py', ROOT / 'environment.py',
        ROOT / cfg['network_file'], ROOT / cfg['route_file'], ROOT / cfg['reference_config'],
        ROOT / cfg['reference_sim'], ROOT / cfg['mp_config'], ROOT / cfg['neutral_planner_settings']]
    sources += list((ROOT / 'tests').glob('test_h29*.py'))
    for run in runs:
        sources += [ROOT / run['output_dir'] / f for f in
                    ('runtime.sumocfg', 'sim.json', 'world_flags.json', 'native_settings.json')]
    libraries = [Path(inspect.getfile(pfrl.agents.DoubleDQN)), Path(inspect.getfile(pfrl.agents.DQN))]
    registration = {'registered_utc': stamp(), 'settings': cfg, 'runs': runs, 'source_guard': guard,
                    'hashes': {str(p.relative_to(ROOT)): digest(p) for p in sources},
                    'library_hashes': {str(p): digest(p) for p in libraries},
                    'screen_authorized': False, 'formal_authorized': False}
    save(output / 'registration.json', registration)
    return registration


def tick_record(world: Any, generators: list[Any]) -> dict[str, Any]:
    import numpy as np
    lanes = {}
    for inter in world.intersections:
        for road in inter.in_roads:
            for lane in inter.road_lane_mapping[road]:
                if lane not in lanes:
                    speeds = [float(world.eng.vehicle.getSpeed(v)) for v in world.eng.lane.getLastStepVehicleIDs(lane)]
                    lanes[lane] = {'speeds': speeds, 'limit': float(world.eng.lane.getMaxSpeed(lane)),
                                   'halting': int(world.eng.lane.getLastStepHaltingNumber(lane))}
    q = world.get_info('lane_waiting_count')
    n = world.get_info('lane_count')
    metrics, raw_reward = {}, []
    for inter, generator in zip(world.intersections, generators):
        roads = [inter.road_lane_mapping[r] for r in inter.in_roads]
        metrics[inter.id] = {'roads': roads, 'queue': sum(lanes[l]['halting'] for road in roads for l in road),
            'delay': float(np.mean([np.mean([1 - np.mean(lanes[l]['speeds']) / lanes[l]['limit']
                                            if lanes[l]['speeds'] else 0 for l in road]) for road in roads]))}
        raw_reward.append({'incoming_detector_queue': [[q[l] for l in road] for road in roads],
            'incoming_counts': [n[l] for road in roads for l in road],
            'outgoing_counts': [n[l] for r in inter.out_roads for l in inter.road_lane_mapping[r]],
            'actual_reward': float(generator.generate()[0])})
    return {'time': float(world.eng.simulation.getTime()), 'lanes': lanes, 'nodes': metrics,
            'reward_raw': raw_reward, 'queue': float(np.mean([v['queue'] for v in metrics.values()])),
            'delay': float(np.mean([v['delay'] for v in metrics.values()])),
            'departed': list(world.eng.simulation.getDepartedIDList()),
            'arrived': list(world.eng.simulation.getArrivedIDList())}


def child(registration: dict[str, Any], name: str) -> None:
    import numpy as np
    import torch
    from common.registry import Registry
    from generator.custom_reward import CustomRewardGenerator
    from utils.traffic.h29_common_interval import NativeIntervalRewards
    from utils.traffic.h29_baseline_adapters import NativePPOAdapter, NativeMaxPressureAdapter, NeutralNetworkAdapter
    from utils.traffic.movement_competition_features import runtime_layout_audit, snapshot_node
    from utils.traffic.movement_competition_learner import batch_movements, build_learner
    from utils.traffic.movement_competition_q import build_movement_layout
    from world.world_sumo import World
    assert_hashes(registration)
    cfg = registration['settings']
    spec = next(r for r in registration['runs'] if r['run_name'] == name)
    directory = ROOT / spec['output_dir']
    random.seed(spec['seed']); np.random.seed(spec['seed']); torch.manual_seed(spec['seed'])
    torch.set_num_threads(1)
    flags = json.loads((directory / 'world_flags.json').read_text())
    native = json.loads((directory / 'native_settings.json').read_text())
    Registry.mapping['world_mapping']['yaml_setting'] = SimpleNamespace(param=flags)
    Registry.mapping['logger_mapping']['path'] = SimpleNamespace(path=str(directory))
    world = World(str(directory / 'sim.json'), interface='libsumo')
    is_q = spec['arm'] in ('apc_ddqn', 'bh_apc_ddqn')
    is_ppo = spec['arm'] == 'ppo'
    is_learned = is_q or is_ppo
    if is_q:
        learner = build_learner(spec['arm'] == 'bh_apc_ddqn', cfg['learner'])
        adapter = None
    elif is_ppo:
        adapter = NativePPOAdapter(world, native['model'], native['trainer'])
    elif spec['arm'] == 'maxpressure':
        adapter = NativeMaxPressureAdapter(world, native['model'], native['trainer'])
    else:
        adapter = NeutralNetworkAdapter(world, native['planner'])
    def whash() -> str:
        return weight_hash(learner.model) if is_q else adapter.weight_hash() if is_ppo else 'STATELESS'
    def updates() -> int:
        return learner.optim_t if is_q else adapter.update_rounds if is_ppo else 0
    initial_behavior = learner.model.core.movement_encoder[0].weight[:, 10:].detach().clone() if is_q else None
    result: dict[str, Any] = {'run_name': name, 'arm': spec['arm'], 'initial_weight_hash': whash(),
        'parameter_count': sum(p.numel() for p in learner.model.parameters()) if is_q else
        sum(p.numel() for a in adapter.agents for m in (a.actor, a.critic) for p in m.parameters()) if is_ppo else 0,
        'phase_errors': 0, 'collisions': 0, 'teleports': 0, 'route_mismatches': 0, 'type_mismatches': 0,
        'boundaries': {'only_signal_control': world.only_signal_control, 'disable_guidance': world.disable_route_guidance,
                       'emv_disabled': not world.ev_enable, 'preemption_disabled': world.emv_preemption is None,
                       'behavior_reward_disabled': not world.is_behavior_reward_enabled(),
                       'disable_reroute': flags['disable_reroute'], 'disable_dynamic_assignment': flags['disable_dynamic_assignment']}}
    static = {v.attrib['id']: (v.find('route').attrib['edges'].split(), v.attrib.get('type'))
              for v in ET.parse(ROOT / cfg['route_file']).getroot().findall('vehicle')}
    modes = [('train', cfg['train_seconds']), ('test', cfg['test_seconds'])] if is_learned else [('test', cfg['test_seconds'])]
    with (directory / 'observations.jsonl').open('x', encoding='utf-8') as decisions, \
            (directory / 'ticks.jsonl').open('x', encoding='utf-8') as ticks:
        try:
            for mode, seconds in modes:
                world.reset()
                world.subscribe(['lane_count', 'lane_waiting_count', 'lane_delay', 'pressure'])
                world._update_infos()
                layouts = [build_movement_layout(inter) for inter in world.intersections]
                mapping = [runtime_layout_audit(inter, layout) for inter, layout in zip(world.intersections, layouts)]
                if len(mapping) != 16 or not all(m['passed'] for m in mapping):
                    raise ValueError('native mapping failed')
                save(directory / f'mapping_{mode}.json', mapping)
                if is_q:
                    learner.training = mode == 'train'
                else:
                    adapter.reset(mode == 'train')
                generators = [CustomRewardGenerator(world, inter, 'scheme_a') for inter in world.intersections]
                start_weight, start_update = whash(), updates()
                metric_rows = []
                count = int(seconds / (cfg['step_seconds'] * cfg['action_ticks']))
                for decision in range(count):
                    raw, obs = zip(*(snapshot_node(world.eng, inter, layout, cfg['style_types'])
                                     for inter, layout in zip(world.intersections, layouts)))
                    if is_q:
                        q = learner.model(batch_movements(obs, torch.device('cpu'), lambda v: v)).q_values.detach().numpy()
                        actions = [int(a) for a in learner.batch_act(obs)]
                        context = {'q': q.tolist()}
                        if mode == 'train' and decision < 2:
                            save(directory / f'initial_snapshot_{decision}.json', {'raw': raw, 'q': q.tolist(), 'weight_hash': whash()})
                    else:
                        actions, context = adapter.act()
                    if len(actions) != 16 or any(a not in inter.phases for a, inter in zip(actions, world.intersections)):
                        result['phase_errors'] += 1
                        raise ValueError('illegal native phase')
                    accumulator = NativeIntervalRewards(16, cfg['action_ticks'])
                    for tick in range(cfg['action_ticks']):
                        states = {inter.id: world.eng.trafficlight.getRedYellowGreenState(inter.id) for inter in world.intersections}
                        world.step(actions)
                        row = tick_record(world, generators)
                        rewards = [r['actual_reward'] for r in row['reward_raw']]
                        if is_ppo:
                            native_rewards = [float(np.asarray(a.get_reward()).reshape(-1)[0]) for a in adapter.agents]
                            if not np.allclose(rewards, native_rewards, atol=0, rtol=0):
                                raise ValueError('PPO tick reward mismatch')
                            row['native_ppo_reward'] = native_rewards
                        accumulator.add(rewards)
                        row.update(mode=mode, decision=decision, interval_tick=tick, states_before=states)
                        guards = {}
                        for v in world.eng.vehicle.getIDList():
                            edges, type_id = list(world.eng.vehicle.getRoute(v)), world.eng.vehicle.getTypeID(v)
                            guards[v] = {'edges': edges, 'type': type_id}
                            expected = static.get(v)
                            result['route_mismatches'] += int(expected is None or edges != expected[0])
                            result['type_mismatches'] += int(expected is None or type_id != expected[1])
                        row['route_type_guards'] = guards
                        row['collisions'] = list(world.eng.simulation.getCollidingVehiclesIDList())
                        row['teleports'] = list(world.eng.simulation.getStartingTeleportIDList())
                        result['collisions'] += len(row['collisions']); result['teleports'] += len(row['teleports'])
                        ticks.write(json.dumps(row, allow_nan=False) + '\n')
                        metric_rows.append(row)
                    reward = accumulator.mean()
                    if is_q:
                        nxt = [snapshot_node(world.eng, inter, layout, cfg['style_types'])[1] for inter, layout in zip(world.intersections, layouts)]
                        learner.batch_observe(nxt, reward, [False] * 16, [decision == count - 1] * 16)
                    else:
                        if is_ppo:
                            adapter.observe(reward)
                    transition = {'mode': mode, 'decision': decision, 'raw': raw, 'actions': actions,
                                  'context': context, 'interval_mean_reward': reward.tolist(), 'optimizer_steps': updates(),
                                  'ppo_buffer_sizes': [len(a.buffer) for a in adapter.agents] if is_ppo else None,
                                  'ppo_last_stored_rewards': [a.buffer.r[-1] for a in adapter.agents] if is_ppo and mode == 'train' else None}
                    decisions.write(json.dumps(transition, allow_nan=False) + '\n')
                    print(f'[{stamp()}] {name} {mode} decision={decision+1} sim={row["time"]} updates={updates()}', flush=True)
                result[mode] = {'ticks': len(metric_rows), 'decisions': count, 'updates': updates() - start_update,
                    'weights_start': start_weight, 'weights_end': whash(),
                    'queue': float(np.mean([r['queue'] for r in metric_rows])),
                    'delay': float(np.mean([r['delay'] for r in metric_rows])),
                    'throughput': len(world.vehicles),
                    'travel_time': float(np.mean(list(world.vehicles.values()))) if world.vehicles else None}
            if is_q:
                result.update(transitions=learner.t, replay_size=len(learner.replay_buffer), optimizer_steps=learner.optim_t,
                    behavior_columns_changed=not torch.equal(initial_behavior, learner.model.core.movement_encoder[0].weight[:, 10:]),
                    loss=list(learner.loss_record))
                learner.save(str(directory / 'checkpoint'))
            elif is_ppo:
                result.update(decisions=adapter.decisions, optimizer_steps=adapter.update_rounds,
                              buffers=[len(a.buffer) for a in adapter.agents], loss=adapter.losses,
                              update_interval=[a.update_interval for a in adapter.agents])
                for agent in adapter.agents:
                    agent.save_model(0)
            else:
                result.update(optimizer_steps=0)
            if not all(math.isfinite(float(v)) for v in result.get('loss', [])):
                raise ValueError('nonfinite training loss')
            assert_hashes(registration)
            save(directory / 'runtime.json', result)
        finally:
            world.eng.close()


def execute(spec: dict[str, Any], registration: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    directory = ROOT / spec['output_dir']
    with (directory / 'claim.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = json.loads((directory / 'status.json').read_text())
        if status['status'] == 'COMPLETED':
            return json.loads((directory / 'execution.json').read_text())
        if status['status'] != 'PENDING':
            raise RuntimeError('failed/stale run requires local versioned audit')
        started = time.monotonic()
        try:
            assert_hashes(registration)
            with (ROOT / spec['log_path']).open('x', encoding='utf-8') as handle:
                process = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), '--child', spec['run_name']],
                    stdout=handle, stderr=subprocess.STDOUT,
                    env=dict(os.environ, SUMO_HOME='/usr/share/sumo', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
                save(directory / 'status.json', {'status': 'RUNNING', 'pid': process.pid, 'start_time': stamp()})
                try:
                    code = process.wait(timeout=registration['settings']['wall_timeout_seconds'])
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
                    raise
            log = (ROOT / spec['log_path']).read_text(errors='replace')
            harmful = bool(re.search(r'Traceback \(most recent|TypeError:|\bKilled\b|CUDA.*out of memory', log))
            passed = code == 0 and not harmful and (directory / 'runtime.json').exists()
            record = {'passed': passed, 'run_name': spec['run_name'], 'exit_code': code,
                      'harmful_log': harmful, 'wall_seconds': time.monotonic() - started}
        except Exception as error:
            record = {'passed': False, 'run_name': spec['run_name'], 'error': repr(error),
                      'wall_seconds': time.monotonic() - started}
        save(directory / 'execution.json', record)
        save(directory / 'status.json', {'status': 'COMPLETED' if record['passed'] else 'FAILED',
                                        'pid': None, 'end_time': stamp(), 'execution': record})
        return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--child')
    parser.add_argument('--max-parallel', type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = json.loads(SETTINGS.read_text())
    output = ROOT / cfg['output_root']
    if args.child:
        child(json.loads((output / 'registration.json').read_text()), args.child)
        return
    if not 1 <= args.max_parallel <= cfg['max_parallel']:
        parser.error('frozen maximum2workers')
    import fcntl
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = json.loads((output / 'registration.json').read_text()) if args.resume else prepare()
        assert_hashes(reg)
        if args.prepare:
            print(json.dumps({'prepared': len(reg['runs']), 'registered_utc': reg['registered_utc']}))
            return
        if not args.all:
            parser.error('choose --prepare or --all')
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            futures = [pool.submit(execute, r, reg) for r in reg['runs']]
            for f in futures:
                print(json.dumps(f.result()), flush=True)
        audit = output / 'independent_audit.json'
        if audit.exists():
            assert_hashes(reg)
            if not json.loads(audit.read_text())['passed']:
                raise RuntimeError('preserved failed audit, no automatic retry')
            print('COMPLETED audit already exists; skipped without overwrite')
        else:
            subprocess.run([sys.executable, 'scripts/audit_h29_matched_harness.py'], check=True)


if __name__ == '__main__':
    main()
