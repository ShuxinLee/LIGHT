"""H29D independent raw audit; no collector, adapter or reward reducer calls."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs/behavior_signal_summary/dbh_h29/matched_baseline_harness_v1'


def rebuilt_features(node: dict[str, Any]) -> tuple[float, float, float, float]:
    error, mass, exact, known = 0.0, 0.0, 0.0, 0.0
    vehicle_mass: dict[str, float] = {}
    for i, movement in enumerate(node['movements']):
        records = movement['records']
        total = sum(r['weight'] for r in records)
        mass += total
        for r in records:
            vehicle_mass[r['vehicle']] = vehicle_mass.get(r['vehicle'], 0) + r['weight']
            exact += r['weight'] * (r['attribution'] == 'current_tls_intent')
            known += r['weight'] * (r['style'] in (0, 1, 2))
        def mean(field: str, data: list[dict[str, Any]]) -> float:
            entries = [(r['weight'], r[field]) for r in data if r[field] is not None]
            return sum(w*v for w, v in entries)/sum(w for w, _ in entries) if entries else 0.0
        pooled = [mean('speed_ratio', records), max(-1, min(1, mean('accel', records)/3)),
                  min(1, max(0, mean('gap', records)/50))]
        x = [min(10, sum(r['weight'] for r in records if r['speed'] < .1)/20),
             min(10, movement['receiving']['stopped']/20), min(10, total/20),
             min(10, movement['receiving']['count']/20),
             min(10, sum(r['weight'] for r in records if r['speed'] >= .1 and r['distance'] <= 10*r['speed'])/20),
             *pooled, float(movement['served']), min(1, movement['phase_age']/60)]
        b = [0.0]*15
        n = sum(r['weight'] for r in records if r['style'] in (0, 1, 2))
        for style in range(3):
            group = [r for r in records if r['style'] == style]
            if group:
                b[style] = sum(r['weight'] for r in group)/n
                b[3+style] = mean('speed_ratio', group) - pooled[0]
                b[6+style] = max(-1, min(1, mean('accel', group)/3)) - pooled[1]
                if any(r['gap'] is not None for r in group):
                    b[9+style] = min(1, max(0, mean('gap', group)/50)) - pooled[2]
                b[12+style] = 1
        error = max(error, max(abs(a-v) for a, v in zip(x, node['traffic'][i])),
                    max(abs(a-v) for a, v in zip(b, node['behavior'][i])))
    mass_error = max([abs(v-1) for v in vehicle_mass.values()] +
                     [abs(mass-node['seen']+len(node['excluded']))])
    return error, mass_error, exact, known


def main() -> None:
    reg = json.loads((OUTPUT / 'registration.json').read_text())
    cfg = reg['settings']
    checks: dict[str, bool] = {}
    counts: dict[str, Any] = {}
    for path, expected in {**reg['hashes'], **reg['library_hashes']}.items():
        checks['hash:' + path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    checks['source_guard'] = reg['source_guard']['passed']
    test_log = (OUTPUT / 'software_test.log').read_text()
    checks['software_tests'] = 'OK' in test_log and not re.search(r'^FAILED', test_log, re.M)
    static = {v.attrib['id']: (v.find('route').attrib['edges'].split(), v.attrib.get('type'))
              for v in ET.parse(ROOT / cfg['route_file']).getroot().findall('vehicle')}
    lane_edges = {lane.attrib['id']: edge.attrib['id']
                  for edge in ET.parse(ROOT / cfg['network_file']).getroot().findall('edge') for lane in edge.findall('lane')}
    q_initials = []
    complete = 0
    for spec in reg['runs']:
        path = ROOT / spec['output_dir']
        prefix = spec['run_name'] + ':'
        status = json.loads((path / 'status.json').read_text())
        checks[prefix+'completed'] = status['status'] == 'COMPLETED'
        if not (path / 'runtime.json').exists():
            checks[prefix+'runtime_available'] = False
            continue
        complete += 1
        runtime = json.loads((path / 'runtime.json').read_text())
        log = (path / 'run.log').read_text(errors='replace')
        checks[prefix+'harmful_log_absent'] = not bool(re.search(r'Traceback \(most recent|TypeError:|\bKilled\b|CUDA.*out of memory', log))
        checks[prefix+'signal_boundaries'] = all(runtime['boundaries'].values())
        learned = spec['arm'] in ('ppo', 'apc_ddqn', 'bh_apc_ddqn')
        is_q = spec['arm'] in ('apc_ddqn', 'bh_apc_ddqn')
        modes = ['train', 'test'] if learned else ['test']
        mapping = {}
        for mode in modes:
            nodes = json.loads((path / f'mapping_{mode}.json').read_text())
            valid = len(nodes) == 16
            for node in nodes:
                rebuilt = []
                for state in node['green_states']:
                    pairs = {tuple(node['controlled_links'][i][0][:2]) for i, signal in enumerate(state)
                             if signal in ('G', 's') and node['controlled_links'][i]}
                    rebuilt.append([tuple(p) in pairs for p in node['movements']])
                valid &= len(rebuilt) == 4 and rebuilt == node['phase_mask'] and all(any(r) for r in rebuilt)
                mapping[node['intersection_id']] = node
            checks[prefix+mode+'_native_mapping'] = valid
        intervals: dict[tuple[str, int], list[list[float]]] = {}
        native_counts: dict[tuple[str, int], dict[str, float]] = {}
        mode_metrics: dict[str, list[tuple[float, float]]] = {m: [] for m in modes}
        starts: dict[str, dict[str, float]] = {m: {} for m in modes}
        durations: dict[str, dict[str, float]] = {m: {} for m in modes}
        previous: dict[tuple[str, str], str] = {}
        yellow: dict[tuple[str, str], float] = {}
        safety_errors, route_errors, type_errors = 0, 0, 0
        reward_error, metric_error = 0.0, 0.0
        for line in (path / 'ticks.jsonl').open():
            row = json.loads(line)
            mode, decision = row['mode'], row['decision']
            if abs(row['time'] - (len(mode_metrics[mode])+1)*.5) > 1e-8:
                safety_errors += 1
            if row['interval_tick'] != len(mode_metrics[mode]) % 20:
                safety_errors += 1
            safety_errors += len(row['collisions']) + len(row['teleports'])
            for v, guard in row['route_type_guards'].items():
                expected = static.get(v)
                route_errors += int(expected is None or guard['edges'] != expected[0])
                type_errors += int(expected is None or guard['type'] != expected[1])
            for v in row['departed']:
                starts[mode][v] = row['time']
            for v in row['arrived']:
                if v not in starts[mode]:
                    safety_errors += 1
                else:
                    durations[mode][v] = row['time'] - starts[mode][v]
            queues, delays = [], []
            for node, data in row['nodes'].items():
                queue = 0
                road_delays = []
                for road in data['roads']:
                    lane_delays = []
                    for lane in road:
                        value = row['lanes'][lane]
                        nstop = sum(v < .1 for v in value['speeds'])
                        safety_errors += int(nstop != value['halting'])
                        queue += nstop
                        speed = sum(value['speeds']) / len(value['speeds']) if value['speeds'] else value['limit']
                        lane_delays.append(1-speed/value['limit'])
                    road_delays.append(sum(lane_delays)/len(lane_delays))
                delay = sum(road_delays)/len(road_delays)
                metric_error = max(metric_error, abs(queue-data['queue']), abs(delay-data['delay']))
                queues.append(queue); delays.append(delay)
                key = (mode, node)
                state = row['states_before'][node]
                old = previous.get(key, state)
                if 'y' in state and 'y' not in old:
                    yellow[key] = row['time']-.5
                if 'y' not in state and 'y' in old:
                    safety_errors += int(abs(row['time']-.5-yellow.pop(key)-3) > 1e-8)
                if state != old and 'y' not in state and 'y' not in old:
                    safety_errors += 1
                previous[key] = state
            q, d = sum(queues)/16, sum(delays)/16
            metric_error = max(metric_error, abs(q-row['queue']), abs(d-row['delay']))
            mode_metrics[mode].append((q, d))
            tick_rewards = []
            for data in row['reward_raw']:
                means = [sum(r)/len(r) for r in data['incoming_detector_queue']]
                pressure = sum(data['incoming_counts'])-sum(data['outgoing_counts'])
                denominator = len(data['incoming_counts'])+len(data['outgoing_counts'])
                expected = float(np.float32(max(-200, min(200, -sum(means)/len(means)-abs(pressure)/max(1, denominator)))))
                reward_error = max(reward_error, abs(expected-data['actual_reward']))
                tick_rewards.append(expected)
            if spec['arm'] == 'ppo':
                reward_error = max(reward_error, max(abs(a-b) for a, b in zip(tick_rewards, row['native_ppo_reward'])))
            intervals.setdefault((mode, decision), []).append(tick_rewards)
            if row['interval_tick'] == 19:
                native_counts[mode, decision+1] = {lane: float(n) for data, node in zip(row['reward_raw'], row['nodes'].values())
                    for lane, n in zip([l for road in node['roads'] for l in road], data['incoming_counts'])}
        rows = [json.loads(line) for line in (path / 'observations.jsonl').open()]
        checks[prefix+'decision_count'] = len(rows) == 30*len(modes)
        feature_error, mass_error = 0.0, 0.0
        assigned, exact, known, action_errors, intent_errors = 0.0, 0.0, 0.0, 0, 0
        interval_error, ppo_store_error = 0.0, 0.0
        for row in rows:
            mode, decision = row['mode'], row['decision']
            tick_values = intervals[mode, decision]
            if len(tick_values) != 20:
                safety_errors += 1
            mean = [sum(t[i] for t in tick_values)/20 for i in range(16)]
            interval_error = max(interval_error, max(abs(a-b) for a,b in zip(mean,row['interval_mean_reward'])))
            action_errors += int(len(row['actions']) != 16 or any(a not in (0,1,2,3) for a in row['actions']))
            checks[prefix+f'clock:{mode}:{decision}'] = all(abs(n['time']-decision*10) < 1e-8 for n in row['raw'])
            for node in row['raw']:
                e, m, ex, kn = rebuilt_features(node)
                feature_error = max(feature_error, e); mass_error = max(mass_error, m)
                exact += ex; known += kn
                for i, movement in enumerate(node['movements']):
                    assigned += sum(r['weight'] for r in movement['records'])
                    for r in movement['records']:
                        if r['attribution'] == 'current_tls_intent':
                            pair = r['observed_next_tls_pair']
                            intent_errors += int(r['first_tls_id'] != node['intersection_id'] or
                                pair != mapping[node['intersection_id']]['movements'][i] or
                                lane_edges[pair[0]] != lane_edges[r['lane']] or lane_edges[r['lane']] != r['incoming_edge'])
            if spec['arm'] == 'ppo':
                if mode == 'train':
                    ppo_store_error = max(ppo_store_error, max(abs(a-b) for a,b in zip(mean,row['ppo_last_stored_rewards'])))
                    if row['ppo_buffer_sizes'] != [decision+1]*16:
                        action_errors += 1
                elif row['ppo_buffer_sizes'] != [30]*16:
                    action_errors += 1
                context = row['context']
                for i, p in enumerate(context['probabilities']):
                    probs = p[0]
                    action_errors += int(abs(sum(probs)-1) > 1e-5 or any(v < 0 for v in probs))
                    if mode == 'test':
                        action_errors += int(row['actions'][i] != int(np.argmax(probs)))
                if context['warmup_random'] != (mode == 'train' and decision == 0):
                    action_errors += 1
            if spec['arm'] == 'maxpressure':
                context = row['context']
                for i, node in enumerate(mapping.values()):
                    values = context['native_lane_count']
                    pressure = [sum(values[a]-values[b] for use,(a,b) in zip(mask,node['movements']) if use)
                                for mask in node['phase_mask']]
                    expected_action = context['phase'][i] if context['phase_age'][i] < 10 else int(np.argmax(pressure))
                    action_errors += int(row['actions'][i] != expected_action)
            if spec['arm'] == 'neutral_nmpc':
                context = row['context']
                action_errors += int(any(v != 2.6 for v in context['headway']) or any(v != .9 for v in context['startup']))
                action_errors += int(context['sensing']['perfect_synthetic_style_access'] or context['sensing']['future_departure_or_trajectory_access'])
        checks[prefix+'features_rebuilt'] = feature_error < 1e-5
        checks[prefix+'feature_mass'] = mass_error < 1e-7
        checks[prefix+'intent_identity'] = intent_errors == 0
        checks[prefix+'intent_availability'] = assigned > 0 and exact/assigned >= .95
        checks[prefix+'known_label_availability'] = assigned > 0 and known/assigned >= .9
        checks[prefix+'per_tick_reward'] = reward_error < 1e-6
        checks[prefix+'temporal_mean'] = interval_error < 1e-6
        checks[prefix+'ppo_buffer_reward'] = ppo_store_error < 1e-6
        checks[prefix+'actions_and_baseline_semantics'] = action_errors == 0
        checks[prefix+'raw_safety_clock'] = safety_errors == 0
        checks[prefix+'route_type_unchanged'] = route_errors == 0 and type_errors == 0
        for mode in modes:
            values = mode_metrics[mode]
            checks[prefix+mode+'_budget'] = len(values) == 600 and runtime[mode]['ticks'] == 600
            for j, field in enumerate(('queue','delay')):
                metric_error = max(metric_error, abs(sum(v[j] for v in values)/len(values)-runtime[mode][field]))
            arrival_values = list(durations[mode].values())
            checks[prefix+mode+'_arrived_metrics'] = (len(arrival_values) == runtime[mode]['throughput'] and
                (runtime[mode]['travel_time'] is None if not arrival_values else
                 abs(sum(arrival_values)/len(arrival_values)-runtime[mode]['travel_time']) < 1e-7))
        checks[prefix+'metric_arithmetic'] = metric_error < 1e-7
        checks[prefix+'evaluation_weights_frozen'] = runtime['test']['updates'] == 0 and runtime['test']['weights_start'] == runtime['test']['weights_end']
        if is_q:
            checks[prefix+'real_updates'] = (runtime['optimizer_steps'] == 27 and runtime['transitions'] == 480 and
                runtime['replay_size'] == 480 and runtime['train']['updates'] == 27 and runtime['train']['weights_start'] != runtime['train']['weights_end'])
            checks[prefix+'capacity_and_behavior_gradient'] = runtime['parameter_count'] == 2222 and runtime['behavior_columns_changed'] == (spec['arm'] == 'bh_apc_ddqn')
            checks[prefix+'finite_loss'] = len(runtime['loss']) == 27 and all(math.isfinite(float(v)) for v in runtime['loss'])
            q_initials.append([json.loads((path / f'initial_snapshot_{i}.json').read_text()) for i in range(2)])
        elif spec['arm'] == 'ppo':
            checks[prefix+'unweakened_native_rollout'] = runtime['update_interval'] == [1024]*16 and runtime['buffers'] == [30]*16
            checks[prefix+'native_smoke_no_fake_updates'] = runtime['optimizer_steps'] == 0 and runtime['train']['weights_start'] == runtime['train']['weights_end']
        else:
            checks[prefix+'stateless_budget'] = 'train' not in runtime and runtime['optimizer_steps'] == 0
        counts[spec['run_name']] = {'feature_max_error':feature_error,'reward_max_error':reward_error,
            'interval_mean_max_error':interval_error,'metric_max_error':metric_error,
            'exact_intent_ratio':exact/assigned if assigned else None,'known_label_ratio':known/assigned if assigned else None,
            'safety_errors':safety_errors,'route_errors':route_errors,'type_errors':type_errors,'action_errors':action_errors}
    checks['five_complete'] = complete == 5
    checks['same_Q_initial_states_tensors_values'] = len(q_initials) == 2 and q_initials[0] == q_initials[1]
    result = {'passed': all(checks.values()),'checks':checks,'counts':counts,'registered_utc':reg['registered_utc'],
              'screen_authorized':False,'formal_authorized':False,'control_benefit_established':False,
              'decision':'PASS_ENGINEERING_TEMPORAL_BASELINE_PREFLIGHT' if all(checks.values()) else 'FAIL_ENGINEERING_PREFLIGHT'}
    target = OUTPUT / 'independent_audit.json'
    with target.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps({'passed':result['passed'],'checks':len(checks),'failures':[k for k,v in checks.items() if not v], 'counts':counts}))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
