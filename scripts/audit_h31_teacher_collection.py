"""Streaming independent reconstruction of fresh H31B3 teacher records."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp
from scripts.audit_h31_current_feature_probe import rebuild_features, rebuild_tick

SETTINGS = ROOT / 'experiments/h31-reference-constrained-variational/settings_teacher_collection_v1.json'


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument('--seed', type=int, required=True); args = parser.parse_args()
    cfg = json.loads(SETTINGS.read_text()); seed = args.seed
    if seed not in cfg['seeds']: raise ValueError('seed not registered')
    base = ROOT / cfg['output_root']; out = base / f's{seed}'; receipt = out / 'runtime_receipts'
    reg = json.loads((base / 'registration.json').read_text())
    counts: Counter = Counter(); failures = []
    def check(name: str, condition: object, context: object = None) -> None:
        counts['PASS' if condition else 'FAIL'] += 1
        if not condition: failures.append({'check': name, 'context': context})
    for p, h in reg['hashes'].items(): check('input_hash', digest(ROOT / p) == h, p)
    for p, h in {**reg['runtime_hashes'], **reg['library_hashes']}.items(): check('runtime_library_hash', digest(Path(p)) == h, p)
    sync = json.loads((out / 'sync_manifest.json').read_text())
    for p, h in sync['hashes'].items(): check('output_hash', digest(ROOT / p) == h, p)
    check('protected', all(reg['protected_checks'].values()))
    prep = json.loads((base / 'preparation.json').read_text()); check('fixture_accounting', prep['status'] == 'READY' and prep['fixture_count'] == cfg['fixture_count'])
    result_path = receipt / 'result.json'; complete = result_path.exists()
    result = json.loads((result_path if complete else receipt / 'partial_result.json').read_text())
    check('complete_raw', complete); check('seed', result['seed'] == seed)
    ids = result['node_ids']; check('sixteen_unique_nodes', len(ids) == len(set(ids)) == 16)
    decisions = int(cfg['seconds'] / 10); expected_ticks = decisions * 20
    signals = np.zeros((decisions, 16, 3)); tick_count = 0; interval_tick_counts = np.zeros(decisions, int)
    obs = [json.loads(line) for line in (receipt / 'observations.jsonl').read_text().splitlines()]
    static = {v.attrib['id']: (v.find('route').attrib['edges'].split(), v.attrib.get('type'))
              for v in ET.parse(receipt / 'inputs/traffic.rou.xml').getroot().findall('vehicle')}
    static_hash = {v: (hashlib.sha256('\x1f'.join(edges).encode()).hexdigest(), t) for v, (edges, t) in static.items()}
    initial = {}
    for line in (receipt / 'route_initial_receipts.jsonl').read_text().splitlines():
        item = json.loads(line); v = item['vehicle']
        check('unique_initial_route', v not in initial, v)
        check('initial_route_type', v in static and (item['edges'], item['type']) == static[v], v)
        initial[v] = item
    previous = {}; yellow_ticks = {}; clock_errors = 0; route_errors = collisions = teleports = 0
    metric_error = feature_error = 0.; negative = 0; last_guards = set(); arrival_times = {}; departed = {}
    network_sums = np.zeros(2)
    with (receipt / 'ticks.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line); index = tick_count; tick_count += 1
            check('tick_clock', abs(row['time'] - (index + 1) * .5) <= 1e-9, index)
            check('interval_index', row['decision'] == index // 20 and row['interval_tick'] == index % 20, index)
            check('all_native_nodes', set(row['nodes']) == set(ids), index)
            q, d, r = rebuild_tick(row)
            metric_error = max(metric_error, abs(q - row['queue']), abs(d - row['delay']))
            network_sums += [q, d]
            native = []
            for node in ids:
                roads = row['nodes'][node]['roads']
                node_q = sum(sum(speed < .1 for speed in row['lanes'][lane]['speeds']) for road in roads for lane in road)
                node_d = sum(sum((1 - sum(row['lanes'][l]['speeds']) / len(row['lanes'][l]['speeds']) / row['lanes'][l]['limit'])
                                if row['lanes'][l]['speeds'] else 0 for l in road) / len(road) for road in roads) / len(roads)
                native.append((node_q, node_d)); negative += node_d < 0
                metric_error = max(metric_error, abs(node_q - row['nodes'][node]['queue']), abs(node_d - row['nodes'][node]['delay']))
            if index // 20 < decisions:
                signals[index // 20] += np.column_stack((r, np.array(native))) / 20
                interval_tick_counts[index // 20] += 1
            for a, b in zip(r, row['reward_raw']): metric_error = max(metric_error, abs(a - b['actual_reward']))
            for lane, item in row['lanes'].items(): check('lane_halting', item['halting'] == sum(v < .1 for v in item['speeds']), [index, lane])
            for v, guard in row['route_type_guards'].items():
                error = v not in static_hash or (guard['route_sha256'], guard['type']) != static_hash[v]
                route_errors += error; check('route_type', not error and v in initial, [index, v])
                check('first_seen_clock', initial.get(v, {}).get('first_observed_tick', index + 1) <= index, [index, v])
            last_guards = set(row['route_type_guards'])
            collisions += len(row['collisions']); teleports += len(row['teleports'])
            for v in row['departed']:
                check('departure_unique', v not in departed, v); departed[v] = row['time']
            for v in row['arrived']:
                check('arrival_unique', v not in arrival_times and v in departed, v)
                arrival_times[v] = row['time']
            for node, state in row['phases_after'].items():
                is_yellow = 'y' in state['state'].lower()
                check('yellow_flag', is_yellow == (state['target'] is not None), [index, node])
                if is_yellow: yellow_ticks[node] = yellow_ticks.get(node, 0) + 1
                elif yellow_ticks.get(node, 0): check('yellow_duration', yellow_ticks.pop(node) * .5 >= 3 - 1e-9, [index, node])
                if complete and not is_yellow: check('native_phase_state', state['state'] == result['native_phase_states'][node][state['green']], [index, node])
                if node in previous:
                    old = previous[node]
                    clock_errors += abs(state['age'] - old['age'] - .5) > 1e-9 if old['state'] == state['state'] else abs(state['age'] - .5) > 1e-9
                    clock_errors += old['state'] != state['state'] and old['target'] is None and state['target'] is None and old['green'] != state['green']
                previous[node] = state
    check('tick_budget', tick_count == result['actual_ticks'] == expected_ticks)
    check('interval_budget', len(obs) == result['complete_intervals'] == decisions)
    check('complete_intervals', np.all(interval_tick_counts == 20))
    action_counts = {node: [0] * 4 for node in ids}; nonempty_counts = {node: [0] * 4 for node in ids}
    intent = mass = exclusions = 0; ranges = []
    for decision, row in enumerate(obs):
        check('decision_index', row['decision'] == decision)
        check('native_actions', len(row['actions']) == 16 and all(isinstance(a, int) and 0 <= a < 4 for a in row['actions']))
        check('terminal_registered_horizon', row['terminal'] == (decision == decisions - 1))
        check('no_online_learning', row['learning_updates'] == 0)
        metric_error = max(metric_error, float(np.max(abs(signals[decision] - row['interval_signals']))))
        for index, node in enumerate(ids):
            action = row['actions'][index]; action_counts[node][action] += 1
            nonempty_counts[node][action] += row['raw'][index]['common'][action][1] > 0
        for endpoint, nodes in (('start', row['raw']), ('next', row['next_raw'])):
            check('endpoint_node_order', [raw['intersection_id'] for raw in nodes] == ids, [decision, endpoint])
            for raw in nodes:
                node = raw['intersection_id']; expected_time = (decision + (endpoint == 'next')) * 10
                check('feature_clock', abs(raw['time'] - expected_time) <= 1e-9, [decision, endpoint, node])
                x, b, valid = rebuild_features(raw, cfg['storage_vehicle_metres'])
                feature_error = max(feature_error, float(np.max(abs(x - raw['common']))), float(np.max(abs(b - raw['style']))))
                check('label_mask', np.array_equal(valid, raw['label_available']), [decision, endpoint, node])
                ranges.append(x)
                union = {tuple(pair) for p in raw['phases'] for pair in p['links']}
                for phase in raw['phases']:
                    actual = {tuple(raw['controlled_links'][i][0][:2]) for i, state in enumerate(phase['state'])
                              if state in ('G', 's') and i < len(raw['controlled_links']) and raw['controlled_links'][i]}
                    check('phase_link_mask', actual == {tuple(pair) for pair in phase['links']}, [decision, endpoint, node])
                exclusions += len(raw['excluded'])
                ins = {pair[0] for pair in union}
                check('vehicle_accounting', len(raw['vehicles']) + len(raw['excluded']) == sum(len(raw['lanes'][p]['speeds']) for p in ins))
                for v in raw['vehicles']:
                    weights = [a['weight'] for a in v['assignment']]
                    check('assignment', bool(weights) and abs(sum(weights) - 1) <= 1e-10 and all(w > 0 for w in weights)
                          and all(tuple(a['pair']) in union for a in v['assignment']), [decision, endpoint, node, v['vehicle']])
                    check('style_source', v['style'] == cfg['style_types'].get(v['type_id']) and v['label_source'] == 'PRIVILEGED_CONTROLLED_INPUT')
                    lane = raw['lanes'][v['lane']]
                    feature_error = max(feature_error, abs(v['speed_ratio'] - v['speed'] / lane['limit']),
                        abs(v['distance_ratio'] - max(0, lane['length'] - v['position']) / lane['length']))
                    if v['attribution'] == 'current_first_tls_intent':
                        first = v['first_tls']; pair = raw['controlled_links'][int(first[1])][0][:2]
                        check('firstTLS_intent', first[0] == node and len(v['assignment']) == 1 and v['assignment'][0]['pair'] == pair)
                        intent += 1
                    mass += 1
        if decision and row['raw'] != obs[decision - 1]['next_raw']:
            check('endpoint_continuity', False, decision)
        else: check('endpoint_continuity', True)
    check('feature_error', feature_error <= cfg['feature_tolerance'])
    check('metric_error', metric_error <= cfg['metric_tolerance'])
    check('intent_coverage', mass > 0 and intent / mass >= cfg['intent_coverage_minimum'])
    check('phase_clock', clock_errors == 0)
    check('zero_safety_route_type', route_errors == collisions == teleports == 0)
    check('reported_safety', (route_errors, collisions, teleports) == (result['route_type_errors'], result['colliding_vehicle_ids'], result['teleport_start_ids']))
    check('signal_only_boundary', bool(result.get('boundaries')) and all(result['boundaries'].values()))
    check('no_online_optimizer', result['learning_updates'] == 0)
    if complete:
        durations = {v: arrival_times[v] - departed[v] for v in arrival_times}
        check('completed_count', len(durations) == result['completed_trips'])
        check('completed_ids', set(durations) == set(result['completed_travel_times']))
        check('completed_durations', all(abs(d - result['completed_travel_times'][v]) <= 1e-9 for v, d in durations.items()))
        check('unfinished_ids', last_guards == set(result['unfinished_vehicle_ids']))
        check('native_completed_only_TT', not durations or abs(np.mean(list(durations.values())) - result['travel_time_completed_only']) <= 1e-9)
    summary = {'status': 'TEACHER_RAW_ENGINEERING_PASS' if not failures else 'ENGINEERING_FAIL', 'seed': seed,
        'checks_passed': counts['PASS'], 'checks_failed': counts['FAIL'], 'failures': failures,
        'actual_ticks': tick_count, 'intervals': len(obs), 'node_ids': ids,
        'intent_coverage': intent / mass if mass else None, 'included_mass': mass, 'exclusions': exclusions,
        'feature_max_error': feature_error, 'metric_max_error': metric_error,
        'action_counts': action_counts, 'nonempty_action_counts': nonempty_counts,
        'negative_tick_node_delays': int(negative), 'queue': float(network_sums[0] / tick_count) if tick_count else None,
        'delay': float(network_sums[1] / tick_count) if tick_count else None,
        'collisions': collisions, 'teleports': teleports, 'route_type_errors': route_errors,
        'remaining_yellow_segments': yellow_ticks, 'current_feature_min': np.min(np.stack(ranges), axis=(0, 1)).tolist() if ranges else None,
        'current_feature_max': np.max(np.stack(ranges), axis=(0, 1)).tolist() if ranges else None,
        'unobserved_action_support_validated': False, 'student_safety_verified': False, 'control_gain_verified': False,
        'finished_utc': stamp()}
    save_new(out / 'independent_audit.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('failures', 'action_counts', 'nonempty_action_counts')}, sort_keys=True))
    if failures: raise SystemExit(1)


if __name__ == '__main__': main()
