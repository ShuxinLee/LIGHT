"""Read-only independent H30B tick/feature/cache/replay reconstruction."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def metric_reconstruction(row: dict[str, Any]) -> tuple[float, float, list[float], float]:
    q, d, error = [], [], 0.
    for node in row['nodes'].values():
        queues, road_delays = [], []
        for road in node['roads']:
            delay_lanes = []
            for lane in road:
                data = row['lanes'][lane]
                count = sum(v < .1 for v in data['speeds'])
                error = max(error, abs(count - data['halting']))
                queues.append(count)
                speed = mean(data['speeds']) if data['speeds'] else data['limit']
                delay_lanes.append(1 - speed / data['limit'])
            road_delays.append(mean(delay_lanes))
        q.append(sum(queues)); d.append(mean(road_delays))
        error = max(error, abs(q[-1] - node['queue']), abs(d[-1] - node['delay']))
    rewards = []
    for raw in row['reward_raw']:
        queue = mean([mean(road) for road in raw['incoming_detector_queue']])
        pressure = sum(raw['incoming_counts']) - sum(raw['outgoing_counts'])
        denominator = max(1, len(raw['incoming_counts']) + len(raw['outgoing_counts']))
        rewards.append(float(np.float32(max(-200., min(200., -queue - abs(pressure) / denominator)))))
        error = max(error, abs(rewards[-1] - raw['actual_reward']))
    error = max(error, abs(mean(q) - row['queue']), abs(mean(d) - row['delay']))
    return mean(q), mean(d), rewards, error


def rebuild_features(raw: dict[str, Any], reference: list[int], candidate: list[int]) -> tuple[list[float], list[float], bool]:
    nodes, lanes, cars = raw['nodes'], raw['lanes'], raw['vehicles']
    selected = [i for i in range(len(nodes)) if reference[i] != candidate[i]]
    cap = sum(lanes[l]['capacity'] for n in nodes for road in n['roads'] for l in road)
    queue = mean([sum(lanes[l]['stopped'] for road in n['roads'] for l in road) for n in nodes])
    delay = mean([mean([mean([lanes[l]['delay'] for l in road]) for road in n['roads']]) for n in nodes])
    affected = set()
    pressure = 0.
    effective = []
    for i, n in enumerate(nodes):
        old, new = n['phases'][reference[i]], n['phases'][candidate[i]]
        pressure += (sum(lanes[l]['count'] for l in new['incoming']) - sum(lanes[l]['count'] for l in new['outgoing']) -
                     sum(lanes[l]['count'] for l in old['incoming']) + sum(lanes[l]['count'] for l in old['outgoing']))
        if i in selected:
            affected.update(old['outgoing']); affected.update(new['outgoing'])
        pending = n['pending_target']
        lost = (max(0., n['yellow'] - n['pending_elapsed']) if candidate[i] == pending else 10.) if pending is not None else (
            0. if candidate[i] == n['current_green'] else n['yellow'])
        effective.append(max(0., 10. - lost) / 10.)
    def serves(v: dict[str, Any], actions: list[int]) -> int:
        return int(v['movement'] is not None and v['movement'] in nodes[v['node']]['phases'][actions[v['node']]]['links'])
    waiting = [v for v in cars if v['speed'] < .1]
    moving = [v for v in cars if v['speed'] >= .1 and v['distance'] <= 10. * v['speed']]
    nwait, nmove, total = max(1, len(waiting)), max(1, len(moving)), max(1, len(cars))
    new_wait = sum(serves(v, candidate) for v in waiting)
    old_wait = sum(serves(v, reference) for v in waiting)
    x = [queue / max(1, cap), delay, -mean(raw['rewards']) / 200., len(selected) / len(nodes), mean(effective),
        len(moving) / total, sum(serves(v, candidate) for v in moving) / nmove,
        mean([lanes[l]['count'] / lanes[l]['capacity'] for l in affected]) if affected else 0.,
        min([max(0., min(1., 1 - lanes[l]['count'] / lanes[l]['capacity'])) for l in affected], default=1.),
        pressure / total, new_wait / nwait, (new_wait - old_wait) / nwait]
    available = all(v['style'] in (0, 1, 2) and v['movement'] is not None for v in cars)
    z = []
    for group in (moving, waiting):
        for style in range(3):
            z.append(sum(serves(v, candidate) - serves(v, reference) for v in group if v['style'] == style) / total if available else 0.)
    return x, z, available


def difference(left: Any, right: Any, eps: float, path: str = '$') -> str | None:
    if type(left) != type(right):
        return path + ':type'
    if isinstance(left, dict):
        if set(left) != set(right):
            return path + ':keys'
        for key in sorted(left):
            error = difference(left[key], right[key], eps, path + '.' + key)
            if error:
                return error
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return path + ':length'
        for i in range(len(left)):
            error = difference(left[i], right[i], eps, f'{path}[{i}]')
            if error:
                return error
        return None
    if isinstance(left, float):
        exact = path.endswith('.time') or 'elapsed' in path or 'phase_time' in path
        tol = 0. if exact else eps
        return None if math.isfinite(left) and math.isfinite(right) and abs(left - right) <= tol else path + ':numeric'
    return None if left == right else path + ':value'


def audit(output: Path) -> dict[str, Any]:
    reg = json.loads((output / 'registration.json').read_text())
    cfg, copy = reg['settings'], output / 'runtime_copy'
    checks: dict[str, bool] = {}
    failures: list[dict[str, Any]] = []
    def check(key: str, value: bool) -> None:
        checks[key] = bool(value)
    for path, expected in reg['hashes'].items():
        check('source_hash:' + path, digest(ROOT / path) == expected)
    for path, expected in reg['library_hashes'].items():
        check('library_hash:' + path, digest(Path(path)) == expected)
    for key in ('protected_registration', 'h30a_registration'):
        previous = json.loads((ROOT / cfg[key]).read_text())
        for path, expected in {**previous['hashes'], **previous.get('library_hashes', {})}.items():
            check('protected_hash:' + path, digest(ROOT / path) == expected)
    sync_manifest = json.loads((output / 'output_sync_manifest.json').read_text())
    for row in sync_manifest['files']:
        check('output_copy:' + row['path'], digest(copy / row['path']) == row['runtime_sha256'] == row['copy_sha256'])
    for path, expected in reg['runtime_hashes'].items():
        check('runtime_input:' + path, digest(Path(path)) == expected)
    controller = json.loads((copy / 'controller_result.json').read_text())
    check('raw_child_completed', controller['raw_complete'])
    raw_result = json.loads((copy / 'raw_result.json').read_text()) if (copy / 'raw_result.json').exists() else {}
    check('raw_result_exists', bool(raw_result))
    log = (copy / 'run.log').read_text(errors='replace')
    check('harmful_log_absent', not bool(re.search(r'Traceback \(most recent|TypeError:|\bKilled\b|CUDA.*out of memory', log)))
    static = {v.attrib['id']: (v.find('route').attrib['edges'].split(), v.attrib['type'])
              for v in ET.parse(ROOT / cfg['route_file']).getroot().findall('vehicle')}
    # These labels are only independent route/type guards, not predictor features.
    records, queries, receipts = {}, {}, {}
    max_metric_error, max_feature_error = 0., 0.
    if (copy / 'ticks.jsonl.gz').exists():
        with gzip.open(copy / 'ticks.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                key = (row['window'], row['branch'], row['interval_tick'])
                check('unique_tick:' + str(key), key not in records)
                records[key] = row
                q, d, rewards, err = metric_reconstruction(row)
                max_metric_error = max(max_metric_error, err)
                check('clock:' + str(key), row['time'] == row['window'] * 10. + (row['interval_tick'] + 1) * .5 == row['engine']['time'])
                check('safe:' + str(key), not row['engine']['teleport'] and not row['engine']['collision'] and not row['route_type_errors'])
                check('route_type:' + str(key), all((v['route'], v['type']) == static.get(i) for i, v in row['engine']['vehicles'].items()))
                for node, signal in row['signals_before'].items():
                    target, elapsed = signal['_strict_transition_target'], signal['_strict_transition_elapsed']
                    phase = signal['_strict_green_action']
                    check(f'native_phase:{key}:{node}', 0 <= phase < 4 and (target is None or 0 <= target < 4))
                    if target is not None and elapsed < 3.:
                        check(f'yellow_not_short:{key}:{node}', 'y' in signal['state'])
                row['rebuilt'] = {'queue': q, 'delay': d, 'rewards': rewards}
    if (copy / 'features.jsonl.gz').exists():
        with gzip.open(copy / 'features.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                key = row['window'], row['branch']
                check('unique_query:' + str(key), key not in queries)
                queries[key] = row
                check('same_reference:' + str(key), row['reference'] == row['recomputed_reference'])
                check('causal_no_future:' + str(key), row['raw']['future_data_access'] is False)
                for alt in row['alternatives_features_only']:
                    x, z, available = rebuild_features(row['raw'], row['reference'], alt['candidate'])
                    got = alt['features']
                    max_feature_error = max(max_feature_error, max(abs(a-b) for a,b in zip(x+z, got['traffic']+got['behavior'])))
                    check('style_scope:' + str(key) + ':' + str(alt['cardinality']), available == got['labels_available'] and not got['support_verified'])
                    check('cardinality:' + str(key) + ':' + str(alt['cardinality']), sum(a != b for a,b in zip(row['reference'], alt['candidate'])) == alt['cardinality'])
    if (copy / 'intervals.jsonl').exists():
        for line in (copy / 'intervals.jsonl').read_text().splitlines():
            row = json.loads(line)
            receipts[row['window'], row['branch']] = row
    for window in range(30):
        for branch in ('source', 'replay_a', 'replay_b'):
            key = window, branch
            interval = [records[(window, branch, i)]['rebuilt'] for i in range(20) if (window, branch, i) in records]
            check('complete_interval:' + str(key), len(interval) == 20 and key in queries and key in receipts)
            if len(interval) == 20 and key in receipts:
                got = receipts[key]
                reward_mean = [mean([r['rewards'][node] for r in interval]) for node in range(16)]
                check('reward_20tick:' + str(key), max(abs(a-b) for a,b in zip(reward_mean, got['node_reward_20tick_mean'])) <= cfg['algebra_tolerance'])
                check('metric_20tick:' + str(key), abs(mean([r['queue'] for r in interval])-got['queue_20tick_mean']) <= cfg['algebra_tolerance'] and abs(mean([r['delay'] for r in interval])-got['delay_20tick_mean']) <= cfg['algebra_tolerance'])
                previous, yellow_start = {}, {}
                for tick in range(20):
                    raw_tick = records[window, branch, tick]
                    before_time = raw_tick['time'] - .5
                    for node, signal in raw_tick['signals_before'].items():
                        state = signal['state']
                        old = previous.get(node, state)
                        if 'y' in state and node not in yellow_start:
                            yellow_start[node] = before_time - (signal['_strict_transition_elapsed'] if tick == 0 else 0.)
                        if 'y' not in state and 'y' in old:
                            check(f'yellow_duration:{key}:{tick}:{node}', abs(before_time - yellow_start.pop(node) - 3.) <= 1e-9)
                        if state != old and 'y' not in state and 'y' not in old:
                            check(f'no_direct_green_jump:{key}:{tick}:{node}', False)
                        previous[node] = state
        for left, right in (('source', 'replay_a'), ('source', 'replay_b'), ('replay_a', 'replay_b')):
            if (window, left) in queries and (window, right) in queries:
                a, b = queries[window, left], queries[window, right]
                error = difference(a['raw'], b['raw'], cfg['algebra_tolerance'])
                check(f'query_replay:{window}:{left}:{right}', error is None)
                if error:
                    failures.append({'window': window, 'pair': [left, right], 'scope': 'pre_action_features', 'mismatch': error})
            for tick in range(20):
                ka, kb = (window, left, tick), (window, right, tick)
                if ka not in records or kb not in records:
                    continue
                a, b = records[ka], records[kb]
                for field in ('engine', 'rebuilt', 'actions', 'python_rng_hash', 'numpy_rng_hash', 'cache_hash'):
                    error = difference(a[field], b[field], cfg['algebra_tolerance'])
                    name = f'replay:{window}:{tick}:{left}:{right}:{field}'
                    check(name, error is None)
                    if error:
                        failures.append({'window': window, 'tick': tick, 'pair': [left, right], 'scope': field, 'mismatch': error})
                cache_bytes = json.dumps(a['caches'], sort_keys=True, allow_nan=False).encode()
                check('cache_hash_rebuilt:' + str(ka), hashlib.sha256(cache_bytes).hexdigest() == a['cache_hash'])
    check('metric_arithmetic', max_metric_error <= cfg['algebra_tolerance'])
    check('feature_arithmetic', max_feature_error <= cfg['algebra_tolerance'])
    check('complete_tick_budget', len(records) == 1800 == raw_result.get('simulation_ticks'))
    check('complete_query_budget', len(queries) == 90)
    check('all_snapshot_rng_present', len(list((copy / 'snapshots').glob('source_*.xml'))) == 30 and
          all('rngState' in path.read_text() for path in (copy / 'snapshots').glob('source_*.xml')))
    result = {'stage': cfg['stage'], 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'ENGINEERING_PASS' if all(checks.values()) else ('ENGINEERING_INCOMPLETE' if not raw_result else 'REPLAY_INFEASIBLE_UNDER_REGISTERED_MECHANISM'),
        'checks_passed': sum(checks.values()), 'checks_failed': sum(not v for v in checks.values()),
        'checks': checks, 'replay_mismatch_count': len(failures), 'mismatches': failures,
        'actual_simulated_ticks': len(records), 'complete_intervals': len(receipts),
        'maximum_metric_reconstruction_error': max_metric_error,
        'maximum_feature_reconstruction_error': max_feature_error,
        'traffic_prediction_gain_verified': False, 'control_gain_verified': False,
        'next_stage_authorized': all(checks.values()), 'source_windows': 30,
        'queue_units': 'mean16_node_sum_stopped_speed_lt_0p1', 'delay_units': 'dimensionless_speed_loss',
        'observed_worst_reference_queue_mean': max((r['queue_20tick_mean'] for k,r in receipts.items() if k[1]=='source'), default=None)}
    with (output / 'independent_audit.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    brief = {k: v for k, v in result.items() if k not in ('checks', 'mismatches')}
    with (output / 'decision.json').open('x') as stream:
        json.dump(brief, stream, indent=2, allow_nan=False)
    text = '# H30B identity replay result\n\n' + json.dumps(brief, indent=2) + '\n\n'
    if failures:
        text += 'First mismatch records (all retained in independent_audit.json):\n\n' + json.dumps(failures[:12], indent=2) + '\n'
    text += '\nNo predictive/control benefit or10percent success established. No replay retry or unpaired substitution is authorized by a failure.\n'
    (output / 'h30b_identity_replay_report.md').write_text(text)
    return brief


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('output outside workspace')
    result = audit(output)
    print(json.dumps(result, sort_keys=True))
    if result['status'] != 'ENGINEERING_PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
