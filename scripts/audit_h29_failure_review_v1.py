"""Read-only H29E incomplete-batch review; never launches a simulator or learner."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_h29_matched_harness import rebuilt_features

BATCH = ROOT / 'outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1'
REVIEW = BATCH / 'failure_review_v1'
PROTOCOL = ROOT / 'experiments/h29-movement-competitive-ddqn/protocol_failure_review_v1.md'
METRICS = ('queue', 'delay', 'travel_time', 'throughput')


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value: Any) -> None:
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(path: Path, include_hash: bool = False) -> dict[str, Any]:
    if not path.exists():
        return {'exists': False}
    stat = path.stat()
    result: dict[str, Any] = {'exists': True, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    if include_hash:
        result['sha256'] = digest(path)
    return result


def gain(method: float | None, baseline: float | None, metric: str) -> float | None:
    if method is None or baseline is None or baseline <= 0:
        return None
    return (method - baseline) / baseline * (100 if metric == 'throughput' else -100)


def complete_mean(values: list[float | None], planned: int = 3) -> float | None:
    if len(values) != planned or any(v is None for v in values):
        return None
    return sum(values) / planned


def classify(full: dict[str, Any], partial: dict[str, Any], failed_name: str) -> dict[str, Any]:
    expected = {failed_name + ':completed', failed_name + ':runtime_available',
                'paired_initial_Q:1823', 'all15_complete'}
    failed_checks = {key for key, passed in full['checks'].items() if not passed}
    unexpected = sorted(failed_checks - expected)
    complete_records_verified = (
        not full['passed'] and failed_checks == expected and len(full['counts']) == 14
    )
    candidate_unsafe = any(
        name.startswith('h29e_bh_apc_ddqn_') and not safe
        for name, safe in full['safety_qualified'].items()
    )
    skeleton_unsafe = any(
        name.startswith('h29e_apc_ddqn_') and not safe
        for name, safe in full['safety_qualified'].items()
    )
    closed = complete_records_verified and partial['passed'] and candidate_unsafe and skeleton_unsafe
    return {
        'decision': 'INCOMPLETE_ENGINEERING_AND_FAILED_NECESSARY_SAFETY_GATE' if closed
                    else 'UNRESOLVED_INCOMPLETE_BATCH_REQUIRES_READ_ONLY_INVESTIGATION',
        'bounded_candidate_closed': closed,
        'full_batch_engineering_passed': False,
        'completed_records_verified': complete_records_verified,
        'partial_records_verified': partial['passed'],
        'unexpected_original_audit_failures': unexpected,
        'candidate_necessary_safety_gate_failed': candidate_unsafe,
        'skeleton_necessary_safety_gate_failed': skeleton_unsafe,
        'three_seed_behavior_performance_gate_evaluable': False,
        'failed_slot': failed_name,
        'confirmation_authorized': False, 'formal_authorized': False,
        'recovery_or_new_simulation_authorized': False,
        'final_dual10_established': False, 'global_optimality_claim': False,
    }


def audit_partial(spec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    path = ROOT / spec['output_dir']
    static = {v.attrib['id']: (v.find('route').attrib['edges'].split(), v.attrib.get('type'))
              for v in ET.parse(ROOT / cfg['route_file']).getroot().findall('vehicle')}
    edges = {lane.attrib['id']: edge.attrib['id']
             for edge in ET.parse(ROOT / cfg['network_file']).getroot().findall('edge')
             for lane in edge.findall('lane')}
    mapping = {node['intersection_id']: node for node in load(path / 'mapping_train.json')}
    checks: dict[str, bool] = {}
    sums: dict[int, dict[str, Any]] = {}
    intervals: dict[tuple[int, int], np.ndarray] = {}
    states: dict[tuple[int, str], str] = {}
    yellow: dict[tuple[int, str], float] = {}
    reward_error = metric_error = target_error = feature_error = mass_error = 0.0
    clock_errors = route_errors = type_errors = phase_errors = halting_errors = 0
    collisions = teleports = action_errors = intent_errors = update_errors = 0
    raw_records = 0
    raw_hashes: dict[str, str] = {}
    with gzip.open(path / 'ticks.jsonl.gz', 'rb') as handle:
        hashed = hashlib.sha256()
        for line in handle:
            hashed.update(line)
            row = json.loads(line)
            if row['mode'] != 'train':
                raise ValueError('failed slot unexpectedly contains evaluation records')
            ep = row['episode']
            v = sums.setdefault(ep, {'ticks': 0, 'queue_sum': 0.0, 'delay_sum': 0.0,
                                     'departures': {}, 'arrivals': {}, 'collisions': 0, 'teleports': 0})
            clock_errors += int(abs(row['time'] - (v['ticks'] + 1) * .5) > 1e-8 or
                                row['interval_tick'] != v['ticks'] % 20 or row['decision'] != v['ticks'] // 20)
            v['ticks'] += 1
            for vehicle, observed in row['route_type_changes'].items():
                original = static.get(vehicle)
                route_errors += int(original is None or observed['edges'] != original[0])
                type_errors += int(original is None or observed['type'] != original[1])
            for vehicle in row['departed']:
                v['departures'][vehicle] = row['time']
            for vehicle in row['arrived']:
                if vehicle not in v['departures']:
                    clock_errors += 1
                else:
                    v['arrivals'][vehicle] = row['time'] - v['departures'][vehicle]
            v['collisions'] += len(row['collisions'])
            v['teleports'] += len(row['teleports'])
            collisions += len(row['collisions'])
            teleports += len(row['teleports'])
            node_queues, node_delays = [], []
            for node, data in row['nodes'].items():
                q, road_delays = 0, []
                for road in data['roads']:
                    lane_delays = []
                    for lane in road:
                        raw = row['lanes'][lane]
                        stopped = sum(speed < .1 for speed in raw['speeds'])
                        halting_errors += int(stopped != raw['halting'])
                        q += stopped
                        lane_delays.append(1 - sum(raw['speeds']) / len(raw['speeds']) / raw['limit']
                                           if raw['speeds'] else 0.0)
                    road_delays.append(sum(lane_delays) / len(lane_delays))
                d = sum(road_delays) / len(road_delays)
                node_queues.append(q)
                node_delays.append(d)
                metric_error = max(metric_error, abs(q - data['queue']), abs(d - data['delay']))
                key = ep, node
                state = row['states_before'][node]
                old = states.get(key, state)
                if 'y' in state and 'y' not in old:
                    yellow[key] = row['time'] - .5
                if 'y' not in state and 'y' in old:
                    phase_errors += int(abs(row['time'] - .5 - yellow.pop(key) - 3) > 1e-8)
                if state != old and 'y' not in state and 'y' not in old:
                    phase_errors += 1
                states[key] = state
            q, d = sum(node_queues) / 16, sum(node_delays) / 16
            metric_error = max(metric_error, abs(q - row['queue']), abs(d - row['delay']))
            v['queue_sum'] += q
            v['delay_sum'] += d
            rewards = []
            for raw in row['reward_raw']:
                means = [sum(road) / len(road) for road in raw['incoming_detector_queue']]
                denominator = len(raw['incoming_counts']) + len(raw['outgoing_counts'])
                value = float(np.float32(max(-200, min(200, -sum(means) / len(means) -
                    abs(sum(raw['incoming_counts']) - sum(raw['outgoing_counts'])) / max(1, denominator)))))
                reward_error = max(reward_error, abs(value - raw['actual_reward']))
                rewards.append(value)
            key = ep, row['decision']
            intervals.setdefault(key, np.zeros(16))[:] += np.asarray(rewards) / 20
        raw_hashes['ticks_uncompressed_sha256'] = hashed.hexdigest()
    decisions: dict[int, int] = Counter()
    last_updates = 0
    with gzip.open(path / 'decisions.jsonl.gz', 'rb') as handle:
        hashed = hashlib.sha256()
        for line in handle:
            hashed.update(line)
            row = json.loads(line)
            if row['mode'] != 'train':
                raise ValueError('partial decision unexpectedly contains evaluation')
            ep = row['episode']
            action_errors += int(row['decision'] != decisions[ep] or len(row['actions']) != 16 or
                                 any(a not in (0, 1, 2, 3) for a in row['actions']))
            decisions[ep] += 1
            mean = intervals.pop((ep, row['decision']))
            target_error = max(target_error, float(np.max(np.abs(mean - row['mean_reward']))),
                               float(np.max(np.abs(mean - row['stored_reward']))))
            last_updates = row['optimizer_steps']
            update_errors += int(last_updates != max(0, sum(decisions.values()) - 3))
            if row['raw'] is not None:
                for node in row['raw']:
                    raw_records += 1
                    error, mass, _, _ = rebuilt_features(node)
                    feature_error, mass_error = max(feature_error, error), max(mass_error, mass)
                    clock_errors += int(abs(node['time'] - row['decision'] * 10) > 1e-8)
                    for index, movement in enumerate(node['movements']):
                        for record in movement['records']:
                            if record['attribution'] == 'current_tls_intent':
                                pair = record['observed_next_tls_pair']
                                intent_errors += int(record['first_tls_id'] != node['intersection_id'] or
                                    pair != mapping[node['intersection_id']]['movements'][index] or
                                    edges[pair[0]] != edges[record['lane']] or
                                    edges[record['lane']] != record['incoming_edge'])
        raw_hashes['decisions_uncompressed_sha256'] = hashed.hexdigest()
    episodes = [json.loads(line) for line in (path / 'episode_metrics.jsonl').read_text().splitlines()]
    rebuilt = []
    for ep, values in sorted(sums.items()):
        ticks = values['ticks']
        arrivals = list(values['arrivals'].values())
        rebuilt.append({'mode': 'train', 'episode': ep, 'ticks': ticks, 'decisions': decisions[ep],
                        'queue': values['queue_sum'] / ticks, 'delay': values['delay_sum'] / ticks,
                        'travel_time': sum(arrivals) / len(arrivals) if arrivals else None,
                        'throughput': len(arrivals), 'collisions': values['collisions'],
                        'teleports': values['teleports'], 'full_episode_raw': ticks == 3600 and decisions[ep] == 180})
    for summary in episodes:
        raw = rebuilt[summary['episode']]
        for metric in METRICS:
            a, b = raw[metric], summary[metric]
            if a is None or b is None:
                if a != b:
                    metric_error = float('inf')
            else:
                metric_error = max(metric_error, abs(a - b))
        checks[f"episode_summary:{summary['episode']}"] = (
            summary['mode'] == 'train' and raw['full_episode_raw'] and
            summary['collisions'] == raw['collisions'] and summary['teleports'] == raw['teleports']
        )
    partner = ROOT / spec['output_dir'].replace('h29e_bh_apc_ddqn_', 'h29e_apc_ddqn_')
    checks['same_initial_Q_and_physical_state'] = all(
        load(path / f'initial_snapshot_{index}.json') == load(partner / f'initial_snapshot_{index}.json')
        for index in range(2)
    )
    flags = load(path / 'world_flags.json')
    checks['signal_only_flags'] = (all(flags[key] for key in
        ('only_signal_control', 'disable_route_guidance', 'disable_reroute', 'disable_dynamic_assignment'))
        and not flags['behavior_reward']['enabled'])
    checks['native_map'] = len(mapping) == 16 and all(node['passed'] for node in mapping.values())
    checks['contiguous_training_records'] = sorted(sums) == list(range(len(sums))) and all(
        (row['full_episode_raw'] or index == len(rebuilt) - 1) and row['ticks'] == 20 * row['decisions']
        for index, row in enumerate(rebuilt)) and not intervals
    checks['summary_prefix_only'] = [e['episode'] for e in episodes] == list(range(len(episodes))) and len(episodes) <= len(sums)
    checks['clock_phase_halting'] = clock_errors == phase_errors == halting_errors == 0
    checks['unchanged_route_type'] = route_errors == type_errors == 0
    checks['reward_and_actual_targets'] = reward_error < 1e-6 and target_error < 1e-6
    checks['metric_arithmetic'] = metric_error < 1e-7
    checks['sampled_causal_features'] = feature_error < 1e-5 and mass_error < 1e-7 and intent_errors == 0
    checks['actions_and_observed_updates'] = action_errors == update_errors == 0
    checks['failed_not_relabelled'] = load(path / 'status.json')['status'] == 'FAILED'
    checks['test_and_final_checkpoint_missing'] = not (path / 'runtime.json').exists() and not (path / 'checkpoint').exists()
    log = (path / 'run.log').read_text(errors='replace')
    checks['documented_status_replace_permission_failure'] = ('PermissionError: [Errno 13]' in log and
                                                              'temporary.replace(path)' in log and 'status.json.tmp' in log)
    return {'passed': all(checks.values()), 'checks': checks, 'run_name': spec['run_name'],
            'raw_training_episodes': len(sums), 'full_raw_episodes': sum(r['full_episode_raw'] for r in rebuilt),
            'saved_episode_summaries': len(episodes), 'total_ticks': sum(v['ticks'] for v in sums.values()),
            'total_decisions': sum(decisions.values()), 'last_observed_optimizer_steps': last_updates,
            'collisions': collisions, 'teleports': teleports, 'reward_error': reward_error,
            'target_error': target_error, 'metric_error': metric_error, 'feature_error': feature_error,
            'sampled_training_node_records': raw_records, 'raw_hashes': raw_hashes, 'episodes': rebuilt,
            'test_metrics': 'MISSING_NOT_EVALUATED', 'runtime_or_replay_checkpoint': 'MISSING_NO_TRUE_CONTINUATION',
            'safety_qualified': collisions == teleports == clock_errors == phase_errors == route_errors == type_errors == 0,
            'partial_does_not_complete_50ep_or_authorize_promotion': True}


def describe(reg: dict[str, Any], full: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for spec in reg['runs']:
        path = ROOT / spec['output_dir']
        runtime = load(path / 'runtime.json') if (path / 'runtime.json').exists() else None
        endpoint = next((e for e in runtime['episodes'] if e['mode'] == 'test'), None) if runtime else None
        rows.append({'run_name': spec['run_name'], 'method': spec['arm'], 'train_seed': spec['train_seed'],
                     'test_seed': spec['evaluation_seed'], 'status': load(path / 'status.json')['status'],
                     'metric_availability': 'OBSERVED_AUDITED' if endpoint else 'MISSING_NOT_EVALUATED',
                     **{metric: endpoint[metric] if endpoint else None for metric in METRICS},
                     'unfinished_vehicles': endpoint['unfinished_vehicles'] if endpoint else None,
                     'test_teleports': endpoint['teleports'] if endpoint else None,
                     'test_collisions': endpoint['collisions'] if endpoint else None,
                     'all_tick_teleports': full['counts'].get(spec['run_name'], {}).get('teleports'),
                     'all_tick_collisions': full['counts'].get(spec['run_name'], {}).get('collisions'),
                     'completed_run_safe': full['safety_qualified'].get(spec['run_name'], False),
                     'output_dir': spec['output_dir']})
    methods = reg['settings']['learned_arms'] + reg['settings']['stateless_arms']
    summary = []
    for method in methods:
        observed = [row for row in rows if row['method'] == method and row['metric_availability'] == 'OBSERVED_AUDITED']
        line: dict[str, Any] = {'method': method, 'planned_n': 3, 'observed_n': len(observed),
                               'summary_scope': 'COMPLETE_THREE_ENDPOINTS' if len(observed) == 3 else 'INCOMPLETE_TWO_ENDPOINTS_NOT_GATE',
                               'all_three_safety_qualified': len(observed) == 3 and all(r['completed_run_safe'] for r in observed)}
        for metric in METRICS:
            values = [row[metric] for row in observed]
            line[metric + '_observed_mean'] = float(np.mean(values)) if values and all(v is not None for v in values) else None
            line[metric + '_observed_sample_std'] = float(np.std(values, ddof=1)) if len(values) > 1 and all(v is not None for v in values) else None
        summary.append(line)
    indexed = {(row['method'], row['test_seed']): row for row in rows}
    differences = []
    for method, baseline in itertools.permutations(methods, 2):
        for seed in reg['settings']['evaluation_seeds']:
            m, b = indexed[method, seed], indexed[baseline, seed]
            available = m['metric_availability'] == b['metric_availability'] == 'OBSERVED_AUDITED'
            for metric in METRICS:
                differences.append({'method': method, 'baseline': baseline, 'test_seed': seed, 'metric': metric,
                    'availability': 'OBSERVED_AUDITED' if available else 'MISSING_PAIR_NOT_IMPUTED',
                    'raw_difference': m[metric] - b[metric] if available and m[metric] is not None and b[metric] is not None else None,
                    'improvement_pct': gain(m[metric], b[metric], metric) if available else None})
    return rows, summary, differences


def run() -> None:
    reg = load(BATCH / 'registration.json')
    checksources = [Path(__file__), PROTOCOL, ROOT / 'tests/test_h29_failure_review.py']
    protected: dict[str, dict[str, Any]] = {}
    for spec in reg['runs']:
        directory = ROOT / spec['output_dir']
        for name in ('status.json', 'runtime.json', 'execution.json', 'run.log', 'episode_metrics.jsonl',
                     'ticks.jsonl.gz', 'decisions.jsonl.gz', 'initial_snapshot_0.json', 'initial_snapshot_1.json'):
            path = directory / name
            protected[str(path.relative_to(ROOT))] = fingerprint(path, not name.endswith('.gz'))
    frozen = {'registered_utc': utc(), 'protocol': str(PROTOCOL.relative_to(ROOT)),
              'sources': {str(p.relative_to(ROOT)): digest(p) for p in checksources},
              'original_registration_sha256': digest(BATCH / 'registration.json'),
              'original_inputs': protected, 'no_new_simulation_or_updates': True}
    write_json(REVIEW / 'registration.json', frozen)
    begin = time.monotonic()
    print('Review frozen. Starting original serial streaming audit.', flush=True)
    if (BATCH / 'independent_audit.json').exists():
        raise FileExistsError('an existing original audit needs a separately versioned review; never overwrite')
    with (REVIEW / 'original_audit_stdout.log').open('x', encoding='utf-8') as out, \
            (REVIEW / 'original_audit_stderr.log').open('x', encoding='utf-8') as err:
        code = subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/audit_h29_bounded_screen.py')],
                              cwd=ROOT, stdout=out, stderr=err, check=False).returncode
    full = load(BATCH / 'independent_audit.json')
    if code != 1 or full['passed']:
        raise RuntimeError('unexpected original audit result for known incomplete batch')
    failed = [spec for spec in reg['runs'] if load(ROOT / spec['output_dir'] / 'status.json')['status'] == 'FAILED']
    if len(failed) != 1 or failed[0]['run_name'] != 'h29e_bh_apc_ddqn_train1823_test1923':
        raise ValueError('failure identity or count changed')
    print('Original audit ended. Reconstructing failed partial raw records.', flush=True)
    partial = audit_partial(failed[0], reg['settings'])
    write_json(REVIEW / 'partial_raw_audit.json', partial)
    unchanged = all(fingerprint(ROOT / name, 'sha256' in initial) == initial for name, initial in protected.items())
    unchanged &= all(digest(ROOT / name) == expected for name, expected in frozen['sources'].items())
    unchanged &= digest(BATCH / 'registration.json') == frozen['original_registration_sha256']
    decision = classify(full, partial, failed[0]['run_name'])
    decision.update(original_inputs_and_review_sources_unchanged=bool(unchanged),
                    original_audit_exit_code=code, original_audit_checks=len(full['checks']),
                    original_audit_failed_checks=[k for k, v in full['checks'].items() if not v],
                    original_completed_audited_runs=len(full['counts']), finished_utc=utc(),
                    review_wall_seconds=time.monotonic() - begin)
    if not unchanged:
        decision['bounded_candidate_closed'] = False
        decision['decision'] = 'UNRESOLVED_INPUT_CHANGED_DURING_READ_ONLY_AUDIT'
    write_json(REVIEW / 'review_decision.json', decision)
    if not decision['bounded_candidate_closed']:
        raise RuntimeError('read-only review needs investigation; no performance summary or promotion')
    rows, summary, differences = describe(reg, full)
    write_csv(REVIEW / 'summary_by_seed_incomplete.csv', rows)
    write_csv(REVIEW / 'summary_observed_mean_std.csv', summary)
    write_csv(REVIEW / 'paired_observed_differences.csv', differences)
    paired_summary = []
    for method, baseline in itertools.permutations(reg['settings']['learned_arms'] + reg['settings']['stateless_arms'], 2):
        for metric in METRICS:
            values = [row['improvement_pct'] for row in differences
                      if (row['method'], row['baseline'], row['metric']) == (method, baseline, metric)]
            mean = complete_mean(values)
            paired_summary.append({'method': method, 'baseline': baseline, 'metric': metric,
                'planned_n': 3, 'observed_n': sum(v is not None for v in values),
                'three_seed_paired_mean_pct': mean,
                'three_seed_sample_std_pct': float(np.std(values, ddof=1)) if mean is not None else None,
                'positive_observed_seeds': sum(v is not None and v > 0 for v in values),
                'scope': 'COMPLETE_DESCRIPTIVE_NOT_PROMOTION' if mean is not None else 'MISSING_PAIR_NO_THREE_SEED_MEAN'})
    write_csv(REVIEW / 'paired_complete_mean_std.csv', paired_summary)
    safe = [row['method'] for row in summary if row['all_three_safety_qualified'] and
            row['method'] in ('ppo', 'maxpressure', 'neutral_nmpc')]
    report = ['# H29E Incomplete Screen and Negative Evidence', '', decision['decision'], '',
        '## Completion and Engineering Failure',
        '14/15 COMPLETED; one FAILED; no missing endpoint is imputed. Full-batch engineering audit: FAIL.',
        f"The original auditor verified completed records with {len(full['checks'])} checks; its four expected completeness failures are retained.",
        'BH train1823/test1923 failed in atomic status-file replacement (PermissionError). The external filesystem/lock cause is unproven.',
        f"Partial raw records: {partial['total_ticks']} ticks, {partial['total_decisions']} decisions, {partial['full_raw_episodes']} complete raw training episodes, {partial['saved_episode_summaries']} saved episode summaries, {partial['last_observed_optimizer_steps']} observed optimizer steps.",
        'No final evaluation/runtime/replay checkpoint exists for this slot. True checkpoint continuation is unavailable.',
        '## Safety and Advancement',
        'Raw training and endpoint teleports disprove the unchanged necessary safety rule for both candidate arms.',
        f"External arms safe across all three complete runs in this screen: {', '.join(safe) if safe else 'NONE'}.",
        'This is not a general claim of the strongest baseline. Unsafe entire arms remain reported, never cleaned by deleting seeds.',
        'The third BH endpoint is missing: no three-seed behavior performance gate or three-seed BH gain mean is computed.',
        'Do not rerun the failed seed merely to finish a candidate already disqualified by safety. No fresh confirmation or formal experiment is authorized.',
        '## Observed Endpoint Metrics',
        'Queue: mean incoming actual stopped vehicles per node (speed<0.1m/s). Delay: dimensionless speed loss, NOT seconds/vehicle.',
        'Travel time: seconds among arrived vehicles only; throughput: arrived vehicles in 1800s; unfinished counts are preserved in the seed table.',
        '| Method | Observed/planned n | Queue mean | Delay mean | Travel time mean | Throughput mean | All three safe |',
        '|---|---:|---:|---:|---:|---:|---|']
    for row in summary:
        values = [row[m + '_observed_mean'] for m in METRICS]
        report.append('| ' + ' | '.join([row['method'], f"{row['observed_n']}/3"] +
            [f'{v:.6f}' if v is not None else 'MISSING' for v in values] + [str(row['all_three_safety_qualified'])]) + ' |')
    report += ['', 'BH n=2 is descriptive observed-only evidence, not a completed registered n=3 analysis. Sample SD is in the CSV.',
        'All 15 slots and all 240 directed seed/metric pair slots are retained, including unavailable pairs.',
        '## Research Decision and Limits',
        'Close the frozen H29E v1 candidate. No dual-10% acceptance or global optimality has been established.',
        'Pause autonomous exploration after independent review because no newly evidenced bounded hypothesis is registered.',
        'Synthetic style labels are privileged controlled inputs; firstTLS intention is not future executed-turn truth.',
        'One network, one behavior scenario, 50ep learning and 1800s censored endpoints do not establish generalization or formal success.',
        'Reward is not ranked; original routes, departure plan, vehicle types, action definitions, reward and 16-node signal-only setting are preserved.',
        'Original audit: ../independent_audit.json. Additional evidence: partial_raw_audit.json, review_decision.json and all incomplete CSVs.',
        'No training, Word or PDF was generated by this review.']
    with (REVIEW / 'negative_evidence_stop_report.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(report) + '\n')
    write_json(REVIEW / 'completion.json', {'review_completed': True, 'decision': decision['decision'],
               'training_screen_complete': False, 'finished_utc': utc(), 'wall_seconds': time.monotonic() - begin})
    print(json.dumps(decision), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true', required=True)
    parser.parse_args()
    import fcntl
    REVIEW.mkdir(parents=True, exist_ok=True)
    with (BATCH.parent / 'h29_failure_review.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REVIEW / 'completion.json').exists():
            print('Existing completed review retained; no rerun.')
            return
        process_lines = subprocess.check_output(['ps', '-eo', 'pid,args'], text=True).splitlines()
        active = [line for line in process_lines if any(script in line for script in
                  ('run_h29_bounded_screen.py', 'audit_h29_bounded_screen.py', 'analyze_h29_bounded_screen.py'))]
        if active:
            raise RuntimeError('original screen/controller/audit still active; monitor only')
        if (REVIEW / 'registration.json').exists():
            raise RuntimeError('incomplete prior review requires evidence and a separate version; not automatically repeated')
        run()


if __name__ == '__main__':
    main()
