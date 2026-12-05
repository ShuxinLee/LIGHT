"""Small read-only independent reconstruction; never reruns original audit/sim."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp

SETTINGS = ROOT / 'experiments/h31-reference-constrained-variational/settings_teacher_collection_v1.json'
PROTOCOL = ROOT / 'experiments/h31-reference-constrained-variational/protocol_teacher_failure_review_v1.md'


def tail_records(path: Path, count: int) -> list[dict]:
    with path.open('rb') as stream:
        stream.seek(0, 2); position = stream.tell(); blocks = b''
        while position and blocks.count(b'\n') <= count:
            size = min(65536, position); position -= size; stream.seek(position)
            blocks = stream.read(size) + blocks
    return [json.loads(line) for line in blocks.splitlines()[-count:]]


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    cfg = json.loads(SETTINGS.read_text()); base = ROOT / cfg['output_root']; out = base / 'failure_review_v1'
    if args.prepare:
        out.mkdir(exist_ok=False)
        sources = [SETTINGS, PROTOCOL, Path(__file__), base / 'registration.json']
        save_new(out / 'registration.json', {'registered_utc': stamp(),
            'hashes': {str(p.relative_to(ROOT)): digest(p) for p in sources},
            'read_only': True, 'original_auditor_rerun_authorized': False, 'simulation_fit_authorized': False})
    review_reg = json.loads((out / 'registration.json').read_text())
    counts = Counter(); failures = []; receipts = []
    def check(name: str, condition: object, context: object = None) -> None:
        counts['PASS' if condition else 'FAIL'] += 1
        if not condition: failures.append({'name': name, 'context': context})
    for p, h in review_reg['hashes'].items(): check('review_hash', digest(ROOT / p) == h, p)
    reg = json.loads((base / 'registration.json').read_text())
    for p, h in reg['hashes'].items(): check('original_hash', digest(ROOT / p) == h, p)
    for p, h in {**reg['runtime_hashes'], **reg['library_hashes']}.items(): check('runtime_library_hash', digest(Path(p)) == h, p)
    protected = 0
    for ref in cfg['protected_registrations']:
        old = json.loads((ROOT / ref).read_text())
        for p, h in {**old['hashes'], **old.get('library_hashes', {})}.items():
            check('old_protected_hash', digest(Path(p) if Path(p).is_absolute() else ROOT / p) == h, [ref, p]); protected += 1
    root = json.loads((base / 'controller_result.json').read_text())
    check('failed_batch_preserved', root['status'] == 'STOPPED_AFTER_FAILURE' and set(root['states'].values()) == {'FAILED'})
    check('no_passive_fit', not (base / 'warmstart_v1').exists() and not (Path(cfg['runtime_root']) / 'warmstart').exists())
    for seed in cfg['seeds']:
        folder = base / f's{seed}'; local = Path(cfg['runtime_root']) / f's{seed}'
        for p, h in json.loads((folder / 'sync_manifest.json').read_text())['hashes'].items():
            check('output_sync_hash', digest(ROOT / p) == h, p)
        raw = folder / 'runtime_receipts'
        partial = json.loads((raw / 'partial_result.json').read_text())
        audit = json.loads((folder / 'independent_audit.json').read_text())
        expected = {'complete_raw', 'tick_budget', 'interval_budget', 'complete_intervals', 'zero_safety_route_type'}
        check('exact_expected_gate_failures', audit['checks_failed'] == len(audit['failures']) == 5 and
              {f['check'] for f in audit['failures']} == expected, seed)
        check('not_falsely_complete', not (raw / 'result.json').exists() and audit['status'] == 'ENGINEERING_FAIL', seed)
        check('no_model_update', partial['learning_updates'] == 0, seed)
        check('stopping_safety_accounting', partial['teleport_start_ids'] == audit['teleports'] == 1 and
              partial['colliding_vehicle_ids'] == audit['collisions'] == 0 and
              partial['route_type_errors'] == audit['route_type_errors'] == 0, seed)
        with (local / 'ticks.jsonl').open() as stream: first = json.loads(stream.readline())
        tail = tail_records(local / 'ticks.jsonl', 41)
        last = tail[-1]; last_obs = tail_records(local / 'observations.jsonl', 1)[0]
        n = partial['actual_ticks']; complete = partial['complete_intervals']; residue = n - complete * 20
        check('partial_budget', 0 < residue < 20 and audit['actual_ticks'] == n and audit['intervals'] == complete, seed)
        check('first_last_clock', first['time'] == .5 and last['time'] == .5 * n and last['decision'] == complete and
              last['interval_tick'] == residue - 1, seed)
        check('observed_stopping_teleport', len(last['teleports']) == 1 and all(not r['teleports'] for r in tail[:-1]), seed)
        check('last_completed_observation', last_obs['decision'] == complete - 1 and not last_obs['terminal'], seed)
        selected = [r for r in tail if r['decision'] == complete - 1]
        check('last_complete_twenty_ticks', len(selected) == 20 and [r['interval_tick'] for r in selected] == list(range(20)), seed)
        intervals = []; errors = []; previous = {}
        for row in tail:
            node_q, node_d = [], []
            for node in partial['node_ids']:
                roads = row['nodes'][node]['roads']
                q = sum(np.count_nonzero(np.asarray(row['lanes'][lane]['speeds']) < .1) for road in roads for lane in road)
                d = np.mean([np.mean([1 - np.mean(row['lanes'][l]['speeds']) / row['lanes'][l]['limit']
                    if row['lanes'][l]['speeds'] else 0 for l in road]) for road in roads])
                node_q.append(q); node_d.append(d)
            rewards = []
            for r in row['reward_raw']:
                q = np.mean([np.mean(road) for road in r['incoming_detector_queue']])
                pressure = abs(np.sum(r['incoming_counts']) - np.sum(r['outgoing_counts']))
                value = -q - pressure / max(1, len(r['incoming_counts']) + len(r['outgoing_counts']))
                rewards.append(float(np.float32(np.clip(value, -200, 200))))
            errors.extend([abs(np.mean(node_q) - row['queue']), abs(np.mean(node_d) - row['delay'])])
            errors.extend(abs(a - b['actual_reward']) for a, b in zip(rewards, row['reward_raw']))
            if row['decision'] == complete - 1: intervals.append(np.column_stack((rewards, node_q, node_d)))
            for node, clock in row['phases_after'].items():
                if node in previous:
                    old = previous[node]; target = old['age'] + .5 if old['state'] == clock['state'] else .5
                    check('tail_native_phase_clock', abs(clock['age'] - target) <= 1e-9, [seed, node])
                previous[node] = clock
        errors.append(float(np.max(abs(np.mean(intervals, axis=0) - last_obs['interval_signals']))))
        check('independent_tail_native_arithmetic', max(errors) <= cfg['metric_tolerance'], seed)
        check('partial_action_accounting', all(sum(v) == complete for v in audit['action_counts'].values()), seed)
        check('raw_feature_error_and_native_arithmetic_passed', audit['feature_max_error'] <= cfg['feature_tolerance'] and
              audit['metric_max_error'] <= cfg['metric_tolerance'] and audit['intent_coverage'] >= cfg['intent_coverage_minimum'], seed)
        receipts.append({'seed': seed, 'actual_ticks': n, 'complete_intervals': complete, 'partial_interval_ticks': residue,
            'first_teleport_time_seconds': last['time'], 'teleported_vehicle_ids': last['teleports'],
            'collisions': 0, 'route_type_errors': 0, 'last_interval_signal_max_error': max(errors),
            'original_checks_passed': audit['checks_passed'], 'original_checks_failed': audit['checks_failed'],
            'reference_wall_seconds': partial['wall_seconds'], 'negative_tick_node_delays': audit['negative_tick_node_delays']})
    report = {'status': 'FAILURE_RECEIPTS_INDEPENDENTLY_CONFIRMED' if not failures else 'INVESTIGATION_REQUIRED',
        'checks_passed': counts['PASS'], 'checks_failed': counts['FAIL'], 'failures': failures, 'seeds': receipts,
        'protected_checks': protected, 'actual_reference_ticks': sum(r['actual_ticks'] for r in receipts),
        'partial_reference_safety_failure': True, 'infrastructure_failure_established': False,
        'full_algorithm_effectiveness_tested': False, 'fitting_or_student_authorized': False,
        'original_full_audits_rerun': False, 'finished_utc': stamp()}
    save_new(out / 'independent_review.json', report)
    print(json.dumps(report, sort_keys=True))
    if failures: raise SystemExit(1)


if __name__ == '__main__': main()
