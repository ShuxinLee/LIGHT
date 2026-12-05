"""Independent metadata/CSV closure checks; no simulator, policy or prior analyzer."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('queue', 'delay', 'travel_time', 'throughput')
DEFAULT_REVIEW = 'outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1/failure_review_v1'


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def number(value: str | None) -> float | None:
    return None if value in ('', None) else float(value)


def equal(a: float | None, b: float | None) -> bool:
    return a is b if a is None or b is None else math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def improvement(value: float | None, reference: float | None, metric: str) -> float | None:
    if value is None or reference is None or reference <= 0:
        return None
    if metric == 'throughput':
        return 100 * (value / reference - 1)
    return 100 * (1 - value / reference)


def paired_statistics(values: list[float | None]) -> tuple[float | None, float | None]:
    if len(values) != 3 or any(value is None for value in values):
        return None, None
    return statistics.mean(values), statistics.stdev(values)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(review: Path) -> dict[str, Any]:
    begin = time.monotonic()
    batch = review.parent
    registration = load(batch / 'registration.json')
    frozen = load(review / 'registration.json')
    audit = load(batch / 'independent_audit.json')
    partial = load(review / 'partial_raw_audit.json')
    checks: dict[str, bool] = {}
    checks['original_full_batch_still_FAIL'] = not audit['passed']
    failed_name = 'h29e_bh_apc_ddqn_train1823_test1923'
    expected_failures = {failed_name + ':completed', failed_name + ':runtime_available',
                         'paired_initial_Q:1823', 'all15_complete'}
    checks['only_expected_completeness_failures'] = {
        key for key, passed in audit['checks'].items() if not passed} == expected_failures
    checks['all_completed_records_have_raw_audit'] = len(audit['counts']) == 14
    checks['partial_all_registered_checks_true'] = partial['passed'] and all(partial['checks'].values())
    for name, expected in {**registration['hashes'], **registration['library_hashes']}.items():
        checks['original_hash:' + name] = digest(ROOT / name) == expected
    for name, expected in frozen['sources'].items():
        checks['review_hash:' + name] = digest(ROOT / name) == expected
    checks['registration_hash'] = digest(batch / 'registration.json') == frozen['original_registration_sha256']
    for name, expected in frozen['original_inputs'].items():
        path = ROOT / name
        valid = path.exists() == expected['exists']
        if valid and expected['exists']:
            stat = path.stat()
            valid &= stat.st_size == expected['bytes'] and stat.st_mtime_ns == expected['mtime_ns']
            if 'sha256' in expected:
                valid &= digest(path) == expected['sha256']
        checks['protected_input:' + name] = bool(valid)
    endpoints: dict[tuple[str, int], dict[str, Any] | None] = {}
    statuses = Counter()
    safety: dict[str, list[bool]] = {}
    raw_tick_total = 0
    for spec in registration['runs']:
        name, method, seed = spec['run_name'], spec['arm'], spec['evaluation_seed']
        path = ROOT / spec['output_dir']
        status = load(path / 'status.json')['status']
        statuses[status] += 1
        flags = load(path / 'world_flags.json')
        checks[name + ':signal_flags'] = all(flags[key] for key in (
            'only_signal_control', 'disable_route_guidance', 'disable_reroute', 'disable_dynamic_assignment'))
        checks[name + ':reward_disabled'] = not flags['behavior_reward']['enabled']
        if status == 'FAILED':
            endpoints[method, seed] = None
            checks[name + ':missing_endpoint_retained'] = (name == failed_name and
                not (path / 'runtime.json').exists() and not (path / 'checkpoint').exists())
            continue
        runtime = load(path / 'runtime.json')
        episodes = [json.loads(line) for line in (path / 'episode_metrics.jsonl').read_text().splitlines()]
        checks[name + ':independent_episode_file_equals_runtime'] = episodes == runtime['episodes']
        checks[name + ':runtime_boundaries'] = all(runtime['boundaries'].values())
        expected_episodes = 51 if method in registration['settings']['learned_arms'] else 1
        checks[name + ':budgets'] = len(episodes) == expected_episodes and all(
            episode['ticks'] == 3600 and episode['decisions'] == 180 for episode in episodes)
        tests = [episode for episode in episodes if episode['mode'] == 'test']
        checks[name + ':one_frozen_endpoint'] = len(tests) == 1 and tests[0]['updates'] == 0 and (
            tests[0]['weights_start'] == tests[0]['weights_end'])
        endpoints[method, seed] = tests[0]
        counted = audit['counts'][name]
        tick_total = sum(episode['ticks'] for episode in episodes)
        raw_tick_total += tick_total
        checks[name + ':independent_raw_safety_and_tick_totals'] = (
            tick_total == counted['total_ticks'] and
            sum(e['collisions'] for e in episodes) == counted['collisions'] and
            sum(e['teleports'] for e in episodes) == counted['teleports'])
        safe = counted['collisions'] == counted['teleports'] == counted['safety_errors'] == 0 and all(
            e['route_errors'] == e['type_errors'] == 0 for e in episodes)
        checks[name + ':reported_safety_matches_necessary_rule'] = safe == audit['safety_qualified'][name]
        safety.setdefault(method, []).append(safe)
    checks['all_fifteen_slots_retained'] = statuses == {'COMPLETED': 14, 'FAILED': 1} and len(endpoints) == 15
    methods = registration['settings']['learned_arms'] + registration['settings']['stateless_arms']
    seeds = registration['settings']['evaluation_seeds']
    rows = read_csv(review / 'summary_by_seed_incomplete.csv')
    checks['seed_table_has_exact_unique_slots'] = len(rows) == 15 and len({r['run_name'] for r in rows}) == 15
    for row in rows:
        endpoint = endpoints[row['method'], int(row['test_seed'])]
        checks[row['run_name'] + ':csv_exact_endpoint_or_explicit_missing'] = all(
            equal(number(row[metric]), endpoint[metric] if endpoint else None) for metric in METRICS)
        checks[row['run_name'] + ':csv_safety_counts'] = (
            row['metric_availability'] == ('OBSERVED_AUDITED' if endpoint else 'MISSING_NOT_EVALUATED') and
            (not endpoint or (int(row['test_teleports']) == endpoint['teleports'] and
                             int(row['unfinished_vehicles']) == endpoint['unfinished_vehicles'])))
    summaries = read_csv(review / 'summary_observed_mean_std.csv')
    checks['summary_method_names_unique'] = len(summaries) == 5 and {r['method'] for r in summaries} == set(methods)
    for summary in summaries:
        method = summary['method']
        available = [endpoints[method, seed] for seed in seeds if endpoints[method, seed] is not None]
        checks[method + ':honest_observed_n'] = int(summary['observed_n']) == len(available) and int(summary['planned_n']) == 3
        for metric in METRICS:
            values = [endpoint[metric] for endpoint in available]
            checks[method + ':' + metric + ':observed_mean_std'] = (
                equal(number(summary[metric + '_observed_mean']), statistics.mean(values)) and
                equal(number(summary[metric + '_observed_sample_std']), statistics.stdev(values)))
        safe = len(safety.get(method, [])) == 3 and all(safety[method])
        checks[method + ':all_three_safety'] = (summary['all_three_safety_qualified'] == 'True') == safe
    pairs = read_csv(review / 'paired_observed_differences.csv')
    pair_index = {(r['method'], r['baseline'], int(r['test_seed']), r['metric']): r for r in pairs}
    expected_keys = {(m, b, seed, metric) for m, b in itertools.permutations(methods, 2)
                     for seed in seeds for metric in METRICS}
    checks['all_240_unique_paired_slots_retained'] = len(pairs) == 240 and set(pair_index) == expected_keys
    for key in sorted(expected_keys):
        m, b, seed, metric = key
        method, reference = endpoints[m, seed], endpoints[b, seed]
        valid = method is not None and reference is not None
        expected = improvement(method[metric], reference[metric], metric) if valid else None
        difference = method[metric] - reference[metric] if valid else None
        pair = pair_index[key]
        checks['pair:' + str(key)] = (equal(number(pair['improvement_pct']), expected) and
            equal(number(pair['raw_difference']), difference) and
            pair['availability'] == ('OBSERVED_AUDITED' if valid else 'MISSING_PAIR_NOT_IMPUTED'))
    pair_means = read_csv(review / 'paired_complete_mean_std.csv')
    checks['all_80_comparison_metric_means_retained'] = len(pair_means) == 80 and len({
        (r['method'], r['baseline'], r['metric']) for r in pair_means}) == 80
    rebuilt_pairs = []
    for row in pair_means:
        method, baseline, metric = row['method'], row['baseline'], row['metric']
        values = [number(pair_index[method, baseline, seed, metric]['improvement_pct']) for seed in seeds]
        mean, std = paired_statistics(values)
        checks['paired_mean:' + str((method, baseline, metric))] = (
            equal(number(row['three_seed_paired_mean_pct']), mean) and
            equal(number(row['three_seed_sample_std_pct']), std) and
            int(row['observed_n']) == sum(v is not None for v in values) and
            int(row['positive_observed_seeds']) == sum(v is not None and v > 0 for v in values))
        rebuilt_pairs.append({'method': method, 'baseline': baseline, 'metric': metric,
                              'observed_paired_pct': values, 'three_seed_mean_pct': mean, 'three_seed_sample_std_pct': std})
    failed_path = ROOT / next(spec['output_dir'] for spec in registration['runs'] if spec['run_name'] == failed_name)
    raw_hash = hashlib.sha256()
    decision_counts: Counter[int] = Counter()
    last_update = -1
    with gzip.open(failed_path / 'decisions.jsonl.gz', 'rb') as handle:
        for line in handle:
            raw_hash.update(line)
            row = json.loads(line)
            checks['partial_decision:' + str(sum(decision_counts.values()))] = (
                row['mode'] == 'train' and row['decision'] == decision_counts[row['episode']] and
                row['optimizer_steps'] == max(0, sum(decision_counts.values()) + 1 - 3))
            decision_counts[row['episode']] += 1
            last_update = row['optimizer_steps']
    partial_episodes = partial['episodes']
    checks['partial_decision_hash_and_counts_recounted'] = (
        raw_hash.hexdigest() == partial['raw_hashes']['decisions_uncompressed_sha256'] and
        sum(decision_counts.values()) == partial['total_decisions'] and
        last_update == partial['last_observed_optimizer_steps'] and
        [decision_counts[r['episode']] for r in partial_episodes] == [r['decisions'] for r in partial_episodes])
    checks['partial_tick_and_safety_totals_rebuilt_from_episode_audit'] = (
        sum(r['ticks'] for r in partial_episodes) == partial['total_ticks'] == 20 * partial['total_decisions'] and
        sum(r['collisions'] for r in partial_episodes) == partial['collisions'] and
        sum(r['teleports'] for r in partial_episodes) == partial['teleports'])
    partial_summaries = [json.loads(line) for line in (failed_path / 'episode_metrics.jsonl').read_text().splitlines()]
    checks['37_complete_episodes_plus_one_10s_decision_not_50ep'] = (
        len(partial_summaries) == partial['saved_episode_summaries'] == 37 and
        len(partial_episodes) == 38 and partial_episodes[-1]['ticks'] == 20 and
        sum(r['full_episode_raw'] for r in partial_episodes) == 37)
    for summary in partial_summaries:
        raw = partial_episodes[summary['episode']]
        checks['failed_saved_summary:' + str(summary['episode'])] = all(
            equal(summary[metric], raw[metric]) for metric in METRICS) and (
            summary['ticks'] == raw['ticks'] and summary['teleports'] == raw['teleports'])
    safe_external = [method for method in ('ppo', 'maxpressure', 'neutral_nmpc')
                     if len(safety.get(method, [])) == 3 and all(safety[method])]
    checks['necessary_candidate_failure_independently_confirmed'] = (
        not all(safety['apc_ddqn']) and not all(safety['bh_apc_ddqn']) and partial['teleports'] > 0)
    checks['only_safe_external_in_this_screen'] = safe_external == ['neutral_nmpc']
    checks['BH_has_no_three_seed_statistics'] = all(
        row['three_seed_mean_pct'] is None for row in rebuilt_pairs
        if 'bh_apc_ddqn' in (row['method'], row['baseline']))
    inputs = ['registration.json', 'partial_raw_audit.json', 'review_decision.json',
              'summary_by_seed_incomplete.csv', 'summary_observed_mean_std.csv',
              'paired_observed_differences.csv', 'paired_complete_mean_std.csv', 'completion.json']
    return {'passed': all(checks.values()), 'checks': checks, 'checks_count': len(checks),
            'failures': [key for key, passed in checks.items() if not passed],
            'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': time.monotonic() - begin,
            'checker_sha256': digest(Path(__file__)),
            'evidence_hashes': {name: digest(review / name) for name in inputs},
            'original_audit_sha256': digest(batch / 'independent_audit.json'),
            'completed_raw_ticks_audited': raw_tick_total, 'failed_partial_raw_ticks_audited': partial['total_ticks'],
            'total_raw_ticks_audited': raw_tick_total + partial['total_ticks'],
            'original_streaming_checks_passed': sum(audit['checks'].values()),
            'original_streaming_checks_failed_for_incompleteness': len(expected_failures),
            'partial_streaming_checks_passed': sum(partial['checks'].values()),
            'only_safety_qualified_external_here': safe_external, 'paired_calculations': rebuilt_pairs,
            'complete_engineering_screen': False, 'three_seed_behavior_control_gain_established': False,
            'final_dual10_established': False, 'confirmation_or_formal_authorized': False,
            'scope': 'secondary_metadata_CSV_hash_and_partial_decision_review; large_tick_streams_rebuilt_once_by_preserved_independent_audits'}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--review', default=DEFAULT_REVIEW)
    args = parser.parse_args()
    path = ROOT / args.review
    result = verify(path)
    with (path / 'closure_verification_v1.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ('checks', 'paired_calculations', 'evidence_hashes')}, indent=2))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
