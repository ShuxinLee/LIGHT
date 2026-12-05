"""Conditional label variation and censor-selection audit, without fitting."""
from pathlib import Path
from collections import Counter, defaultdict
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_discharge/measurement_v1'

def main() -> None:
    reg = json.loads((OUT.parent / 'measurement_v1_registration.json').read_text())
    assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in reg['hashes'].items())
    rows = [json.loads(s) for s in (OUT / 'discharge_cohorts.jsonl').read_text().splitlines()]
    groups = defaultdict(lambda: dict(total=0, eligible=0, deficit=0, counts=Counter(), censors=Counter(), completion_bins=Counter()))
    for r in rows:
        n = len(r['cohort'])
        if n < 2:
            continue
        g = groups[n]
        g['total'] += 1
        g['censors'].update(r['censors'].values())
        if r['eligible_fixed_horizon']:
            g['eligible'] += 1
            g['deficit'] += r['count'] < n
            g['counts'][r['count']] += 1
            if r['count'] == n:
                # Descriptive only: outcome-derived completion time is never an input.
                last = max(interval[1] for interval in r['crossings'].values()) - r['onset']
                g['completion_bins'][str(last)] += 1
    result = dict(per_initial_size=dict(groups),
        total_multi=sum(g['total'] for g in groups.values()),
        eligible_multi=sum(g['eligible'] for g in groups.values()),
        eligible_with_discharge_deficit=sum(g['deficit'] for g in groups.values()),
        conditional_count_variation=any(len(g['counts']) > 1 for g in groups.values()),
        interpretation='Do not fit a count predictor when eligible count equals initial cohort size. Completion-time distributions are descriptive and censored cohorts must be retained in any prospective duration model.',
        control_effect='UNTESTED')
    with (OUT / 'conditional_selection_audit.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
