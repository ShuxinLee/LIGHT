"""Post-batch label identifiability audit; no model fitting or simulation."""
from pathlib import Path
import json
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_startup/predictive_v1'

def main() -> None:
    reports = []
    for seed in (651, 652, 653, 661, 662, 663):
        rows = [json.loads(x) for x in (OUT / str(seed) / 'startup_events.jsonl').read_text().splitlines()]
        selected = [r for r in rows if r['initially_queued'] and not r['empty_at_onset']
                    and (r['event'] or r['observation_end'] > r['green_onset_interval'][1])]
        events = [r for r in selected if r['event']]
        reports.append({'seed': seed, 'selected': len(selected), 'events': len(events),
            'positive_lower_events': sum(r['latency_interval'][0] > 0 for r in events),
            'interval_counts': dict(Counter(str(r['latency_interval']) for r in events)),
            'positive_exposure_censors': sum(not r['event'] for r in selected)})
    degenerate = all(r['positive_lower_events'] == 0 and r['positive_exposure_censors'] == 0 for r in reports)
    result = {'per_seed': reports, 'all_event_intervals_include_zero': degenerate,
        'interpretation': 'INCONCLUSIVE_INTERVAL_RESOLUTION' if degenerate else 'REQUIRES_DISTRIBUTION_REVIEW',
        'original_gate_results_preserved': True, 'policy_training_authorized': False,
        'reason': 'When every interval contains zero and no positive censor is present, concentrating latency near zero can trivially minimize interval NLL. No behavioral ineffectiveness or control benefit follows.'}
    with (OUT / 'resolution_audit.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
