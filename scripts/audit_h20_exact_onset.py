"""Independent raw-label and frozen-input verification of exact-onset probe."""
from pathlib import Path
from collections import Counter
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_startup/exact_onset_probe_v1'

def main() -> None:
    registration = json.loads((OUT / 'registration.json').read_text())
    decision = json.loads((OUT / 'decision.json').read_text())
    for name, expected in registration['hashes'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest().lower() == expected.lower(), name
    crossings = {(r['vehicle'], r['incoming_lane'], r['interval_end']): r for r in
                 map(json.loads, (OUT / 'crossings.jsonl').read_text().splitlines())}
    intervals = Counter()
    counts = Counter()
    for r in map(json.loads, (OUT / 'startup_events.jsonl').read_text().splitlines()):
        counts['records'] += 1
        onset = r['exact_green_onset']
        assert r['green_onset_interval'] == [onset, onset]
        assert r['pre_onset_feature_time'] <= onset
        if r['event']:
            c = crossings[(r['vehicle'], r['incoming_lane'], r['observation_end'])]
            assert r['latency_interval'] == [max(0, c['interval_start'] - onset), c['interval_end'] - onset]
            if r['initially_queued']:
                counts['queued_events'] += 1
                counts['positive_lower_queued_events'] += r['latency_interval'][0] > 0
                intervals[str(r['latency_interval'])] += 1
        elif r['empty_at_onset']:
            assert r['latency_interval'] is None
    for key in ('records', 'queued_events', 'positive_lower_queued_events'):
        assert counts[key] == decision['counts'][key]
    original = json.loads((ROOT / 'outputs/behavior_signal_summary/dbh_safety_s4/v1/seed321_safety_result.json').read_text())
    assert original['final_metric_line'] == decision['final_metric_line']
    assert decision['gate_pass'] and decision['probe_pass']
    result = dict(status='PASS', counts=dict(counts), interval_counts=dict(intervals),
        scope='Raw label linkage, frozen input hashes and endpoint comparison; no predictive or control efficacy claim.',
        model_training_authorized=False)
    with (OUT / 'independent_audit.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
