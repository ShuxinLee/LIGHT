"""Isolated discharge replay using the existing exact-onset safety harness."""
from pathlib import Path
import sys
import json
import hashlib
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_exact_onset_probe as harness
OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_discharge/measurement_v1'

def main() -> None:
    harness.OUT = OUT
    harness.PREFIX = 'discharge_measurement_v1_seed321'
    harness.TARGET = harness.TARGET.parent / harness.PREFIX
    # Ensure the harness's subprocess returns through this derived collector.
    harness.__file__ = __file__
    if '--child' in sys.argv:
        from utils.behavior.discharge_collector import DischargeCollector
        import utils.behavior.exact_startup as exact
        exact.ExactStartupCollector = DischargeCollector
        harness.main()
        return
    lock = OUT.parent / 'measurement_v1_registration.json'
    lock.parent.mkdir(parents=True, exist_ok=True)
    paths = ['scripts/run_h20_discharge_probe.py', 'scripts/run_h20_exact_onset_probe.py',
        'utils/behavior/discharge_collector.py', 'utils/behavior/discharge_cohort.py',
        'experiments/h20-service-dynamics/protocol_discharge_measurement_v1.md']
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
    with lock.open('x') as stream:
        json.dump(dict(hashes=hashes, policy_training=False, seed=321), stream, indent=2)
    harness.main()
    rows = [json.loads(line) for line in (OUT / 'discharge_cohorts.jsonl').read_text().splitlines()]
    eligible = []
    sizes = Counter()
    reasons = Counter()
    for row in rows:
        cohort = set(row['cohort'])
        crossed = set(row['crossings'])
        censored = set(row['censors'])
        pending = set(row['unresolved'])
        assert crossed | censored | pending == cohort
        assert not (crossed & censored or crossed & pending or censored & pending)
        assert row['count'] == len(crossed) <= len(cohort)
        assert row['features']['feature_time'] <= row['onset']
        sizes[len(cohort)] += 1
        reasons[row['termination']] += 1
        expected = bool(cohort) and not censored and (len(crossed) == len(cohort) or row['observed_until'] == row['onset'] + 10)
        assert row['eligible_fixed_horizon'] == expected
        if expected and len(cohort) >= 2:
            eligible.append(row)
    counts = Counter(r['count'] for r in eligible)
    safety = json.loads((OUT / 'decision.json').read_text())
    unchanged = all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in hashes.items())
    result = dict(records=len(rows), eligible_multi_vehicle=len(eligible),
        cohort_sizes=dict(sizes), eligible_discharge_counts=dict(counts), termination=dict(reasons),
        hashes_unchanged=unchanged, safety_probe_pass=safety['probe_pass'],
        measurement_gate_pass=unchanged and safety['probe_pass'] and len(eligible) >= 100 and len(counts) >= 2,
        policy_training_authorized=False, predictive_benefit='UNTESTED', control_benefit='UNTESTED')
    with (OUT / 'discharge_decision.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
