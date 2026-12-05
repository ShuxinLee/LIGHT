"""Independently check pre-action features in the completed engineering smoke."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.behavior.action_value_features import build_features


def main() -> None:
    out = ROOT / 'outputs/behavior_signal_summary/dbh_h20_action_value/feature_smoke_v1'
    pairs = [json.loads((out / '830' / f'{mode}_pre_action.json').read_text())
             for mode in ('capture', 'rank5')]
    checks = {'identical_pre_action': pairs[0] == pairs[1],
              'simulation_gate': json.loads((out / 'decision.json').read_text())['passed']}
    for index, item in enumerate(pairs):
        r = item['record']
        checks[f'timestamps_{index}'] = all(290 <= row[0] <= 300 for row in r['history_samples'])
        checks[f'rebuild_{index}'] = all(
            item['features'][str(a)][variant] == build_features(r, a, enabled)
            for a in range(4) for variant, enabled in [('traffic', False), ('history', True)])
        checks[f'matched_common_{index}'] = all(
            len(item['features'][str(a)]['traffic']) == 33
            and item['features'][str(a)]['traffic'][:27] == item['features'][str(a)]['history'][:27]
            for a in range(4))
    result = {'passed': all(checks.values()), 'checks': checks,
              'scope': 'Engineering only; simulated trajectory history, no policy updates.'}
    (out / 'feature_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
