"""Read-only trajectory audit of effective phases in seed834 smoke."""
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/behavior_signal_summary/dbh_h20_action_value/collection_smoke_v1'


def main() -> None:
    d = OUT/'834'
    branches, pairs = {}, []
    for rank in (0, 5, 10, 15):
        trajectories = {}
        for offset in (1, 2, 3):
            mode = f'rank{rank}_{offset}'
            meta = json.loads((d/f'{mode}_runtime.json').read_text())
            rows = [json.loads(line) for line in (d/f'{mode}.jsonl').open()]
            target, index = meta['target'], meta['index']
            phase = rows[600]['action'][index]
            signals = [r['state']['signals'][target] for r in rows[606:620]]
            branches[mode] = dict(target=target, candidate=phase,
                green_hold_correct=all(s['green'] == phase and s['target'] is None for s in signals),
                executed_states=sorted({s['state'] for s in signals}))
            trajectories[offset] = rows
        for a, b in itertools.combinations((1, 2, 3), 2):
            left, right = trajectories[a], trajectories[b]
            pairs.append(dict(rank=rank, offsets=[a, b],
                distinct_signal_during_hold=any(x['state']['signals'][target]['state'] != y['state']['signals'][target]['state']
                    for x, y in zip(left[606:620], right[606:620])),
                identical_vehicle_trajectories=all(x['state']['vehicles'] == y['state']['vehicles'] for x, y in zip(left, right))))
    result = dict(branches=branches, pairs=pairs,
        passed=all(v['green_hold_correct'] for v in branches.values()) and all(p['distinct_signal_during_hold'] for p in pairs))
    (OUT/'executed_action_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
