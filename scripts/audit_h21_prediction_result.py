"""Independent arithmetic check of frozen prediction artifacts; no refitting."""
import argparse
import json
import numpy as np


def main() -> None:
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--evaluation-seed', type=int, default=905)
    args = parser.parse_args()
    d = args.directory
    stored = json.loads((d/'decision.json').read_text())
    checks = {}
    for name in ('current', 'history'):
        with np.load(d/f'{name}_predictions.npz') as f:
            p, y = f['prediction'].astype(float), f['target'].astype(float)
        checks[name+'_finite_nonnegative'] = bool(np.isfinite(p).all() and (p >= 0).all())
        values = dict(mae=np.abs(y-p).mean(), nll=(p-y*np.log(np.maximum(p, 1e-6))).mean(),
                      positive_mae=np.abs(y[y > 0]-p[y > 0]).mean())
        for metric, value in values.items():
            checks[name+'_'+metric] = bool(abs(value-stored['results'][name][metric]) < 1e-6)
        with np.load(d/f'dataset_seed{args.evaluation_seed}.npz') as f:
            checks[name+'_target_identity'] = bool(np.array_equal(y, f['y']))
            checks['scope'] = bool(f['time'].min() >= 20.5 and f['time'].max() <= 598.5
                                   and np.all(f['time'] % 10 < 9))
    result = dict(passed=all(checks.values()), checks=checks, refits=0)
    with (d/'independent_arithmetic_audit.json').open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
