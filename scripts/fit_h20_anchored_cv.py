"""Six preregistered training-only contrast fits; never read old holdout seeds."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fit_h20_action_value import fit_ridge
from utils.behavior.action_value_interactions import build_action_design
from utils.behavior.phase_relative_features import phase_contrast


def contrast(record: dict, action: int, baseline: int, history: bool) -> np.ndarray:
    return np.array(build_action_design(record, action, history)) - np.array(build_action_design(record, baseline, history))


def main(phase_relative: bool = False) -> None:
    source = ROOT/'outputs/behavior_signal_summary/dbh_h20_action_value/pilot_v2'
    out = source.parent/('phase_relative_cv_v1' if phase_relative else 'anchored_cv_v1')
    assert not out.exists(), 'Prior fits preserved'
    data, hashes = [], {}
    def read(path: Path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    phase_data = {}
    if phase_relative:
        audit = read(source.parent/'phase_membership_audit_v3.json')
        assert audit['passed']
        phase_data = {(r['seed'], r['target']): r['phases'] for r in audit['results']}
    for seed in (831, 832, 833):
        d = source/str(seed)
        report = read(d/'decision.json')
        assert report['passed'] and all(all(c.values()) for c in report['checks'].values())
        records = read(d/'capture_pre_action.json')
        with (d/'capture.jsonl').open() as stream:
            for _ in range(601):
                line = next(stream)
        row = json.loads(line)
        for rank in (0, 5, 10, 15):
            meta = read(d/f'rank{rank}_1_runtime.json')
            baseline = row['requested'][meta['index']]
            record = dict(records[str(rank)]['record'])
            if phase_relative:
                record['phase_history'] = sorted(phase_data[(seed, meta['target'])], key=lambda p:p['phase'])
                assert all(p['status'] == 'MATCH' for p in record['phase_history'])
            for offset in range(4):
                mode = 'capture' if offset == 0 else f'rank{rank}_{offset}'
                data.append(dict(seed=seed, rank=rank, baseline=baseline, action=(baseline+offset)%4,
                    record=record,
                    y=report['costs'][mode]['queue_mean']-report['costs']['capture']['queue_mean']))
    y = np.array([r['y'] for r in data])
    models, folds, predictions = [], [], []
    for seed in (831, 832, 833):
        test = np.array([r['seed'] == seed for r in data])
        fold = {'seed': seed}
        nonzero = abs(y[test]); nonzero = nonzero[nonzero > 0]
        denominator = float(nonzero.mean()) if len(nonzero) else 0.
        for variant, history in [('traffic', False), ('history', True)]:
            if phase_relative:
                x = np.array([phase_contrast(r['record']['phase_traffic'],r['record']['phase_history'],
                    r['action'],r['baseline'],history) for r in data])
            else:
                x = np.array([contrast(r['record'], r['action'], r['baseline'], history) for r in data])
            scale, weights = fit_ridge(x[~test], y[~test])
            pred = x/scale @ weights
            assert all(pred[i] == 0 for i, r in enumerate(data) if r['action'] == r['baseline'])
            regret = []
            for rank in (0, 5, 10, 15):
                indices = sorted([i for i, r in enumerate(data) if r['seed'] == seed and r['rank'] == rank],
                                 key=lambda i: data[i]['action'])
                chosen = min(indices, key=lambda i: pred[i])
                regret.append(float(y[chosen]-min(y[indices])))
                for i in indices:
                    predictions.append(dict(seed=seed, rank=rank, model=variant,
                        action=data[i]['action'], prediction=float(pred[i]), target=float(y[i])))
            fold[variant] = dict(mae=float(abs(pred[test]-y[test]).mean()), regret=float(np.mean(regret)))
            models.append(dict(validation_seed=seed, variant=variant, scale=scale.tolist(), weights=weights.tolist()))
        fold['history_better'] = fold['history']['regret'] < fold['traffic']['regret']
        fold['degradation_gate'] = denominator > 0 and fold['history']['regret']-fold['traffic']['regret'] <= .05*denominator
        fold['nonzero_effect_scale'] = denominator
        folds.append(fold)
    t, h = (float(np.mean([f[v]['mae'] for f in folds])) for v in ('traffic', 'history'))
    passed = h < t and sum(f['history_better'] for f in folds) >= 2 and all(f['degradation_gate'] for f in folds)
    result = dict(passed=passed, traffic_mae=t, history_mae=h, folds=folds, fits=6,
        scope='training-only CV; not independent control validation', baseline_zero_exact=True,
        decision='REGISTER_FRESH_VALIDATION' if passed else ('STOP_PHASE_RELATIVE_CANDIDATE' if phase_relative else 'STOP_ANCHORED_CANDIDATE'))
    out.mkdir()
    for name, value in [('decision', result), ('models', models), ('predictions', predictions), ('source_hashes', hashes)]:
        (out/f'{name}.json').write_text(json.dumps(value, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
