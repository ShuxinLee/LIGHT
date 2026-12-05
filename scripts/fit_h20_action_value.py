"""Frozen alpha1 action-block ridge pilot; no held-out tuning or policy updates."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.behavior.action_value_interactions import build_action_design


def fit_ridge(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = x.std(axis=0)
    scale[scale == 0] = 1.
    z = x / scale
    return scale, np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ y)


def main() -> None:
    source = ROOT/'outputs/behavior_signal_summary/dbh_h20_action_value/pilot_v2'
    out = source.parent/'ridge_v2'
    assert not out.exists(), 'Existing fit preserved; no repeated held-out selection'
    decision = json.loads((source/'decision.json').read_text())
    assert decision['passed'] and len(decision['seeds']) == 6
    dataset, provenance = [], {}
    def read(path: Path):
        data = path.read_bytes()
        provenance[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
        return json.loads(data)
    for seed in (831, 832, 833, 841, 842, 843):
        d = source/str(seed)
        report = read(d/'decision.json')
        assert report['passed'] and len(report['checks']) == 13
        assert all(all(c.values()) for c in report['checks'].values())
        assert len(list(d.glob('*_completed.json'))) == 13
        features = read(d/'capture_pre_action.json')
        with (d/'capture.jsonl').open() as stream:
            for _ in range(601):
                line = next(stream)
        at300 = json.loads(line)
        for rank in (0, 5, 10, 15):
            record = features[str(rank)]['record']
            meta = read(d/f'rank{rank}_1_runtime.json')
            assert record['target'] == meta['target'] and meta['phases'] == 4
            baseline = at300['requested'][meta['index']]
            for offset in range(4):
                action = (baseline + offset) % 4
                mode = 'capture' if offset == 0 else f'rank{rank}_{offset}'
                costs = report['costs']
                dataset.append(dict(seed=seed, rank=rank, action=action, baseline_action=baseline,
                    split='train' if seed < 840 else 'heldout', mode=mode, record=record,
                    y=costs[mode]['queue_mean']-costs['capture']['queue_mean'],
                    secondary=costs[mode]['lane_speed_loss']-costs['capture']['lane_speed_loss']))
    assert len(dataset) == 96
    train = np.array([r['split'] == 'train' for r in dataset])
    y = np.array([r['y'] for r in dataset])
    predictions, models = {}, {}
    for name, history in [('traffic', False), ('history', True)]:
        x = np.array([build_action_design(r['record'], r['action'], history) for r in dataset])
        scale, weights = fit_ridge(x[train], y[train])
        predictions[name] = x / scale @ weights
        z = x[train] / scale
        models[name] = dict(scale=scale.tolist(), weights=weights.tolist(),
            training_matrix_rank=int(np.linalg.matrix_rank(z)),
            regularized_system_condition=float(np.linalg.cond(z.T@z + np.eye(120))),
            heldout_mae=float(np.mean(abs(predictions[name][~train]-y[~train]))))
    seeds = []
    choices = []
    for seed in (841, 842, 843):
        selected = np.array([r['seed'] == seed for r in dataset])
        effects = abs(y[selected])
        denominator = float(effects[effects > 0].mean()) if np.any(effects > 0) else 0.
        regrets = {'traffic': [], 'history': []}
        for rank in (0, 5, 10, 15):
            indices = sorted([i for i, r in enumerate(dataset) if r['seed'] == seed and r['rank'] == rank],
                             key=lambda i: dataset[i]['action'])
            for name in regrets:
                best = min(indices, key=lambda i: predictions[name][i])
                regret = float(y[best]-min(y[indices]))
                regrets[name].append(regret)
                choices.append(dict(seed=seed, rank=rank, model=name,
                    selected_action=dataset[best]['action'], regret=regret, paired_queue_change=float(y[best])))
        t, h = np.mean(regrets['traffic']), np.mean(regrets['history'])
        seeds.append(dict(seed=seed, traffic_regret=float(t), history_regret=float(h),
            history_better=bool(h < t), nonzero_effect_scale=denominator,
            degradation_gate=bool(denominator > 0 and h-t <= .05*denominator)))
    tm, hm = models['traffic']['heldout_mae'], models['history']['heldout_mae']
    gain = (tm-hm)/tm if tm > 0 else None
    passed = bool(gain is not None and gain >= .01 and sum(r['history_better'] for r in seeds) >= 2
                  and all(r['degradation_gate'] for r in seeds))
    out.mkdir()
    result = dict(passed=passed, mae_relative_improvement=gain, seeds=seeds,
                  models=models, rows=96, training_states=12, heldout_states=12,
                  policy_updates=0, control_effectiveness='UNTESTED',
                  tie_rule='lowest action ID for exact predicted ties; regret uses actual minimum',
                  decision='ADVANCE_TO_INDEPENDENT_VALIDATION_ONLY' if passed else 'DO_NOT_PROMOTE')
    (out/'decision.json').write_text(json.dumps(result, indent=2)+'\n')
    (out/'source_hashes.json').write_text(json.dumps(provenance, indent=2)+'\n')
    (out/'action_choices.json').write_text(json.dumps(choices, indent=2)+'\n')
    with (out/'predictions.csv').open('w', newline='') as stream:
        fields = ['seed', 'rank', 'action', 'baseline_action', 'split', 'mode', 'y', 'secondary', 'traffic', 'history']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(dataset):
            writer.writerow({**{k: row[k] for k in fields[:-2]}, **{k: float(v[i]) for k, v in predictions.items()}})
    print(json.dumps({k: v for k, v in result.items() if k != 'models'}))
    print(json.dumps({k: {f: v[f] for f in ('heldout_mae', 'training_matrix_rank', 'regularized_system_condition')}
                      for k, v in models.items()}))


if __name__ == '__main__':
    main()
