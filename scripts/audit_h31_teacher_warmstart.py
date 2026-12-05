"""Independent native target/scale/optimizer reconstruction for passive H31 fit."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp
from scripts.audit_h31_current_feature_probe import rebuild_features
from utils.traffic.h31_teacher_learning import ScaledTeacherModel


def main() -> None:
    cfg = json.loads((ROOT / 'experiments/h31-reference-constrained-variational/settings_teacher_collection_v1.json').read_text())
    base = ROOT / cfg['output_root']; out = base / 'warmstart_v1'
    reg = json.loads((base / 'registration.json').read_text())
    fit = json.loads((out / 'fit_registration.json').read_text()); result = json.loads((out / 'fit_result.json').read_text())
    checks = Counter(); failures = []
    def check(name: str, value: object, context: object = None) -> None:
        checks['PASS' if value else 'FAIL'] += 1
        if not value: failures.append({'check': name, 'context': context})
    def near(name: str, a: object, b: object, tolerance: float = 1e-6) -> None:
        check(name, bool(np.allclose(a, b, atol=tolerance, rtol=0)))
    def finite(value: object) -> bool:
        if isinstance(value, torch.Tensor): return bool(torch.isfinite(value).all())
        if isinstance(value, dict): return all(finite(v) for v in value.values())
        if isinstance(value, (list, tuple)): return all(finite(v) for v in value)
        return True
    torch.set_num_threads(1)
    for p, h in reg['hashes'].items(): check('source_hash', digest(ROOT / p) == h, p)
    for p, h in {**reg['runtime_hashes'], **reg['library_hashes']}.items(): check('runtime_library_hash', digest(Path(p)) == h, p)
    for p, h in json.loads((out / 'sync_manifest.json').read_text())['hashes'].items(): check('output_hash', digest(ROOT / p) == h, p)
    for p, h in fit['raw_hashes'].items(): check('fresh_raw_hash', digest(ROOT / p) == h, p)
    check('collection_registration', fit['source_registration_sha256'] == digest(base / 'registration.json'))
    check('dataset_hash', fit['dataset_sha256'] == digest(out / 'training_data.npz'))
    check('frozen_settings', fit['settings'] == cfg['fit'])
    data = dict(np.load(out / 'training_data.npz', allow_pickle=False))
    independently = {k: [] for k in data}
    for seed in cfg['seeds']:
        raw = base / f's{seed}/runtime_receipts/observations.jsonl'
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        signal = np.asarray([r['interval_signals'] for r in rows], np.float64)
        # Explicit discounted sums are independent of the fit's backward recurrence.
        returns = np.stack([np.sum(signal[t:] * cfg['fit']['gamma'] ** np.arange(len(rows) - t)[:, None, None], axis=0)
                            for t in range(len(rows))])
        for t, row in enumerate(rows):
            known = {v['vehicle']: v['style'] for n in row['raw'] for v in n['vehicles'] if v['style'] in (0, 1, 2)}
            ids = sorted(known)
            shuffled = np.random.default_rng(np.random.SeedSequence([cfg['fit']['permutation_seed'], t])).permutation([known[v] for v in ids])
            mapping = dict(zip(ids, shuffled.tolist()))
            check('current_permutation_counts', Counter(mapping.values()) == Counter(known.values()), [seed, t])
            for node, raw_node in enumerate(row['raw']):
                x, b, mask = rebuild_features(raw_node, cfg['storage_vehicle_metres'])
                perm_raw = deepcopy(raw_node)
                for v in perm_raw['vehicles']:
                    if v['vehicle'] in mapping: v['style'] = mapping[v['vehicle']]
                px, pb, pm = rebuild_features(perm_raw, cfg['storage_vehicle_metres'])
                near('permutation_physical_identical', x, px); check('permutation_availability', np.array_equal(mask, pm))
                independently['common'].append(x); independently['style'].append(b); independently['mask'].append(mask)
                independently['permuted_style'].append(pb); independently['permuted_mask'].append(pm)
                independently['actions'].append(row['actions'][node]); independently['signals'].append(signal[t, node])
                independently['targets'].append(returns[t, node]); independently['seed'].append(seed)
                independently['decision'].append(t); independently['node'].append(node)
    for key, values in independently.items(): near('independent_dataset_' + key, values, data[key], 1e-6 if key != 'targets' else 1e-10)
    scales = np.maximum(1, np.mean(np.abs(independently['targets']), axis=0))
    near('native_scales', scales, fit['return_scales'], 1e-10)
    near('signed_reference_budgets', np.mean(independently['targets'], axis=0)[1:], fit['reference_cost_bounds_native'], 1e-10)
    check('rows', len(data['actions']) == cfg['fit']['expected_rows'] == fit['sample_rows'])
    check('only_fresh_seeds', set(data['seed']) == set(cfg['seeds']))
    check('missing_labels_zero', not np.any(data['style'][~data['mask'].astype(bool)]))
    inputs = torch.tensor(data['common'], dtype=torch.float32)
    targets = torch.tensor(data['targets'], dtype=torch.float32); actions = torch.tensor(data['actions'], dtype=torch.long)
    initial = torch.load(out / 'initial_state.pt', weights_only=False, map_location='cpu')
    base_initial = ScaledTeacherModel(behavior_enabled=False, scales=scales); base_initial.load_state_dict(initial)
    initial_outputs = base_initial(inputs)
    for arm in ('neutral', 'behavior', 'permutation'):
        b = torch.tensor(data['permuted_style' if arm == 'permutation' else 'style'], dtype=torch.float32)
        m = torch.tensor(data['permuted_mask' if arm == 'permutation' else 'mask'], dtype=torch.bool)
        model = ScaledTeacherModel(behavior_enabled=arm != 'neutral', scales=scales); model.load_state_dict(initial)
        check('432_nominal', sum(p.numel() for p in model.parameters()) == 432, arm)
        check('initial_output_parity', all(torch.equal(a, b) for a, b in zip(initial_outputs, model(inputs, b, m))), arm)
        final = torch.load(out / f'{arm}_final.pt', weights_only=False, map_location='cpu')
        check('finite_entire_checkpoint', finite(final), arm)
        check('real_updates', final['updates'] == cfg['fit']['expected_updates_per_optimizer'], arm)
        for opt in ('actor_optimizer', 'critic_optimizer'):
            state = final[opt]['state']; check('nonempty_optimizer', bool(state), [arm, opt])
            check('optimizer_step_count', all(float(s['step']) == cfg['fit']['expected_updates_per_optimizer'] for s in state.values()), [arm, opt])
            group = final[opt]['param_groups'][0]
            check('actual_optimizer_settings', group['lr'] == cfg['fit']['learning_rate'] and group['weight_decay'] == 0 and
                  tuple(group['betas']) == tuple(cfg['fit']['adam_betas']) and group['eps'] == cfg['fit']['adam_epsilon'], [arm, opt])
        for endpoint, state in (('initial', initial), ('final', final['model'])):
            model.load_state_dict(state)
            with torch.no_grad():
                logits, pred = model(inputs, b, m)
                error = pred[torch.arange(len(actions)), actions] - targets
                measured = {'actor_loss': float(F.cross_entropy(logits, actions)),
                    'critic_loss': float((error / model.return_scales).square().mean()),
                    'training_accuracy': float((logits.argmax(1) == actions).float().mean()),
                    'native_mae': error.abs().mean(0).tolist(), 'native_rmse': error.square().mean(0).sqrt().tolist()}
            for name, value in measured.items(): near('train_only_' + endpoint + '_' + name, value, result['arms'][arm][endpoint][name])
        arm_result = result['arms'][arm]
        check('supervised_losses_decreased', all(arm_result['final'][key] < arm_result['initial'][key] for key in ('actor_loss', 'critic_loss')), arm)
        check('no_supported_critic_claim', arm_result['training_only'], arm)
    counts = {str(seed): {str(node): np.bincount(data['actions'][(data['seed'] == seed) & (data['node'] == node)].astype(int), minlength=4).tolist()
                         for node in range(16)} for seed in cfg['seeds']}
    uncovered = [{'seed': int(seed), 'node': int(node), 'action': a} for seed, nodes in counts.items() for node, values in nodes.items()
                 for a, n in enumerate(values) if not n]
    summary = {'status': 'PASSIVE_WARMSTART_ENGINEERING_PASS' if not failures else 'FAIL',
        'checks_passed': checks['PASS'], 'checks_failed': checks['FAIL'], 'failures': failures,
        'per_seed_node_action_counts': counts, 'unobserved_actions': uncovered,
        'reference_action_return_fit_only': True, 'critic_support_validated': False,
        'student_safety_verified': False, 'control_gain_verified': False,
        'nominal_budget_not_effective_capacity_equivalence': True, 'finished_utc': stamp()}
    save_new(out / 'independent_audit.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('failures', 'per_seed_node_action_counts', 'unobserved_actions')}, sort_keys=True))
    if failures: raise SystemExit(1)


if __name__ == '__main__': main()
