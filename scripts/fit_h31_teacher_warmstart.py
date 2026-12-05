"""One preregistered passive H31 teacher fit; no student or unobserved E-step."""

from __future__ import annotations

from copy import deepcopy
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp
from scripts.run_h31_current_feature_probe import atomic_status
from scripts.run_h31_teacher_collection import SETTINGS, verify
from utils.traffic.h31_teacher_learning import (ScaledTeacherModel, frozen_return_scales,
    permuted_current_style, reference_returns, supervised_update)

ARMS = ('neutral', 'behavior', 'permutation')


def metrics(model: ScaledTeacherModel, x: torch.Tensor, b: torch.Tensor,
            mask: torch.Tensor, actions: torch.Tensor, targets: torch.Tensor) -> dict:
    with torch.no_grad():
        logits, predictions = model(x, b, mask)
        selected = predictions[torch.arange(len(actions)), actions]
        error = selected - targets
        return {'actor_loss': float(F.cross_entropy(logits, actions)),
            'critic_loss': float((error / model.return_scales).square().mean()),
            'training_accuracy': float((logits.argmax(1) == actions).float().mean()),
            'native_mae': error.abs().mean(0).tolist(),
            'native_rmse': error.square().mean(0).sqrt().tolist()}


def finite_tree(value: object) -> bool:
    if isinstance(value, torch.Tensor): return bool(torch.isfinite(value).all())
    if isinstance(value, dict): return all(finite_tree(v) for v in value.values())
    if isinstance(value, (list, tuple)): return all(finite_tree(v) for v in value)
    return True


def dataset(cfg: dict, base: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    parts = {k: [] for k in ('common', 'style', 'mask', 'permuted_style', 'permuted_mask',
                             'actions', 'signals', 'targets', 'seed', 'decision', 'node')}
    raw_hashes = {}
    for seed in cfg['seeds']:
        folder = base / f's{seed}'
        audit = json.loads((folder / 'independent_audit.json').read_text())
        if audit['status'] != 'TEACHER_RAW_ENGINEERING_PASS' or audit['checks_failed']:
            raise RuntimeError('both fresh references must pass independent raw audit')
        source = folder / 'runtime_receipts/observations.jsonl'
        raw_hashes[str(source.relative_to(ROOT))] = digest(source)
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        signals = np.asarray([r['interval_signals'] for r in rows], dtype=np.float64)
        targets = reference_returns(signals, gamma=cfg['fit']['gamma'])
        for t, row in enumerate(rows):
            perm, mask = permuted_current_style(row['raw'], seed=cfg['fit']['permutation_seed'],
                snapshot=t, scale=cfg['storage_vehicle_metres'])
            parts['common'].extend(r['common'] for r in row['raw'])
            parts['style'].extend(r['style'] for r in row['raw'])
            parts['mask'].extend(r['label_available'] for r in row['raw'])
            parts['permuted_style'].extend(perm); parts['permuted_mask'].extend(mask)
            parts['actions'].extend(row['actions']); parts['signals'].extend(signals[t])
            parts['targets'].extend(targets[t]); parts['seed'].extend([seed] * 16)
            parts['decision'].extend([t] * 16); parts['node'].extend(range(16))
    data = {k: np.asarray(v) for k, v in parts.items()}
    if len(data['actions']) != cfg['fit']['expected_rows']: raise RuntimeError('missing training rows')
    return data, raw_hashes


def run() -> None:
    cfg = json.loads(SETTINGS.read_text()); base = ROOT / cfg['output_root']
    reg = json.loads((base / 'registration.json').read_text()); verify(reg)
    if json.loads((base / 'controller_result.json').read_text())['status'] != 'TEACHER_COLLECTION_PASS':
        raise RuntimeError('reference collection did not pass')
    runtime = Path(cfg['runtime_root']) / 'warmstart'
    runtime.mkdir(exist_ok=False)
    with (runtime / '.fit.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_status(runtime / 'status.json', {'status': 'PREPARING', 'started_utc': stamp()})
        start = time.monotonic(); report = {}
        try:
            torch.set_num_threads(1); torch.manual_seed(cfg['fit']['initialization_seed'])
            data, raw_hashes = dataset(cfg, base)
            scales = frozen_return_scales(data['targets'])
            bounds = data['targets'][:, 1:].mean(0)
            np.savez_compressed(runtime / 'training_data.npz', **data)
            fit_reg = {'registered_utc': stamp(), 'source_registration_sha256': digest(base / 'registration.json'),
                'dataset_sha256': digest(runtime / 'training_data.npz'), 'raw_hashes': raw_hashes,
                'settings': cfg['fit'], 'return_scales': scales.tolist(),
                'reference_cost_bounds_native': bounds.tolist(), 'sample_rows': len(data['actions']),
                'critic_support_validated': False, 'live_student_authorized': False}
            save_new(runtime / 'fit_registration.json', fit_reg)
            # Final-data statistics are frozen before either optimizer exists.
            common = torch.as_tensor(data['common'], dtype=torch.float32)
            style = torch.as_tensor(data['style'], dtype=torch.float32)
            mask = torch.as_tensor(data['mask'], dtype=torch.bool)
            perm_style = torch.as_tensor(data['permuted_style'], dtype=torch.float32)
            perm_mask = torch.as_tensor(data['permuted_mask'], dtype=torch.bool)
            actions = torch.as_tensor(data['actions'], dtype=torch.long)
            targets = torch.as_tensor(data['targets'], dtype=torch.float32)
            initial_model = ScaledTeacherModel(behavior_enabled=False, scales=scales)
            initial = deepcopy(initial_model.state_dict()); torch.save(initial, runtime / 'initial_state.pt')
            initial_outputs = initial_model(common)
            with (runtime / 'fit.log').open('x', encoding='utf-8') as log:
                for arm in ARMS:
                    model = ScaledTeacherModel(behavior_enabled=arm != 'neutral', scales=scales)
                    model.load_state_dict(initial)
                    b, m = (perm_style, perm_mask) if arm == 'permutation' else (style, mask)
                    if not all(torch.equal(x, y) for x, y in zip(initial_outputs, model(common, b, m))):
                        raise RuntimeError('initial outputs differ between matched arms')
                    first = metrics(model, common, b, m, actions, targets)
                    actor = torch.optim.Adam(model.actor_parameters(), lr=cfg['fit']['learning_rate'],
                        betas=tuple(cfg['fit']['adam_betas']), eps=cfg['fit']['adam_epsilon'], weight_decay=0.)
                    critic = torch.optim.Adam(model.critic_parameters(), lr=cfg['fit']['learning_rate'],
                        betas=tuple(cfg['fit']['adam_betas']), eps=cfg['fit']['adam_epsilon'], weight_decay=0.)
                    updates = 0
                    for epoch in range(cfg['fit']['epochs']):
                        order = np.random.default_rng(cfg['fit']['initialization_seed'] + epoch).permutation(len(actions))
                        for offset in range(0, len(order), cfg['fit']['batch_size']):
                            idx = torch.as_tensor(order[offset:offset + cfg['fit']['batch_size']], dtype=torch.long)
                            supervised_update(model, actor, critic, common[idx], b[idx], m[idx], actions[idx], targets[idx])
                            updates += 1
                            if time.monotonic() - start > cfg['fit']['wall_timeout_seconds']:
                                raise TimeoutError('registered passive fit budget exceeded')
                        if (epoch + 1) % 10 == 0:
                            line = {'utc': stamp(), 'arm': arm, 'epoch': epoch + 1, 'updates': updates}
                            log.write(json.dumps(line) + '\n'); log.flush(); print(json.dumps(line), flush=True)
                    last = metrics(model, common, b, m, actions, targets)
                    finite = finite_tree(model.state_dict()) and finite_tree(actor.state_dict()) and finite_tree(critic.state_dict())
                    if not finite or updates != cfg['fit']['expected_updates_per_optimizer']:
                        raise RuntimeError('nonfinite or unexpected optimizer accounting')
                    torch.save({'model': model.state_dict(), 'actor_optimizer': actor.state_dict(),
                        'critic_optimizer': critic.state_dict(), 'updates': updates, 'arm': arm}, runtime / f'{arm}_final.pt')
                    report[arm] = {'initial': first, 'final': last, 'actor_updates': updates,
                        'critic_updates': updates, 'nominal_parameters': sum(p.numel() for p in model.parameters()),
                        'finite': finite, 'training_only': True}
            success = all(v['final']['actor_loss'] < v['initial']['actor_loss'] and
                          v['final']['critic_loss'] < v['initial']['critic_loss'] for v in report.values())
            save_new(runtime / 'fit_result.json', {'status': 'RAW_FIT_AUDIT_PENDING' if success else 'FIT_GATE_FAIL',
                'arms': report, 'wall_seconds': time.monotonic() - start, 'finished_utc': stamp(),
                'critic_support_validated': False, 'student_safety_verified': False, 'control_gain_verified': False})
        except BaseException as exc:
            save_new(runtime / 'partial_fit_result.json', {'status': 'FAILED', 'exception_type': type(exc).__name__,
                'exception': str(exc), 'completed_arms': report, 'finished_utc': stamp()})
            atomic_status(runtime / 'status.json', {'status': 'FAILED', 'finished_utc': stamp()})
            raise
        verify(reg)
        output = base / 'warmstart_v1'; output.mkdir(exist_ok=False)
        sync = {}
        for source in runtime.iterdir():
            if not source.is_file() or source.name.startswith('.'): continue
            destination = output / source.name; shutil.copy2(source, destination)
            if digest(source) != digest(destination): raise RuntimeError('fit output sync mismatch')
            sync[str(destination.relative_to(ROOT))] = digest(destination)
        save_new(output / 'sync_manifest.json', {'hashes': sync, 'finished_utc': stamp()})
        audit = subprocess.run([sys.executable, '-u', str(ROOT / cfg['fit_auditor'])], cwd=ROOT,
            capture_output=True, text=True, timeout=cfg['audit_timeout_seconds'])
        with (output / 'audit.log').open('x', encoding='utf-8') as stream: stream.write(audit.stdout + audit.stderr)
        status = 'PASSIVE_WARMSTART_ENGINEERING_PASS' if success and audit.returncode == 0 else 'FAILED'
        atomic_status(runtime / 'status.json', {'status': status, 'finished_utc': stamp()})
        print(json.dumps({'status': status, 'arms': report, 'audit_returncode': audit.returncode}), flush=True)
        if status == 'FAILED': raise SystemExit(1)


if __name__ == '__main__': run()
