"""Single preregistered residual prediction comparison, no control update."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_h21_transitions import topology, audit
from scripts.run_h21_realized_prediction import build, metrics
from utils.behavior.residual_service import ResidualServiceModel


def fit(x: np.ndarray, y: np.ndarray, test: np.ndarray, history: bool, path: Path) -> tuple[np.ndarray, list]:
    torch.manual_seed(912)
    model = ResidualServiceModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(912)
    traces = []
    for epoch in range(5):
        order, loss_sum = rng.permutation(len(y)), 0.
        for offset in range(0, len(y), 1024):
            idx = order[offset:offset+1024]
            batch = torch.from_numpy(x[idx])
            if not history:
                batch = batch[:, -1:].expand(-1, 11, -1)
            p = model(batch).clamp_min(1e-6)
            loss = (p-torch.from_numpy(y[idx])*p.log()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(idx)
        traces.append(dict(epoch=epoch+1, train_nll=loss_sum/len(y)))
    model.eval()
    predictions = []
    with torch.no_grad():
        for offset in range(0, len(test), 1024):
            batch = torch.from_numpy(test[offset:offset+1024])
            if not history:
                batch = batch[:, -1:].expand(-1, 11, -1)
            predictions.append(model(batch).numpy())
    torch.save(model.state_dict(), path)
    return np.concatenate(predictions), traces


def save(path: Path, data: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--network', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(2)
    save(args.output/'status.json', dict(status='RUNNING'))
    try:
        assert json.loads((args.source/'decision.json').read_text())['passed'], 'Trace gate failed'
        paths = [Path(__file__), args.network, ROOT/'utils/behavior/residual_service.py',
                 ROOT/'scripts/run_h21_realized_prediction.py', ROOT/'scripts/audit_h21_transitions.py',
                 ROOT/'experiments/h21-network-service-control/protocol_residual_v1.md']
        paths += [args.source/str(s)/f for s in (907, 908, 909)
                  for f in ('capture.jsonl', 'movement_trace.jsonl', 'trace_audit.json')]
        hashes = {}
        for path in paths:
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    h.update(block)
            hashes[str(path)] = h.hexdigest()
        save(args.output/'source_hashes.json', hashes)
        edges, links = topology(args.network)
        movements = sorted((lane, *m) for lane, ms in links.items() for m in ms)
        save(args.output/'movements.json', dict(movements=movements))
        data = {}
        for seed in (907, 908, 909):
            result = audit(args.source/str(seed), edges, links)
            scoped = all(v for k, v in result['checks'].items() if k != 'initial_scope')
            save(args.output/f'scoped_audit_{seed}.json', dict(original=result, scoped_pass=scoped,
                 exclusion='[0,.5]; dataset additionally starts20.5 with5s causal history'))
            assert scoped, 'Scoped transition gate failed'
            x, y, t = build(args.source/str(seed), movements)
            np.savez_compressed(args.output/f'dataset_seed{seed}.npz', x=x, y=y, time=t)
            data[seed] = (x, y)
        x = np.concatenate([data[s][0] for s in (907, 908)])
        y = np.concatenate([data[s][1] for s in (907, 908)])
        test, truth = data[909]
        results = dict(constant=metrics(truth, np.full_like(truth, y.mean())))
        for history, name in ((False, 'current'), (True, 'history')):
            p, traces = fit(x, y, test, history, args.output/f'{name}.pt')
            np.savez_compressed(args.output/f'{name}_predictions.npz', prediction=p, target=truth)
            save(args.output/f'{name}_training.json', dict(epochs=traces))
            results[name] = metrics(truth, p)
        c, h, b = results['current'], results['history'], results['constant']
        checks = dict(beat_constant=c['nll'] < b['nll'] and h['nll'] < b['nll'],
                      mae_gain=h['mae'] <= .98*c['mae'], nll_gain=h['nll'] <= .98*c['nll'],
                      positive_not_worse=h['positive_mae'] <= c['positive_mae'])
        result = dict(results=results, checks=checks, passed=all(checks.values()), fits=2,
                      samples_train=len(y), samples_evaluation=len(truth), train_seeds=[907,908],
                      evaluation_seed=909, seconds=time.monotonic()-started, control_benefit='UNTESTED')
        save(args.output/'decision.json', result)
        save(args.output/'status.json', dict(status='COMPLETED', passed=result['passed']))
        print(json.dumps(result))
    except Exception as error:
        save(args.output/'status.json', dict(status='FAILED', error=repr(error)))
        raise


if __name__ == '__main__':
    main()
