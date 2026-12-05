"""Fixed paired engineering predictor, not an online control experiment."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_h21_transitions import topology
from utils.behavior.network_service_control import MovementServiceModel


def eligible_time(t: float) -> bool:
    return 20.5 <= t <= 598.5 and (t-.5) % 1 == 0 and t % 10 < 9


def build(source: Path, movements: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features, actions, times = [], [], []
    with (source/'capture.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            s = row['state']
            lanes = defaultdict(list)
            for v in s['vehicles'].values():
                lanes[v['lane']].append(v['speed'])
            f = []
            for incoming, inter, index, outgoing, _ in movements:
                speeds = lanes[incoming]
                signal = s['signals'][inter]
                lamp = signal['state'][index]
                f.append([len(speeds)/20, sum(v < .1 for v in speeds)/20,
                          float(np.mean(speeds))/15 if speeds else 0., len(lanes[outgoing])/20,
                          float(lamp == 'G'), float(lamp == 'g'), float(lamp in 'yY'),
                          signal['phase_time']/30])
            features.append(f)
            actions.append(row['action'])
            times.append(s['time'])
    assert len(times) == 1200 and np.allclose(np.diff(times), .5)
    lookup = {(m[0], m[1], m[2], m[3]): j for j, m in enumerate(movements)}
    assert len(lookup) == len(movements), 'Nonunique movement identity'
    labels = np.zeros((1200, len(movements)), dtype=np.float32)
    with (source/'movement_trace.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            assert r['end']-r['start'] == .5
            labels[int(r['end']*2)-1, lookup[(r['incoming'], r['intersection'], r['link_index'], r['outgoing'])]] += 1
    f = np.asarray(features, dtype=np.float32)
    xs, ys, ts = [], [], []
    for i, t in enumerate(times):
        if not eligible_time(t):
            continue
        assert i >= 10 and i+2 < len(times)
        assert actions[i] == actions[i+1] == actions[i+2], 'Future action differs'
        xs.append(f[i-10:i+1].transpose(1, 0, 2))
        ys.append(labels[i+1:i+3].sum(axis=0))
        ts.append(np.full(len(movements), t))
    x, y, t = np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)
    assert np.isfinite(x).all() and np.isfinite(y).all() and (y >= 0).all()
    return x, y, t


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.maximum(p, 1e-6)
    return dict(mae=float(np.abs(y-p).mean()), nll=float((p-y*np.log(p)).mean()),
                positive_mae=float(np.abs(y[y > 0]-p[y > 0]).mean()),
                prediction_mean=float(p.mean()), target_mean=float(y.mean()),
                positive_fraction=float((y > 0).mean()))


def fit(x: np.ndarray, y: np.ndarray, test: np.ndarray, history: bool, output: Path) -> tuple[np.ndarray, list]:
    torch.manual_seed(906)
    model = MovementServiceModel(8, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(906)
    traces = []
    for epoch in range(5):
        order, total = rng.permutation(len(y)), 0.
        for start in range(0, len(y), 1024):
            idx = order[start:start+1024]
            batch = torch.from_numpy(x[idx])
            if not history:
                batch = batch[:, -1:, :].expand(-1, 11, -1)
            prediction = model(batch[:, None]).squeeze(1).clamp_min(1e-6)
            target = torch.from_numpy(y[idx])
            loss = (prediction-target*prediction.log()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(idx)
        traces.append(dict(epoch=epoch+1, train_nll=total/len(y)))
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(test), 1024):
            batch = torch.from_numpy(test[start:start+1024])
            if not history:
                batch = batch[:, -1:, :].expand(-1, 11, -1)
            predictions.append(model(batch[:, None]).squeeze(1).numpy())
    torch.save(model.state_dict(), output)
    return np.concatenate(predictions), traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--network', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.monotonic()
    status = args.output/'status.json'
    status.write_text(json.dumps(dict(status='RUNNING')))
    try:
        paths = [args.network, Path(__file__), ROOT/'utils/behavior/network_service_control.py',
                 ROOT/'scripts/audit_h21_transitions.py',
                 ROOT/'experiments/h21-network-service-control/protocol_realized_prediction_v1.md']
        paths += [args.source/str(s)/f for s in (904, 905) for f in ('capture.jsonl', 'movement_trace.jsonl')]
        hashes = {}
        for p in paths:
            h = hashlib.sha256()
            with p.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    h.update(block)
            hashes[str(p)] = h.hexdigest()
        (args.output/'source_hashes.json').write_text(json.dumps(hashes, indent=2))
        _, links = topology(args.network)
        movements = sorted((lane, *m) for lane, ms in links.items() for m in ms)
        (args.output/'movements.json').write_text(json.dumps(movements))
        datasets = {}
        for s in (904, 905):
            x, y, t = build(args.source/str(s), movements)
            np.savez_compressed(args.output/f'dataset_seed{s}.npz', x=x, y=y, time=t)
            datasets[s] = (x, y)
        x, y = datasets[904]
        test, truth = datasets[905]
        results = {'constant': metrics(truth, np.full_like(truth, y.mean()))}
        for history, name in ((False, 'current'), (True, 'history')):
            prediction, traces = fit(x, y, test, history, args.output/f'{name}.pt')
            results[name] = metrics(truth, prediction)
            np.savez_compressed(args.output/f'{name}_predictions.npz', prediction=prediction, target=truth)
            (args.output/f'{name}_training.json').write_text(json.dumps(traces, indent=2))
        c, h, b = results['current'], results['history'], results['constant']
        checks = dict(beat_constant=c['nll'] < b['nll'] and h['nll'] < b['nll'],
                      mae_gain=h['mae'] <= c['mae']*.98, nll_gain=h['nll'] <= c['nll']*.98,
                      positive_not_worse=h['positive_mae'] <= c['positive_mae'])
        result = dict(results=results, checks=checks, passed=all(checks.values()),
                      samples_train=len(y), samples_evaluation=len(truth), movements=len(movements),
                      fits=2, epochs=5, seconds=time.monotonic()-started,
                      control_benefit='UNTESTED', formal_independence=False)
        (args.output/'decision.json').write_text(json.dumps(result, indent=2))
        status.write_text(json.dumps(dict(status='COMPLETED', passed=result['passed'])))
        print(json.dumps(result))
    except Exception as error:
        status.write_text(json.dumps(dict(status='FAILED', error=repr(error))))
        raise


if __name__ == '__main__':
    main()
