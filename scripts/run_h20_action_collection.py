"""Four-location action dataset collector; engineering smoke is default."""
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_multi_actions as base
from utils.behavior.action_collection_plan import MODES, RANKS, decode_mode
from utils.behavior.action_value_features import build_features

PILOT = os.environ.get('H20_ACTION_PILOT') == '1'
base.OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_action_value' / ('pilot_v2' if PILOT else 'collection_smoke_v1')
base.SEEDS = (831, 832, 833, 841, 842, 843) if PILOT else (834,)
base.MODES = MODES
base.name = lambda seed: f'changsha4x4_h20_action_value_seed{seed}'
base.__file__ = __file__
original_child, original_digest = base.child, base.digest


def digest(path: Path) -> str:
    if Path(path).resolve() == Path(__file__).resolve():
        files = [Path(__file__), ROOT/'scripts/run_h20_multi_actions.py']
        files += [ROOT/'experiments/h20-service-dynamics'/p for p in (
            'protocol_action_value_dataset_v1.md', 'protocol_action_value_amendment_v2.md',
            'protocol_action_collection_smoke_v1.md')]
        return hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
    return original_digest(path)


base.digest = digest


def child(seed: int, mode: str) -> None:
    from world.world_sumo import World
    original_step = World.step
    history = {rank: deque() for rank in RANKS}

    def collect(world, action=None):
        t = float(world.eng.simulation.getTime())
        records = {}
        for rank in RANKS:
            target = sorted(world.intersections, key=lambda i: i.id)[rank]
            links = world.eng.trafficlight.getControlledLinks(target.id)
            incoming = {c[0] for group in links for c in group}
            ids = {v for lane in incoming for v in world.eng.lane.getLastStepVehicleIDs(lane)}
            for v in sorted(ids):
                history[rank].append((t, v, float(world.eng.vehicle.getAcceleration(v))))
            while history[rank] and history[rank][0][0] < t-10:
                history[rank].popleft()
            if t != 300:
                continue
            assert len(target.green_phases) == 4
            traffic = []
            for phase in target.green_phases:
                selected = [c for index, group in enumerate(links) if phase.state[index] in 'Gg' for c in group]
                lanes, outgoing = {c[0] for c in selected}, {c[1] for c in selected}
                vehicles = {v for lane in lanes for v in world.eng.lane.getLastStepVehicleIDs(lane)}
                speeds = [float(world.eng.vehicle.getSpeed(v)) for v in sorted(vehicles)]
                traffic.append(dict(queue=sum(s < .1 for s in speeds), count=len(speeds),
                    mean_speed=sum(speeds)/len(speeds) if speeds else 0.,
                    downstream_count=len({v for lane in outgoing for v in world.eng.lane.getLastStepVehicleIDs(lane)})))
            samples = [r for r in history[rank] if r[1] in ids]
            values = [r[2] for r in samples]
            mean = sum(values)/len(values) if values else 0.
            h = dict(available_fraction=len({r[1] for r in samples})/len(ids) if ids else 0.,
                sample_count=len(samples), span=t-min((r[0] for r in samples), default=t),
                accel_mean=mean, accel_std=math.sqrt(sum((v-mean)**2 for v in values)/len(values)) if values else 0.,
                deceleration_share=sum(v < -.5 for v in values)/len(values) if values else 0.)
            record = dict(decision_time=t, traffic_timestamp=t,
                history_timestamp=max((r[0] for r in samples), default=t),
                current_phase=target._strict_green_action, phase_traffic=traffic, history=h,
                target=target.id, history_samples=samples,
                scope='synthetic simulator trajectory history, not calibrated observed coverage')
            records[str(rank)] = dict(record=record, features={str(a): {
                'traffic': build_features(record, a, False), 'history': build_features(record, a, True)} for a in range(4)})
        if records:
            base.save(base.OUT/str(seed)/f'{mode}_pre_action.json', records)
        return original_step(world, action)

    World.step = collect
    original_child(seed, mode, feedback=True)


base.child = child


def seed_batch(seed: int, hashes: dict, manifest: dict) -> dict:
    d = base.OUT/str(seed)
    checks, costs = {}, {}
    capture = records = None
    try:
        for mode in MODES:
            assert all(digest(ROOT/p) == h for p, h in hashes.items()), 'Pre-run hash drift'
            assert all(digest(base.target(seed, mode)/'model'/p).lower() == h.lower() for p, h in manifest.items())
            started = time.monotonic()
            with (d/f'{mode}.log').open('x') as log:
                process = subprocess.Popen([sys.executable, '-u', __file__, '--child', str(seed), mode],
                    env=dict(os.environ, SUMO_HOME='/usr/share/sumo'), stdout=log, stderr=subprocess.STDOUT)
                base.save(d/'status.json', dict(status='RUNNING', mode=mode, pid=process.pid, completed=len(checks)))
                try:
                    code = process.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
                assert code == 0, f'{mode} exit{code}'
            base.save(d/f'{mode}_completed.json', dict(seconds=time.monotonic()-started))
            rows = [json.loads(line) for line in (d/f'{mode}.jsonl').open()]
            features = json.loads((d/f'{mode}_pre_action.json').read_text())
            if mode == 'capture':
                capture, records = rows, features
            check = dict(length=len(rows) == 1200,
                clean=all(not r['state']['collision'] and not r['state']['teleport'] for r in rows),
                yellow=base.yellow_check(rows), prefix=base.first_mismatch(capture[:600], rows[:600]) is None,
                pre_action_identity=features == records,
                four_locations=set(features) == {str(r) for r in RANKS})
            check['features'] = all(
                all(290 <= sample[0] <= 300 for sample in item['record']['history_samples']) and
                all(item['features'][str(a)][variant] == build_features(item['record'], a, enabled)
                    for a in range(4) for variant, enabled in [('traffic', False), ('history', True)])
                for item in features.values())
            if mode == 'capture':
                check['requests'] = all(r['requested'] == r['action'] for r in rows)
            else:
                rank, offset = decode_mode(mode)
                meta = json.loads((d/f'{mode}_runtime.json').read_text())
                idx = meta['index']
                check['phase_schema'] = meta['phases'] == 4
                candidate = (capture[600]['requested'][idx] + offset) % 4
                check['executed_green_hold'] = all(
                    r['state']['signals'][meta['target']]['green'] == candidate
                    and r['state']['signals'][meta['target']]['target'] is None
                    for r in rows[606:620])
                check['requests'] = all(r['action'] == base.expected_action(
                    r['requested'], idx, 4, i, capture[600]['requested'][idx], offset) for i, r in enumerate(rows))
            check['hashes'] = all(digest(ROOT/p) == h for p, h in hashes.items())
            check['checkpoints'] = all(digest(base.target(seed, mode)/'model'/p).lower() == h.lower() for p, h in manifest.items())
            checks[mode] = check
            costs[mode] = dict(queue_mean=sum(r['queue'] for r in rows[600:])/600,
                lane_speed_loss=sum(r['lane_delay_mean'] for r in rows[600:])/600)
            base.save(d/'partial_audit.json', dict(checks=checks, costs=costs))
        result = dict(seed=seed, checks=checks, costs=costs, passed=all(all(c.values()) for c in checks.values()))
        base.save(d/'decision.json', result)
        base.save(d/'status.json', dict(status='COMPLETED', completed=len(checks), passed=result['passed']))
        return result
    except Exception as error:
        base.save(d/'status.json', dict(status='FAILED', completed=len(checks), error=repr(error)))
        return dict(seed=seed, passed=False, error=repr(error))


base.seed_batch = seed_batch
if __name__ == '__main__':
    if PILOT and len(sys.argv) == 1:
        smoke = base.OUT.parent/'collection_smoke_v1'/'decision.json'
        assert json.loads(smoke.read_text())['passed'], 'Engineering gate blocks pilot'
        audit = smoke.parent/'executed_action_audit.json'
        assert json.loads(audit.read_text())['passed'], 'Executed phase audit blocks pilot'
    base.main()
