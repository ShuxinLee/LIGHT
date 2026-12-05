"""Read-only all-intersection trace/reward audit using the frozen capture harness."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_multi_actions as base
from utils.behavior.service_contracts import scheme_a_from_lanes

base.OUT = ROOT/'outputs/behavior_signal_summary/dbh_h21/live_trace_v1'
base.SEEDS = (904, 905)
base.MODES = ('capture',)
base.name = lambda seed: f'changsha4x4_h21_trace_seed{seed}'
base.__file__ = __file__
old_child, old_batch, old_digest = base.child, base.seed_batch, base.digest


def digest(path: Path) -> str:
    if path.resolve() == Path(__file__).resolve():
        return hashlib.sha256(b''.join(p.read_bytes() for p in (
            path, ROOT/'scripts/run_h20_multi_actions.py',
            ROOT/'experiments/h21-network-service-control/protocol_live_trace_v1.md'))).hexdigest().upper()
    return old_digest(path)


base.digest = digest


def child(seed: int, mode: str) -> None:
    from world.world_sumo import World
    from generator.custom_reward import CustomRewardGenerator
    original_step, original_reward = World.step, CustomRewardGenerator._scheme_a
    directory = base.OUT/str(seed)
    counts, by_intersection = Counter(), Counter()
    reward_checks, max_error, steps = 0, 0., 0
    links = {}
    intersection_ids = []
    stream = (directory/'movement_trace.jsonl').open('x')

    def reward(generator):
        nonlocal reward_checks, max_error
        expected = original_reward(generator)
        i, world = generator.I, generator.world
        cfg = generator.scheme_cfg
        actual = scheme_a_from_lanes(
            [i.road_lane_mapping[r] for r in i.in_roads],
            [i.road_lane_mapping[r] for r in i.out_roads],
            world.get_info('lane_waiting_count'), world.get_lane_vehicle_count(),
            alpha=float(cfg.get('alpha', 1.)), beta=float(cfg.get('beta', 1.)), clip=cfg.get('clip', 200.))
        error = abs(float(actual)-float(expected[0]))
        max_error = max(max_error, error)
        reward_checks += 1
        if error > 1e-5:
            raise AssertionError(f'Reward mismatch {i.id}: {error}')
        return expected

    def step(world, action=None):
        nonlocal steps
        eng = world.eng
        if not links:
            intersection_ids.extend(i.id for i in world.intersections)
            for i in world.intersections:
                for index, group in enumerate(eng.trafficlight.getControlledLinks(i.id)):
                    for incoming, outgoing, via in group:
                        links.setdefault(incoming, []).append((i.id, index, outgoing, via))
        start = float(eng.simulation.getTime())
        signals = {i: eng.trafficlight.getRedYellowGreenState(i) for i in intersection_ids}
        previous = {v: lane for lane in links for v in eng.lane.getLastStepVehicleIDs(lane)}
        reached_horizon = False
        try:
            result = original_step(world, action)
        except base.HorizonReached:
            reached_horizon = True
            result = None
        steps += 1
        alive = set(eng.vehicle.getIDList())
        teleports = set(eng.simulation.getStartingTeleportIDList())
        for v, lane in previous.items():
            new = eng.vehicle.getLaneID(v) if v in alive else None
            if v in teleports:
                counts['teleport'] += 1
            elif new == lane:
                counts['stayed'] += 1
            elif new is None:
                counts['disappeared_censored'] += 1
            else:
                matches = set(x for x in links[lane] if new == x[2] or (x[3] and new == x[3]))
                if len(matches) == 1:
                    inter, index, outgoing, via = matches.pop()
                    counts['confirmed'] += 1
                    by_intersection[inter] += 1
                    stream.write(json.dumps(dict(vehicle=v, incoming=lane, outgoing=outgoing,
                        observed_destination=new, intersection=inter, link_index=index,
                        start=start, end=float(eng.simulation.getTime()),
                        signal_before=signals[inter][index],
                        signal_after=eng.trafficlight.getRedYellowGreenState(inter)[index],
                        service_label_status='ELIGIBILITY_NOT_YET_MEASURED'))+'\n')
                else:
                    counts['ambiguous' if matches else 'lane_change_or_unknown'] += 1
        if reached_horizon:
            raise base.HorizonReached()
        return result

    World.step, CustomRewardGenerator._scheme_a = step, reward
    try:
        old_child(seed, mode)
    finally:
        stream.close()
        base.save(directory/'trace_audit.json', dict(steps=steps, intersections=intersection_ids,
            counts=dict(counts), crossings_by_intersection=dict(by_intersection),
            reward_checks=reward_checks, reward_max_abs_error=max_error,
            saturation_labels_authorized=False, policy_updates=0))


def batch(seed: int, hashes: dict, manifest: dict) -> dict:
    result = old_batch(seed, hashes, manifest)
    if 'error' not in result:
        a = json.loads((base.OUT/str(seed)/'trace_audit.json').read_text())
        trace_pass = (a['steps'] == 1200 and len(a['intersections']) == 16
                      and all(a['crossings_by_intersection'].get(i, 0) > 0 for i in a['intersections'])
                      and a['reward_checks'] >= 16 and a['reward_max_abs_error'] <= 1e-5)
        result.update(trace_pass=trace_pass, passed=result['passed'] and trace_pass)
        base.save(base.OUT/str(seed)/'decision.json', result)
        base.save(base.OUT/str(seed)/'status.json', dict(status='COMPLETED', passed=result['passed']))
    return result


base.child, base.seed_batch = child, batch
if __name__ == '__main__':
    base.main()
