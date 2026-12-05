"""H30 current-state features; no future route or departure file access."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from utils.traffic.phase_pressure import build_phase_topology


def collect_current(world: Any, style_types: Mapping[str, int],
                    rewards: Sequence[float], storage_meters: float = 7.5) -> dict[str, Any]:
    eng = world.eng
    nodes, lanes = [], {}
    vehicles: list[dict[str, Any]] = []
    for inter in world.intersections:
        phases = build_phase_topology(inter)
        controlled = eng.trafficlight.getControlledLinks(inter.id)
        incoming = [inter.road_lane_mapping[r] for r in inter.in_roads]
        for lane in inter.lanes:
            if lane not in lanes:
                ids = eng.lane.getLastStepVehicleIDs(lane)
                length, limit = float(eng.lane.getLength(lane)), float(eng.lane.getMaxSpeed(lane))
                if length <= 0 or limit <= 0 or storage_meters <= 0:
                    raise ValueError('invalid physical lane scales')
                speeds = [float(eng.vehicle.getSpeed(v)) for v in ids]
                lanes[lane] = {'length': length, 'limit': limit, 'count': len(ids),
                    'capacity': max(1, int(length // storage_meters)),
                    'stopped': sum(v < 0.1 for v in speeds),
                    'delay': 1 - float(np.mean(speeds)) / limit if speeds else 0.0}
        for road in incoming:
            for lane in road:
                for vehicle in eng.lane.getLastStepVehicleIDs(lane):
                    upcoming = eng.vehicle.getNextTLS(vehicle)
                    pair = None
                    reason = 'NO_CURRENT_FIRST_TLS_INTENT'
                    if upcoming and str(upcoming[0][0]) == str(inter.id):
                        link = int(upcoming[0][1])
                        if 0 <= link < len(controlled) and len(controlled[link]) == 1:
                            observed = tuple(map(str, controlled[link][0][:2]))
                            union = {p for phase in phases for p in phase.links}
                            if (observed in union and eng.lane.getEdgeID(observed[0]) ==
                                    eng.lane.getEdgeID(lane)):
                                pair = observed
                                reason = 'CURRENT_FIRST_TLS_INTENT_NOT_FUTURE_TURN'
                    leader = eng.vehicle.getLeader(vehicle, 1000)
                    gap = None
                    if leader and leader[0] and leader[1] >= 0 and eng.vehicle.getLaneID(leader[0]) == lane:
                        gap = float(leader[1])
                    speed = float(eng.vehicle.getSpeed(vehicle))
                    vehicles.append({'id': str(vehicle), 'node': len(nodes), 'lane': str(lane),
                        'speed': speed, 'acceleration': float(eng.vehicle.getAcceleration(vehicle)),
                        'gap': gap, 'distance': max(0., lanes[lane]['length'] -
                                                  float(eng.vehicle.getLanePosition(vehicle))),
                        'style': style_types.get(str(eng.vehicle.getTypeID(vehicle))),
                        'movement': list(pair) if pair else None, 'attribution': reason})
        nodes.append({'id': str(inter.id), 'roads': incoming,
            'phases': [{'links': [list(p) for p in phase.links],
                        'incoming': list(phase.incoming_lanes), 'outgoing': list(phase.outgoing_lanes)}
                       for phase in phases],
            'current_green': int(inter._strict_green_action),
            'pending_target': inter._strict_transition_target,
            'pending_elapsed': float(inter._strict_transition_elapsed),
            'phase_time': float(inter.current_phase_time), 'yellow': float(inter.yellow_phase_time)})
    if len(rewards) != len(nodes):
        raise ValueError('one native reward required per node')
    return {'time': float(eng.simulation.getTime()), 'nodes': nodes, 'lanes': lanes,
            'vehicles': vehicles, 'rewards': list(map(float, rewards)),
            'label_source': 'PRIVILEGED_SYNTHETIC_CONTROLLED_INPUT',
            'future_data_access': False}


def features(raw: Mapping[str, Any], reference: Sequence[int], candidate: Sequence[int],
             interval: float = 10.) -> dict[str, Any]:
    nodes, lanes, records = raw['nodes'], raw['lanes'], raw['vehicles']
    if len(reference) != len(nodes) or len(candidate) != len(nodes) or interval <= 0:
        raise ValueError('complete native joint actions required')
    for actions in (reference, candidate):
        for action, node in zip(actions, nodes):
            if (isinstance(action, (bool, np.bool_)) or int(action) != action or
                    not 0 <= int(action) < len(node['phases'])):
                raise ValueError('illegal native phase')
    def served(record: Mapping[str, Any], actions: Sequence[int]) -> bool:
        return record['movement'] is not None and record['movement'] in nodes[record['node']]['phases'][actions[record['node']]]['links']
    stopped = [r for r in records if r['speed'] < 0.1]
    moving = [r for r in records if r['speed'] >= 0.1 and r['distance'] <= r['speed'] * interval]
    changed = [i for i, (a, b) in enumerate(zip(reference, candidate)) if a != b]
    affected = {lane for i in changed for action in (reference[i], candidate[i])
                for lane in nodes[i]['phases'][action]['outgoing']}
    q_nodes = [sum(lanes[l]['stopped'] for road in n['roads'] for l in road) for n in nodes]
    d_nodes = [float(np.mean([np.mean([lanes[l]['delay'] for l in road]) for road in n['roads']])) for n in nodes]
    capacity = sum(lanes[l]['capacity'] for n in nodes for road in n['roads'] for l in road)
    green = []
    for action, node in zip(candidate, nodes):
        pending = node['pending_target']
        if pending is not None:
            remaining = max(0., node['yellow'] - node['pending_elapsed']) if action == pending else interval
        else:
            remaining = 0. if action == node['current_green'] else node['yellow']
        green.append(max(0., interval - remaining) / interval)
    def pressure(actions: Sequence[int]) -> float:
        return sum(sum(lanes[l]['count'] for l in n['phases'][a]['incoming']) -
                   sum(lanes[l]['count'] for l in n['phases'][a]['outgoing'])
                   for n, a in zip(nodes, actions))
    total = max(1, len(records))
    candidate_q = sum(served(r, candidate) for r in stopped)
    reference_q = sum(served(r, reference) for r in stopped)
    traffic = [float(np.mean(q_nodes)) / max(1., capacity),
        float(np.mean(d_nodes)), -float(np.mean(raw['rewards'])) / 200.,
        len(changed) / len(nodes), float(np.mean(green)), len(moving) / total,
        sum(served(r, candidate) for r in moving) / max(1, len(moving)),
        float(np.mean([lanes[l]['count'] / lanes[l]['capacity'] for l in sorted(affected)])) if affected else 0.,
        min((float(np.clip(1 - lanes[l]['count'] / lanes[l]['capacity'], 0, 1)) for l in affected), default=1.),
        (pressure(candidate) - pressure(reference)) / total,
        candidate_q / max(1, len(stopped)), (candidate_q - reference_q) / max(1, len(stopped))]
    available = all(r['style'] in (0, 1, 2) and r['movement'] is not None for r in records)
    behavior = [sum((int(served(r, candidate)) - int(served(r, reference)))
                    for r in group if r['style'] == style) / total
                for group in (moving, stopped) for style in range(3)] if available else [0.] * 6
    if not np.isfinite(traffic + behavior).all():
        raise ValueError('nonfinite causal feature')
    return {'traffic': traffic, 'behavior': behavior, 'labels_available': available,
            'known_intent_count': sum(r['movement'] is not None for r in records),
            'observed_vehicle_count': len(records), 'changed_nodes': changed,
            'excluded_intent_ids': [r['id'] for r in records if r['movement'] is None],
            'unknown_label_ids': [r['id'] for r in records if r['style'] not in (0, 1, 2)],
            'support_verified': False, 'label_source': raw['label_source'], 'future_data_access': False}


def proposal(reference: Sequence[int], index: int, cardinality: int) -> list[int]:
    if len(reference) != 16 or cardinality not in (1, 2, 4, 8, 16) or index < 0:
        raise ValueError('registered16-node joint schedule required')
    result = list(reference)
    for offset in range(cardinality):
        node = (index + offset) % 16
        result[node] = (reference[node] + 1 + (index + node) % 3) % 4
    return result
