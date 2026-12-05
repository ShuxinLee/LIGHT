"""Explicit native engine and Python cache capture; no implied exactness."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np


WORLD_FIELDS = ('run', 'inside_vehicles', 'vehicles', 'fns', 'info',
                'vehicle_trajectory', 'vehicle_maxspeed', 'real_delay', 'last_behavior_reward_components')
NODE_FIELDS = ('current_phase', 'virtual_phase', 'next_phase', 'current_phase_time',
               '_strict_green_action', '_strict_transition_target', '_strict_transition_elapsed',
               'waiting_times', 'full_observation', 'last_step_vehicles')


def canonical(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {'array': canonical(value.tolist()), 'dtype': str(value.dtype)}
    if isinstance(value, np.generic):
        return canonical(value.item())
    if isinstance(value, Mapping):
        return {repr(k): canonical(v) for k, v in sorted(value.items(), key=lambda pair: repr(pair[0]))}
    if isinstance(value, set):
        return {'set': sorted([canonical(v) for v in value], key=repr)}
    if isinstance(value, tuple):
        return {'tuple': [canonical(v) for v in value]}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f'unsupported replay cache type: {type(value).__name__}')


def cache_state(world: Any) -> dict[str, Any]:
    return {'world': {field: deepcopy(getattr(world, field)) for field in WORLD_FIELDS},
            'nodes': {str(n.id): {field: deepcopy(getattr(n, field)) for field in NODE_FIELDS}
                      for n in world.intersections}}


def cache_hash(world: Any) -> str:
    payload = json.dumps(canonical(cache_state(world)), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def restore_caches(world: Any, cache: Mapping[str, Any]) -> None:
    if set(cache['nodes']) != {str(n.id) for n in world.intersections}:
        raise ValueError('native node topology changed during restore')
    for field in WORLD_FIELDS:
        setattr(world, field, deepcopy(cache['world'][field]))
    for node in world.intersections:
        for field in NODE_FIELDS:
            setattr(node, field, deepcopy(cache['nodes'][str(node.id)][field]))


def capture(world: Any, path: Path) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError('snapshot path must be unique')
    world.eng.simulation.saveState(str(path))
    return {'path': str(path), 'cache': cache_state(world), 'python_rng': random.getstate(),
            'numpy_rng': deepcopy(np.random.get_state()), 'time': float(world.eng.simulation.getTime()),
            'cache_hash': cache_hash(world), 'state_hash': hashlib.sha256(path.read_bytes()).hexdigest()}


def restore(world: Any, saved: Mapping[str, Any]) -> None:
    path = Path(saved['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != saved['state_hash']:
        raise ValueError('snapshot hash changed')
    world.eng.simulation.loadState(str(path))
    restore_caches(world, saved['cache'])
    random.setstate(saved['python_rng'])
    np.random.set_state(deepcopy(saved['numpy_rng']))
    if float(world.eng.simulation.getTime()) != saved['time'] or cache_hash(world) != saved['cache_hash']:
        raise ValueError('time or Python cache restoration mismatch')


def current_engine_state(world: Any) -> dict[str, Any]:
    eng = world.eng
    vehicles = {}
    for v in sorted(eng.vehicle.getIDList()):
        leader = eng.vehicle.getLeader(v, 1000)
        vehicles[str(v)] = {'lane': str(eng.vehicle.getLaneID(v)),
            'position': float(eng.vehicle.getLanePosition(v)), 'speed': float(eng.vehicle.getSpeed(v)),
            'acceleration': float(eng.vehicle.getAcceleration(v)),
            'gap': [str(leader[0]), float(leader[1])] if leader and leader[0] else None,
            'route': list(eng.vehicle.getRoute(v)), 'type': str(eng.vehicle.getTypeID(v)),
            'first_tls': [list(eng.vehicle.getNextTLS(v)[0])] if eng.vehicle.getNextTLS(v) else []}
    return {'time': float(eng.simulation.getTime()), 'vehicles': vehicles,
            'signals': {str(n.id): {'state': str(eng.trafficlight.getRedYellowGreenState(n.id)),
                       'engine_phase': int(eng.trafficlight.getPhase(n.id)),
                       **{field: getattr(n, field) for field in NODE_FIELDS[:7]}}
                        for n in world.intersections},
            'departed': sorted(eng.simulation.getDepartedIDList()),
            'arrived': sorted(eng.simulation.getArrivedIDList()),
            'collision': sorted(eng.simulation.getCollidingVehiclesIDList()),
            'teleport': sorted(eng.simulation.getStartingTeleportIDList())}


def mismatch(left: Any, right: Any, tolerance: float = 1e-6, path: str = '$') -> str | None:
    if type(left) is not type(right):
        return path + ':type'
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return path + ':keys'
        for key in sorted(left):
            error = mismatch(left[key], right[key], tolerance, path + '.' + str(key))
            if error:
                return error
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return path + ':length'
        for i, (a, b) in enumerate(zip(left, right)):
            error = mismatch(a, b, tolerance, f'{path}[{i}]')
            if error:
                return error
        return None
    if isinstance(left, float):
        exact = path.endswith('.time') or 'elapsed' in path or 'phase_time' in path
        eps = 0. if exact else tolerance
        return None if np.isfinite([left, right]).all() and abs(left - right) <= eps else path + ':numeric'
    return None if left == right else path + ':value'
