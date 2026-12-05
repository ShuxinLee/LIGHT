"""Frozen pre-onset feature schema for discharge prediction v1."""
from statistics import mean, pstdev

def discharge_features(row: dict) -> dict[str, list[float]]:
    vehicles = list(row['cohort'].values())
    if len(vehicles) < 2:
        raise ValueError('primary cohort must have at least two vehicles')
    context = row['features']
    if context['feature_time'] > row['onset']:
        raise ValueError('future context')
    action = context['executed_action_id']
    if action not in range(4):
        raise ValueError('unknown action')
    positions = [v['position'] for v in vehicles]
    speeds = [v['speed'] for v in vehicles]
    occupancy = list(context['downstream_occupancy'].values())
    if not occupancy:
        raise ValueError('missing downstream occupancy')
    histories = [v['history'] for v in vehicles]
    if any(t > row['onset'] for h in histories for t, _ in h):
        raise ValueError('future history')
    common = [len(vehicles), context['lane_count'], context['queue'],
        mean(positions), min(positions), max(positions), mean(speeds), max(speeds),
        mean(v['acceleration'] for v in vehicles), mean(occupancy), max(occupancy),
        mean(bool(h) for h in histories), mean(len(h) for h in histories),
        *[float(action == i) for i in range(4)]]
    names = ('behavior_calm', 'behavior_neutral', 'behavior_aggressive')
    if any(v['type_oracle'] not in names for v in vehicles):
        raise ValueError('unknown synthetic type')
    composition = [mean(v['type_oracle'] == name for v in vehicles) for name in names]
    values = [a for h in histories for _, a in h]
    history = [mean(values), pstdev(values), mean(a < -.5 for a in values)] if values else [0., 0., 0.]
    return dict(common=common, oracle=composition, history=history)
